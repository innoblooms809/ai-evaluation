"""
cancellation.py — ends a request that was stopped, so the CPU / GPU is free for the next one at once.

The same file ships with the AI evaluator (AI--main) and the OCR server (AI-OCR).

A request is stopped when
  - its run is stopped:   POST /v1/cancel {"run_id": "…"}. The id is the one its caller sent with it, in
                          X-Cancel-Id or else in X-Trace-Run-Id (the backend's run id);
  - its caller has gone:  the connection closed before the answer (the backend was stopped, or gave up).

Both mark the request's Ticket. The work looks at it wherever it can end cleanly, and raises Canceled
there: between pages, agents and questions (check), while it waits for its turn (Line), for the model
(hold) or for another server (unless_stopped), and inside the model (generate: at the next token;
watch_layers: at the next layer). Nothing is killed: on the way out every slot, lock, temporary file
and buffer is given back, as after an error.

Canceled is a BaseException, like KeyboardInterrupt: the work has many `except Exception` that go on
with another try, and a stopped request must not get one. in_thread turns it into RequestCanceled
before it reaches the web server, which answers 499 {"error": "canceled", …}.
"""
from __future__ import annotations

import asyncio
import contextvars
import logging
import re
import threading
import time
from collections import OrderedDict, deque
from contextlib import contextmanager
from typing import Any, Awaitable, Callable, Deque, Dict, Iterable, Iterator, List, Optional, Set, Tuple

from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

CANCEL_HEADER = "x-cancel-id"      # an id only for this (a request several runs share), else …
RUN_HEADER = "x-trace-run-id"      # … the backend's run id, sent with every call
LOOK_EVERY_S = 0.2                 # how often a waiting request looks at its ticket
CANCEL_WAIT_S = 8.0                # how long POST /v1/cancel waits for the work to be over
# An id is kept this long after it was stopped: its request may still be on the way.
REMEMBER_S = 600.0
REMEMBER_MAX = 5000
_ID_RE = re.compile(r"[^A-Za-z0-9._:\-]")      # the characters langsmith_tracing takes in an id


class Canceled(BaseException):
    """The request was stopped. Raised inside its work, only where nothing is left half done."""


class RequestCanceled(Exception):
    """The same for the web server: answered with HTTP 499."""


class Ticket:
    """One request, and whether it was stopped."""

    __slots__ = ("cancel_id", "stopped", "reason", "over")

    def __init__(self, cancel_id: str = "") -> None:
        self.cancel_id = cancel_id
        self.stopped = False
        self.reason = ""
        self.over = False          # the request has ended, and gave back all it held

    def stop(self, reason: str) -> None:
        if not self.stopped:
            self.reason = reason
            self.stopped = True

    def check(self) -> None:
        if self.stopped:
            raise Canceled(self.reason)


_registry = threading.Lock()
_tickets: Set[Ticket] = set()
_remembered: "OrderedDict[str, Tuple[float, str]]" = OrderedDict()     # id → when it was stopped, and why
# The ticket of the current request, also in the worker threads that run in a copy of its context.
_current: "contextvars.ContextVar[Optional[Ticket]]" = contextvars.ContextVar("cancellation_ticket", default=None)


def _forget_old() -> None:
    """Drops the ids nobody can still send a request for (called with the registry locked)."""
    while _remembered and (len(_remembered) > REMEMBER_MAX
                           or time.monotonic() - next(iter(_remembered.values()))[0] > REMEMBER_S):
        _remembered.popitem(last=False)


def _open(cancel_id: str) -> Ticket:
    ticket = Ticket(cancel_id)
    with _registry:
        _forget_old()
        if cancel_id in _remembered:
            ticket.stop(_remembered[cancel_id][1])
        _tickets.add(ticket)
    return ticket


def _close(ticket: Ticket) -> None:
    with _registry:
        _tickets.discard(ticket)
        ticket.over = True


def cancel(cancel_id: str, reason: str) -> List[Ticket]:
    """Stops the requests that came with this id, now and for the next REMEMBER_S. Returns those running."""
    cancel_id, reason = _ID_RE.sub("", cancel_id)[:128], " ".join(reason.split())
    if not cancel_id:
        return []
    with _registry:
        _remembered[cancel_id] = (time.monotonic(), reason)
        _remembered.move_to_end(cancel_id)
        _forget_old()
        found = [t for t in _tickets if t.cancel_id == cancel_id]
        for ticket in found:
            ticket.stop(reason)
    return found


# ── For the work ────────────────────────────────────────────────────────────────

def stopped() -> bool:
    ticket = _current.get()
    return ticket is not None and ticket.stopped


def check() -> None:
    """Ends the work here when its request was stopped. Outside a request it does nothing."""
    ticket = _current.get()
    if ticket is not None:
        ticket.check()


@contextmanager
def hold(lock: Any) -> Iterator[None]:
    """`with lock:`, but a stopped request does not wait for it any longer."""
    while not lock.acquire(timeout=LOOK_EVERY_S):
        check()
    try:
        check()
        yield
    finally:
        lock.release()


class Line:
    """`size` requests at once; the others wait, first come, first served. One that is stopped while it
    waits leaves the line: it never gets a turn, and those behind it move up."""

    def __init__(self, size: int) -> None:
        self._free = size
        self._waiting: Deque[object] = deque()
        self._moved = threading.Condition()

    @contextmanager
    def turn(self) -> Iterator[None]:
        me = object()
        with self._moved:
            self._waiting.append(me)
            try:
                check()
                while not self._free or self._waiting[0] is not me:
                    self._moved.wait(LOOK_EVERY_S)
                    check()
                self._free -= 1
            finally:
                self._waiting.remove(me)
                self._moved.notify_all()
        try:
            yield
        finally:
            with self._moved:
                self._free += 1
                self._moved.notify_all()


# ── In the model ────────────────────────────────────────────────────────────────

def generate(model_generate: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
    """model.generate(…), ended as soon as the request is stopped."""
    ticket = _current.get()
    if ticket is None:
        return model_generate(*args, **kwargs)
    ticket.check()
    import torch
    from transformers import StoppingCriteria, StoppingCriteriaList

    class WhenStopped(StoppingCriteria):
        def __call__(self, input_ids: Any, scores: Any = None, **_: Any) -> Any:
            return torch.full((input_ids.shape[0],), ticket.stopped, dtype=torch.bool, device=input_ids.device)

    kwargs["stopping_criteria"] = StoppingCriteriaList([*(kwargs.get("stopping_criteria") or []), WhenStopped()])
    out = None
    try:
        out = model_generate(*args, **kwargs)
    except Canceled:
        pass        # from a layer. Raised anew below: the traceback of this one holds the model's buffers.
    ticket.check()
    return out


def watch_layers(model: Any) -> int:
    """Lets generate() end inside a step too: every layer of the model looks at the ticket before it
    starts. The first step reads the whole prompt with its pictures, which takes a CPU up to minutes.
    Returns the number of layers."""
    if not hasattr(model, "modules"):
        return 0
    import torch
    stacks = [m for m in model.modules() if isinstance(m, torch.nn.ModuleList)]
    inside = {id(m) for stack in stacks for m in stack.modules() if m is not stack}
    layers = [layer for stack in stacks if id(stack) not in inside for layer in stack]
    for layer in layers:
        layer.register_forward_pre_hook(lambda _module, _args: check())
    return len(layers)


# ── In the web server ───────────────────────────────────────────────────────────

async def in_thread(fn: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
    """fn in a worker thread, so the server keeps answering. RequestCanceled when it was stopped."""
    from starlette.concurrency import run_in_threadpool
    try:
        return await run_in_threadpool(fn, *args, **kwargs)
    except Canceled as e:
        reason = str(e)
    raise RequestCanceled(reason)       # outside the except: it must not keep the work's traceback alive


async def unless_stopped(call: Awaitable[Any]) -> Any:
    """The answer of another server. When this request is stopped the call is dropped, which stops it there too."""
    ticket = _current.get()
    task = asyncio.ensure_future(call)
    try:
        while not task.done():
            if ticket is not None and ticket.stopped:
                raise RequestCanceled(ticket.reason)
            await asyncio.wait({task}, timeout=LOOK_EVERY_S)
        return task.result()
    finally:
        if not task.done():
            task.cancel()
            await asyncio.wait({task}, timeout=2)


class Tickets:
    """ASGI middleware: a ticket for every request to `paths`, stopped when its caller hangs up."""

    def __init__(self, app: Any, paths: Iterable[str]) -> None:
        self.app = app
        self.paths = frozenset(paths)

    async def __call__(self, scope: Dict[str, Any], receive: Any, send: Any) -> None:
        if scope["type"] != "http" or scope["path"] not in self.paths:
            await self.app(scope, receive, send)
            return
        headers = {k.decode("latin-1").lower(): v.decode("latin-1") for k, v in scope["headers"]}
        ticket = _open(_ID_RE.sub("", headers.get(CANCEL_HEADER) or headers.get(RUN_HEADER) or "")[:128])
        inbox: "asyncio.Queue[Dict[str, Any]]" = asyncio.Queue(maxsize=4)
        answered = gone = False

        async def read() -> None:
            # The only reader of the connection: hands the body to the app, then waits for the caller to leave.
            more = True
            while True:
                message = await receive()
                if message["type"] == "http.disconnect":
                    if not answered:
                        ticket.stop("the caller has gone")
                    await inbox.put(message)
                    return
                if more:
                    more = message.get("more_body", False)
                    await inbox.put(message)

        async def next_message() -> Dict[str, Any]:
            nonlocal gone
            if gone:
                return {"type": "http.disconnect"}
            message = await inbox.get()
            gone = message["type"] == "http.disconnect"
            return message

        async def answer(message: Dict[str, Any]) -> None:
            nonlocal answered
            answered = True
            await send(message)

        token = _current.set(ticket)
        reader = asyncio.create_task(read())
        try:
            await self.app(scope, next_message, answer)
        finally:
            reader.cancel()
            _current.reset(token)
            _close(ticket)


class CancelRequest(BaseModel):
    """POST /v1/cancel"""
    run_id: str = Field(..., min_length=1, max_length=128,
                        description="The id the request came with: X-Cancel-Id, else X-Trace-Run-Id.")
    reason: str = Field("stopped by the user", max_length=200)


def add_to(app: Any, paths: Iterable[str], logger: logging.Logger) -> None:
    """Makes the requests to `paths` of a FastAPI app stoppable and adds POST /v1/cancel. Call it after
    the app's other middlewares are added: this one has to be the outermost."""

    @app.exception_handler(RequestCanceled)
    async def canceled_handler(_request: Any, exc: RequestCanceled) -> JSONResponse:
        return JSONResponse(status_code=499, content={
            "status": "error", "error": "canceled", "message": f"The request was stopped: {exc}."})

    @app.post("/v1/cancel")
    async def cancel_v1(req: CancelRequest) -> Dict[str, Any]:
        """Stop a run: the request sent with this id ends now, or does not start if it is still waiting or
        on its way. Answers when its work is over (`stopped`), after 8 seconds at the latest."""
        found = cancel(req.run_id, req.reason)
        until = time.monotonic() + CANCEL_WAIT_S
        while not all(t.over for t in found) and time.monotonic() < until:
            await asyncio.sleep(0.05)
        over = all(t.over for t in found)
        logger.info("[Stop] run %s | %d request(s) here%s", _ID_RE.sub("", req.run_id), len(found),
                    "" if not found else ", ended" if over else ", still ending")
        return {"status": "success", "run_id": req.run_id, "found": len(found), "stopped": over}

    app.add_middleware(Tickets, paths=paths)
