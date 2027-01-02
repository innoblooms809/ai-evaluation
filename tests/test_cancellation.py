"""Stopping an evaluation: POST /v1/cancel, or its caller hangs up (cancellation.py).

A real web server is started on a free port, because a caller that hangs up cannot be played with
TestClient. The whole pipeline runs; only the model is a stand-in that writes token after token, as
model.generate() does, and answers like the one of test_pipeline_structured.

Run:  python -m pytest tests/test_cancellation.py -q
"""

import base64
import contextvars
import copy
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import httpx
import pytest
import torch
import uvicorn

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import cancellation  # noqa: E402
import ocr_routing  # noqa: E402
import pipeline6 as p  # noqa: E402
import report  # noqa: E402
import telemetry  # noqa: E402
from tests.test_paper_structure import PAPER, STUDENT  # noqa: E402
from tests.test_pipeline_structured import fake_generate  # noqa: E402


@pytest.fixture(autouse=True)
def nothing_was_stopped_before(monkeypatch):
    """A stopped id is refused for ten minutes, also in the next test."""
    monkeypatch.setattr(cancellation, "_remembered", cancellation.OrderedDict())


# ── The parts ──────────────────────────────────────────────────────────────────

def with_ticket(ticket, fn):
    """fn as the work of a request that has this ticket."""
    def run():
        cancellation._current.set(ticket)
        return fn()
    return contextvars.copy_context().run(run)


def test_without_a_request_nothing_changes():
    cancellation.check()
    assert not cancellation.stopped()
    assert cancellation.generate(lambda *a, **k: (a, k), 1, x=2) == ((1,), {"x": 2})
    lock = threading.Lock()
    with cancellation.hold(lock):
        assert lock.locked()
    assert not lock.locked()


def test_the_line_keeps_its_order_and_a_stopped_one_leaves_it():
    line, order, first_is_in, go_on = cancellation.Line(1), [], threading.Event(), threading.Event()
    tickets = {name: cancellation.Ticket(name) for name in "ABCD"}

    def work(name):
        with line.turn():
            order.append(name)
            if name == "A":
                first_is_in.set()
                go_on.wait(10)

    with ThreadPoolExecutor(4) as pool:
        futures = {}
        for name in "ABCD":
            futures[name] = pool.submit(with_ticket, tickets[name], lambda n=name: work(n))
            assert first_is_in.wait(10)
            while len(line._waiting) < len(futures) - 1:
                time.sleep(0.005)
        tickets["B"].stop("test")
        with pytest.raises(cancellation.Canceled):
            futures["B"].result(5)                 # while A still has its turn
        go_on.set()
        futures["C"].result(5), futures["D"].result(5)
    assert order == ["A", "C", "D"]
    with line.turn():                              # the place is free again
        pass


def test_a_stopped_request_does_not_wait_for_the_model():
    lock, ticket = threading.Lock(), cancellation.Ticket()
    lock.acquire()
    with ThreadPoolExecutor(1) as pool:
        future = pool.submit(with_ticket, ticket, lambda: cancellation.hold(lock).__enter__())
        time.sleep(0.05)
        ticket.stop("test")
        with pytest.raises(cancellation.Canceled):
            future.result(5)
    lock.release()
    assert lock.acquire(timeout=1), "the one that gave up must not hold the lock"


@pytest.fixture(scope="module")
def tiny_model():
    """A real transformers model, small and untrained."""
    from transformers import LlamaConfig, LlamaForCausalLM
    torch.manual_seed(0)
    model = LlamaForCausalLM(LlamaConfig(vocab_size=100, hidden_size=32, intermediate_size=64, num_hidden_layers=4,
                                         num_attention_heads=2, num_key_value_heads=2, eos_token_id=None,
                                         bos_token_id=None, pad_token_id=0)).eval()
    assert cancellation.watch_layers(model) == 4
    return model


def write(model, tokens):
    with torch.inference_mode():
        return p._greedy_generate(model, {"input_ids": torch.tensor([[5, 6, 7]]), "attention_mask": torch.ones(1, 3)}, tokens)


def test_the_model_ends_at_the_next_token_and_the_next_text_is_the_same(tiny_model):
    before = write(tiny_model, 12)
    ticket, steps = cancellation.Ticket(), []

    def stop_at_the_fifth(*_):
        steps.append(1)
        if len(steps) == 5:
            ticket.stop("test")

    hook = tiny_model.register_forward_hook(stop_at_the_fifth)
    try:
        with pytest.raises(cancellation.Canceled, match="test"):
            with_ticket(ticket, lambda: write(tiny_model, 5000))
    finally:
        hook.remove()
    assert len(steps) == 5
    assert torch.equal(write(tiny_model, 12), before)


def test_the_model_ends_inside_the_prompt(tiny_model):
    ticket, ran = cancellation.Ticket(), []
    hooks = [layer.register_forward_hook(lambda *_, i=i: (ran.append(i), i == 1 and ticket.stop("test"))[0])
             for i, layer in enumerate(tiny_model.model.layers)]
    try:
        with pytest.raises(cancellation.Canceled) as caught:
            with_ticket(ticket, lambda: write(tiny_model, 5))
    finally:
        for hook in hooks:
            hook.remove()
    assert ran == [0, 1], "layers 2 and 3 must not run any more"
    assert caught.value.__context__ is None, "the first traceback would keep the model's buffers in memory"


# ── The server ─────────────────────────────────────────────────────────────────

class SlowQwen:
    """Writes a token every millisecond: 100,000 of them (minutes), until a test sets fewer."""
    device = torch.device("cpu")

    def __init__(self):
        self.tokens = 100_000
        self.calls = 0
        self.writing = threading.Event()

    def generate(self, input_ids=None, stopping_criteria=(), **_):
        self.calls += 1
        tokens = self.tokens
        self.writing.set()
        for _ in range(tokens):
            time.sleep(0.001)
            input_ids = torch.cat([input_ids, input_ids[:, :1]], dim=1)
            if any(bool(criterion(input_ids, None).all()) for criterion in stopping_criteria):
                break
        return input_ids


class Inputs(dict):
    input_ids = property(lambda self: self["input_ids"])

    def to(self, _device):
        return self


class Reader:
    """The processor: a prompt goes in as its number, and comes back as the reply to it."""

    def __init__(self):
        self.prompts = []
        self.lock = threading.Lock()

    def apply_chat_template(self, messages, **_):
        return messages[0]["content"][-1]["text"]

    def __call__(self, text, **_):
        with self.lock:
            self.prompts.append(text[0])
            return Inputs(input_ids=torch.tensor([[len(self.prompts) - 1]]))

    def batch_decode(self, rows, **_):
        return [fake_generate(self.prompts[int(rows[0][0])])]


@pytest.fixture
def model(monkeypatch, tmp_path):
    slow, reader = SlowQwen(), Reader()
    monkeypatch.setattr(p, "get_vl_model", lambda: (slow, reader))
    monkeypatch.setattr(p, "MARK_BY", "whole")        # its replies give the marks (by pieces: test_marking_by_pieces.py)
    monkeypatch.setattr(p, "INTERNAL_API_TOKEN", "")
    monkeypatch.setattr(p, "TEMP_IMAGE_DIR", tmp_path / "images")
    monkeypatch.setattr(p, "_evaluation_slots", cancellation.Line(1))
    monkeypatch.setattr(p, "MAX_CONCURRENT_EVALUATIONS", 1)
    monkeypatch.setattr(p, "_inflight", {"running": 0, "waiting": 0, "served": 0, "stopped": 0, "rejected": 0})
    p._KEY_EXTRACTION_CACHE.clear()
    return slow


def serve(app):
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=0, log_level="warning", lifespan="off"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    while not server.started:
        time.sleep(0.01)
    yield f"http://127.0.0.1:{server.servers[0].sockets[0].getsockname()[1]}"
    server.should_exit = True
    thread.join(10)


@pytest.fixture
def url(model):
    yield from serve(p.app)


@pytest.fixture
def pool():
    with ThreadPoolExecutor(6) as threads:
        yield threads


def send(url, run_id, timeout=30.0, path="/evaluate-text", **body):
    body = body or {"paper": copy.deepcopy(PAPER), "student_answer_text": STUDENT}
    return httpx.post(url + path, json=body, timeout=timeout, headers={"X-Trace-Run-Id": run_id})


def cancel(url, run_id):
    return httpx.post(f"{url}/v1/cancel", json={"run_id": run_id}, timeout=20.0).json()


def wait_for(condition, seconds=10.0):
    until = time.time() + seconds
    while not condition():
        assert time.time() < until, "it did not happen in time"
        time.sleep(0.01)


def runs():
    """backend run id → its record, of the runs of this test."""
    return {r.meta.get("backend_run_id"): r for r in telemetry._runs.values()}


def marks(response):
    return [(q["questionId"], q["marks"], q["status"]) for q in response.json()["questions"]]


def pdf(pages=2) -> str:
    import pymupdf
    doc = pymupdf.open()
    for _ in range(pages):
        doc.new_page().insert_text((72, 72), "Q1. (b) Mitochondria")
    return base64.b64encode(doc.tobytes()).decode()


def test_an_evaluation_is_stopped_and_the_next_one_gets_its_marks(url, model, pool):
    model.tokens = 2
    expected = send(url, "alone")
    assert expected.status_code == 200, expected.text
    model.tokens = 100_000
    model.writing.clear()

    first = pool.submit(send, url, "run-1")
    assert model.writing.wait(20)
    second = pool.submit(send, url, "run-2")
    wait_for(lambda: p._inflight["waiting"] == 1)
    model.tokens = 2

    t = time.time()
    answer = cancel(url, "run-1")
    assert (answer["found"], answer["stopped"]) == (1, True)
    assert time.time() - t < 3, "every question of it ends, not only the one the model was writing"
    assert first.result(5).status_code == 499 and first.result().json()["error"] == "canceled"

    assert second.result(20).status_code == 200
    assert marks(second.result()) == marks(expected) and len(marks(expected)) > 8
    assert p._inflight == {"running": 0, "waiting": 0, "served": 2, "stopped": 1, "rejected": 0}
    assert not p._vl_model_lock.locked()
    assert {k: runs()[k].status for k in ("alone", "run-1", "run-2")} == {"alone": "ok", "run-1": "canceled", "run-2": "ok"}
    assert telemetry.aggregate(runs()["run-1"].calls)["failed"] == 0, "a stopped model call is not a failed one"


def test_a_waiting_evaluation_is_taken_out_of_the_line(url, model, pool):
    first = pool.submit(send, url, "run-3")
    assert model.writing.wait(20)
    waiting = pool.submit(send, url, "run-4")
    wait_for(lambda: p._inflight["waiting"] == 1)
    calls = model.calls

    assert cancel(url, "run-4")["stopped"] is True
    assert waiting.result(5).status_code == 499
    assert not first.done() and p._inflight["running"] == 1 and p._inflight["waiting"] == 0
    assert "run-4" not in runs() and model.calls == calls, "it never began"
    cancel(url, "run-3")
    assert first.result(5).status_code == 499


def test_a_caller_that_hangs_up_frees_the_model_and_the_page_images(url, model):
    seen = []
    watcher = threading.Thread(target=lambda: (model.writing.wait(20), seen.extend(p.TEMP_IMAGE_DIR.rglob("*.png"))))
    watcher.start()
    with pytest.raises(httpx.TimeoutException):
        send(url, "run-5", timeout=4.0, paper=copy.deepcopy(PAPER), student_answer_text=STUDENT, student_pdf_base64=pdf())
    watcher.join(20)
    wait_for(lambda: p._inflight["stopped"] == 1)
    assert not p._vl_model_lock.locked()
    assert len(seen) == 2 and not list(p.TEMP_IMAGE_DIR.rglob("*.png"))
    # Its id was not stopped by anyone, so the same run may come again (the backend restarted).
    model.tokens = 2
    assert send(url, "run-5").status_code == 200


def test_a_stop_during_the_ocr_ends_the_ocr_too(url, model, pool, monkeypatch):
    reading, gone, sent = threading.Event(), threading.Event(), {}

    async def ocr_server(scope, receive, send_):
        sent.update({k.decode(): v.decode() for k, v in scope["headers"]})
        while True:
            message = await receive()
            if message["type"] == "http.disconnect":
                gone.set()
                return
            if not message.get("more_body"):
                reading.set()          # the whole file is there: it reads, and would answer much later

    servers = serve(ocr_server)
    monkeypatch.setattr(ocr_routing, "OCR_SERVER_URL", next(servers) + "/ocrOutput")
    monkeypatch.setattr(ocr_routing, "OCR_FALLBACK_URL", "")
    monkeypatch.setattr(p, "_ocr_client", None)
    first = pool.submit(send, url, "run-6", path="/v1/evaluate", paper=copy.deepcopy(PAPER), studentFileBase64=pdf())
    assert reading.wait(20) and not gone.is_set()
    assert sent["x-trace-run-id"] == "run-6", "the OCR server knows the run by the same id"
    assert cancel(url, "run-6")["stopped"] is True
    assert first.result(5).status_code == 499
    assert gone.wait(5) and model.calls == 0
    next(servers, None)


def test_preparing_an_exam_can_be_stopped(url, model, pool, monkeypatch):
    started = threading.Event()

    def slow(*_):
        started.set()
        while True:
            cancellation.check()
            time.sleep(0.01)

    monkeypatch.setattr(p, "preprocess_exam_rubrics", slow)
    first = pool.submit(send, url, "run-7", path="/preprocess-exam", exam_id="stop-me", paper=copy.deepcopy(PAPER))
    assert started.wait(20)
    assert cancel(url, "run-7")["stopped"] is True
    assert first.result(5).status_code == 499
    assert [r.status for r in telemetry._runs.values() if r.meta.get("exam_id") == "stop-me"] == ["canceled"]


def test_the_report_says_stopped_and_not_failed():
    assert report._overall(["canceled"]) == report._overall(["ok", "canceled"]) == "canceled"
    assert report._overall(["running", "canceled"]) == "running"
