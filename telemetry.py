"""
telemetry.py — what each evaluation cost in tokens, time and memory (the data behind GET /report).

Every model call records what it was for (purpose), the LangGraph agent and the question it
belongs to, tokens in (text + image) and out, its reply limit and whether the reply hit it, the
seconds spent preparing / waiting for the GPU / to the first token / decoding, the prompt-processing
and decoding speed, the VRAM peak, the estimated KV cache and the share of the context window used.

A run (one evaluation, or one /preprocess-exam) adds its calls up by purpose, agent and question,
and keeps how long each agent took, what the run held in memory (its LangGraph state) and a memory
snapshot taken at the end.

The last TELEMETRY_KEEP_RUNS runs stay in memory. Each finished run is also appended to
logs/telemetry/runs-YYYY-MM-DD.jsonl (TELEMETRY_SAVE=false turns that off), so the report keeps its
history across restarts. Files dated more than TELEMETRY_KEEP_DAYS days ago (default 14; 0 keeps them
all) are deleted when the server starts and when a new day begins. Prompts and replies are kept only
with TELEMETRY_SAVE_TEXT=true (they hold student answers). The settings come from the environment
or .env; a trailing "# note" is ignored and a value that is not valid means the default.

Pure Python; torch and psutil are used when present. Nothing here may break an evaluation.
"""
from __future__ import annotations

import contextvars
import dataclasses
import json
import logging
import os
import statistics
import sys
import threading
import time
from collections import OrderedDict
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Optional

from log_files import env_flag, env_int, env_text, remove_older_than

logger = logging.getLogger("pipeline6.telemetry")

_ROOT = Path(__file__).resolve().parent
KEEP_RUNS = env_int("TELEMETRY_KEEP_RUNS", 100, minimum=1)
SAVE = env_flag("TELEMETRY_SAVE", True)
SAVE_TEXT = env_flag("TELEMETRY_SAVE_TEXT", False)
DIR = Path(env_text("TELEMETRY_DIR") or _ROOT / "logs" / "telemetry")
KEEP_DAYS = env_int("TELEMETRY_KEEP_DAYS", 14, minimum=0)    # 0: saved files are never deleted
TEXT_CHARS = 1500
OUTSIDE_KEEP = 200
# Local models have no per-token bill: a call costs the GPU time it used. Set the price of one GPU
# hour (yours, or your cloud's) to see money; 0 shows GPU seconds only. Use the same value on the
# OCR server, which shares the GPU.
GPU_COST_PER_HOUR = float(os.getenv("GPU_COST_PER_HOUR", "0") or 0)
COST_CURRENCY = os.getenv("COST_CURRENCY", "USD").strip() or "USD"


def gpu_cost(seconds: float) -> Optional[float]:
    """What `seconds` of GPU time cost, or None when no price is set."""
    return round(seconds * GPU_COST_PER_HOUR / 3600.0, 6) if GPU_COST_PER_HOUR > 0 else None

# What a model call is for → its name on the dashboard and in LangSmith.
PURPOSES: Dict[str, str] = {
    "key_extract": "Reading the uploaded model answer",
    "scheme_read": "Reading a marking scheme",
    "map_check": "Checking an answer match",
    "map_search": "Searching for an answer",
    "sheet_page": "Whole-sheet read (page image)",
    "sheet_text": "Whole-sheet read (text)",
    "text_eval": "Marking the writing",
    "diagram_eval": "Marking the diagram",
    "self_test": "Start-up self-test",
    "model": "Other model call",
}


# The error of a model call that ended because its evaluation was stopped: not a failure.
STOPPED = "stopped"


def purpose_label(purpose: str) -> str:
    return PURPOSES.get(purpose, purpose)


# ── Records ─────────────────────────────────────────────────────────────────────

@dataclasses.dataclass
class CallRecord:
    """One model call."""
    seq: int = 0
    run_id: str = ""
    purpose: str = "model"
    agent: str = ""
    question: str = ""
    detail: str = ""
    started_at: float = 0.0              # time.time() when the call was made
    images: int = 0
    image_sizes: List[str] = dataclasses.field(default_factory=list)   # "1232x1736" as the model saw them
    input_tokens: int = 0                # whole prompt, images included
    image_tokens: int = 0
    text_tokens: int = 0                 # system + user
    system_tokens: int = 0               # chat template: system prompt, role markers, image markers
    user_tokens: int = 0                 # the prompt the pipeline wrote (question, answers, rubric …)
    output_tokens: int = 0
    max_new_tokens: int = 0
    hit_limit: bool = False              # the reply reached max_new_tokens: probably cut off
    prep_s: float = 0.0                  # building the prompt, reading and resizing images (CPU)
    wait_s: float = 0.0                  # waiting for the GPU while another call generated
    ttft_s: Optional[float] = None       # GPU start → first token (images encoded + prompt processed)
    decode_s: Optional[float] = None     # first token → last token
    gen_s: float = 0.0                   # the whole GPU turn
    total_s: float = 0.0                 # prep + wait + GPU turn + decoding the reply
    prefill_tps: Optional[float] = None  # prompt tokens processed per second
    decode_tps: Optional[float] = None   # reply tokens generated per second
    vram_before_mb: Optional[float] = None
    vram_peak_mb: Optional[float] = None
    kv_cache_mb: Optional[float] = None  # estimate: prompt + reply tokens × KV bytes per token
    context_pct: Optional[float] = None  # prompt + reply as a share of the context window
    oom_retry: bool = False
    cost: Optional[float] = None         # gen_s × GPU_COST_PER_HOUR
    ok: bool = True
    error: str = ""
    prompt: str = ""                     # only with TELEMETRY_SAVE_TEXT=true
    reply: str = ""

    def finish(self) -> None:
        """Fill in the numbers that follow from the measured ones."""
        self.text_tokens = max(0, self.input_tokens - self.image_tokens)
        if self.user_tokens:
            self.user_tokens = min(self.user_tokens, self.text_tokens)
            self.system_tokens = self.text_tokens - self.user_tokens
        self.cost = gpu_cost(self.gen_s or 0.0)
        self.hit_limit = bool(self.max_new_tokens and self.output_tokens >= self.max_new_tokens)
        if self.ttft_s and self.ttft_s > 0 and self.input_tokens:
            self.prefill_tps = round(self.input_tokens / self.ttft_s, 1)
        if self.decode_s and self.decode_s > 0 and self.output_tokens > 1:
            self.decode_tps = round((self.output_tokens - 1) / self.decode_s, 2)
        elif self.gen_s > 0 and self.output_tokens and self.ttft_s is None:
            self.decode_tps = round(self.output_tokens / self.gen_s, 2)   # no streamer timing: whole turn
        per_token = _profile.get("kv_bytes_per_token")
        if per_token:
            self.kv_cache_mb = round((self.input_tokens + self.output_tokens) * per_token / 2 ** 20, 1)
        window = _profile.get("context_window")
        if window:
            self.context_pct = round(100.0 * (self.input_tokens + self.output_tokens) / window, 2)
        for name in ("prep_s", "wait_s", "gen_s", "total_s"):
            setattr(self, name, round(getattr(self, name) or 0.0, 3))
        for name in ("ttft_s", "decode_s"):
            value = getattr(self, name)
            if value is not None:
                setattr(self, name, round(value, 3))


@dataclasses.dataclass
class RunRecord:
    """One evaluation (kind "evaluation") or one /preprocess-exam (kind "preprocess")."""
    run_id: str
    kind: str = "evaluation"
    status: str = "running"              # running / ok / failed / canceled (stopped)
    started_at: float = 0.0
    ended_at: Optional[float] = None
    meta: Dict[str, Any] = dataclasses.field(default_factory=dict)
    calls: List[CallRecord] = dataclasses.field(default_factory=list)
    agents: List[Dict[str, Any]] = dataclasses.field(default_factory=list)
    counters: Dict[str, int] = dataclasses.field(default_factory=dict)
    result: Dict[str, Any] = dataclasses.field(default_factory=dict)
    state: List[Dict[str, Any]] = dataclasses.field(default_factory=list)
    memory: Dict[str, Any] = dataclasses.field(default_factory=dict)
    error: str = ""
    trace_id: str = ""                   # LangSmith trace, when tracing is on
    # CPU seconds this process used while the run went on, the average cores that is, and whether
    # another run overlapped it (then the CPU time is shared between them): see _resources.
    resources: Dict[str, Any] = dataclasses.field(default_factory=dict)


_lock = threading.RLock()
_runs: "OrderedDict[str, RunRecord]" = OrderedDict()
_outside: List[CallRecord] = []          # calls made outside any run (start-up self-test, …)
_history_loaded = False
_profile: Dict[str, Any] = {}
_cache_reporters: Dict[str, Callable[[], List[Dict[str, Any]]]] = {}

_version = 0                             # +1 when a run starts or finishes (the dashboard listens)
_cpu_at_start: Dict[str, float] = {}     # run id → this process's CPU seconds when the run started


def version() -> int:
    """Changes when a run starts or finishes: GET /telemetry/stream pushes it to the dashboard."""
    return _version


def _bump() -> None:
    global _version
    with _lock:
        _version += 1


_current_run: "contextvars.ContextVar[Optional[str]]" = contextvars.ContextVar("telemetry_run", default=None)
_labels: "contextvars.ContextVar[Dict[str, str]]" = contextvars.ContextVar("telemetry_labels", default={})


# ── Context: which run, agent, question a call belongs to ───────────────────────

@contextmanager
def labels(**values: Optional[str]) -> Iterator[None]:
    """Label the model calls made inside the block (purpose, question, detail, agent).
    A value left None keeps the outer label."""
    merged = dict(_labels.get())
    merged.update({k: v for k, v in values.items() if v is not None})
    token = _labels.set(merged)
    try:
        yield
    finally:
        _labels.reset(token)


@contextmanager
def agent(name: str) -> Iterator[None]:
    """A LangGraph agent (node): its calls carry its name, and its time is kept with the run."""
    run = get_run(_current_run.get() or "", load=False)
    t0 = time.time()
    ok = True
    try:
        with labels(agent=name):
            yield
    except BaseException:
        ok = False
        raise
    finally:
        if run is not None:
            with _lock:
                run.agents.append({"name": name, "start_s": round(t0 - run.started_at, 3),
                                   "seconds": round(time.time() - t0, 3), "ok": ok})


def process_cpu_seconds() -> Optional[float]:
    """CPU seconds (user + system, all threads) this process has used so far; None without psutil."""
    try:
        import psutil
        t = psutil.Process().cpu_times()
        return float(t.user + t.system)
    except Exception:
        return None


def _resources(run: RunRecord, now: Optional[float] = None) -> Dict[str, Any]:
    """What the run cost the CPU: the process's CPU seconds between its start and end (or now),
    the average number of cores that kept busy, the memory at the end, and the other runs that
    overlapped it — their work is in the same CPU seconds, so then the figure is not this run's alone."""
    start_cpu = _cpu_at_start.get(run.run_id)
    end = run.ended_at or now or time.time()
    out: Dict[str, Any] = {}
    cpu_now = process_cpu_seconds()
    if start_cpu is not None and cpu_now is not None:
        wall = max(end - run.started_at, 1e-6)
        out["cpu_s"] = round(cpu_now - start_cpu, 1)
        out["cores_avg"] = round((cpu_now - start_cpu) / wall, 2)
    with _lock:
        # A run with no end that is not running (the server stopped during it) has no known span.
        others = [r.run_id for r in _runs.values()
                  if r.run_id != run.run_id and (r.ended_at is not None or r.status == "running")
                  and r.started_at < end and (r.ended_at or time.time()) > run.started_at]
    out["overlapped_runs"] = others
    out["logical_cpus"] = os.cpu_count()
    return out


def live_resources(run_id: str) -> Dict[str, Any]:
    """A run's CPU figures: saved ones when it has finished, else measured up to now."""
    run = get_run(run_id, load=False)
    if run is None:
        return {}
    if run.status != "running":
        return dict(run.resources)
    try:
        return _resources(run, time.time())
    except Exception:
        return {}


def start_run(run_id: str, kind: str = "evaluation", **meta: Any) -> "contextvars.Token":
    """Start collecting the calls made in this context (and the threads it hands work to)."""
    _ensure_history()
    run = RunRecord(run_id=run_id, kind=kind, started_at=time.time(),
                    meta={k: v for k, v in meta.items() if v is not None and v != ""})
    cpu = process_cpu_seconds()
    with _lock:
        if cpu is not None:
            _cpu_at_start[run_id] = cpu
        _runs[run_id] = run
        _runs.move_to_end(run_id)
        _trim()
    _bump()
    return _current_run.set(run_id)


def finish_run(run_id: str, token: Optional["contextvars.Token"] = None, *, status: str = "ok",
               error: str = "", state: Optional[Dict[str, Any]] = None,
               result: Optional[Dict[str, Any]] = None) -> Optional[RunRecord]:
    """Close a run: totals, what it held in memory, a memory snapshot; append it to today's file."""
    if token is not None:
        try:
            _current_run.reset(token)
        except Exception:
            pass
    run = get_run(run_id, load=False)
    if run is None:
        return None
    try:
        snapshot_state = describe_state(state) if state else []
        snapshot_memory = memory_snapshot()
    except Exception as e:  # never let the bookkeeping fail an evaluation
        logger.warning(f"[Telemetry] Could not take the end-of-run snapshot: {e}")
        snapshot_state, snapshot_memory = [], {}
    with _lock:
        run.ended_at = time.time()
        run.status = status
        run.error = (error or "")[:500]
        run.result = result or {}
        run.state = snapshot_state
        run.memory = snapshot_memory
    try:
        run.resources = _resources(run)
    except Exception as e:
        logger.warning(f"[Telemetry] Could not measure the run's CPU time: {e}")
    with _lock:
        _cpu_at_start.pop(run_id, None)
    _save(run)
    _bump()
    return run


def set_trace(run_id: str, trace_id: str) -> None:
    run = get_run(run_id, load=False)
    if run is not None and trace_id:
        run.trace_id = trace_id


def current_run_id() -> Optional[str]:
    return _current_run.get()


def count(name: str, n: int = 1) -> None:
    """Count something that saved or cost a model call (cache hits, parts marked by rule, …)."""
    run = get_run(_current_run.get() or "", load=False)
    if run is not None:
        with _lock:
            run.counters[name] = run.counters.get(name, 0) + n


def begin_call(max_new_tokens: int) -> CallRecord:
    """A new call record, labelled from the context (fill in the numbers, then record_call)."""
    lab = _labels.get()
    return CallRecord(run_id=_current_run.get() or "", purpose=lab.get("purpose", "model"),
                      agent=lab.get("agent", ""), question=lab.get("question", ""),
                      detail=lab.get("detail", ""), started_at=time.time(), max_new_tokens=max_new_tokens)


def record_call(call: CallRecord, prompt: str = "", reply: str = "") -> None:
    try:
        call.finish()
        if SAVE_TEXT:
            call.prompt, call.reply = prompt[:TEXT_CHARS], reply[:TEXT_CHARS]
        run = get_run(call.run_id, load=False) if call.run_id else None
        with _lock:
            if run is not None:
                call.seq = len(run.calls) + 1
                run.calls.append(call)
            else:
                call.seq = len(_outside) + 1
                _outside.append(call)
                del _outside[:-OUTSIDE_KEEP]
    except Exception as e:
        logger.warning(f"[Telemetry] Could not record a model call: {e}")


class TokenClock:
    """A generate() streamer that only notes times. generate() first passes the prompt (ignored),
    then one put() per new token; the .cpu() it does for that waits for the GPU, so the times are
    real (no extra sync is added)."""

    def __init__(self) -> None:
        self.first: Optional[float] = None
        self.last: Optional[float] = None
        self.tokens = 0
        self._prompt_seen = False

    def put(self, value: Any) -> None:
        if not self._prompt_seen:
            self._prompt_seen = True
            return
        now = time.time()
        if self.first is None:
            self.first = now
        self.last = now
        self.tokens += 1

    def end(self) -> None:
        pass


# ── The model: context window, KV cache, image tokens ───────────────────────────

def set_model_profile(model: Any, processor: Any, runtime: Dict[str, Any]) -> None:
    """Read what the dashboard shows about the model once, after it loaded."""
    try:
        cfg = model.config
        text = getattr(cfg, "text_config", None) or cfg

        def pick(name: str, default: Any = None) -> Any:
            value = getattr(text, name, None)
            if value is None:
                value = getattr(cfg, name, None)
            return default if value is None else value

        layers = int(pick("num_hidden_layers", 0) or 0)
        heads = int(pick("num_attention_heads", 0) or 0)
        kv_heads = int(pick("num_key_value_heads", heads) or heads)
        hidden = int(pick("hidden_size", 0) or 0)
        head_dim = int(pick("head_dim", 0) or (hidden // heads if heads else 0))
        dtype = str(runtime.get("dtype") or getattr(model, "dtype", "float32")).replace("torch.", "")
        dtype_bytes = {"float32": 4, "bfloat16": 2, "float16": 2}.get(dtype, 4)
        if runtime.get("quantized_4bit"):
            dtype_bytes = 2   # 4-bit weights, but the KV cache stays in the 16-bit compute dtype
        params = sum(p.numel() for p in model.parameters())
        weights = model.get_memory_footprint() if hasattr(model, "get_memory_footprint") else None
        ip = getattr(processor, "image_processor", None)
        patch = int(getattr(ip, "patch_size", 14) or 14)
        merge = int(getattr(ip, "merge_size", 2) or 2)
        size = getattr(ip, "size", None) or {}
        def edge(name: str) -> Any:   # dict in transformers 4, SizeDict (attributes) in 5
            return size.get(name) if isinstance(size, dict) else getattr(size, name, None)

        min_px = getattr(ip, "min_pixels", None) or edge("shortest_edge")
        max_px = getattr(ip, "max_pixels", None) or edge("longest_edge")
        unit = (patch * merge) ** 2
        tokenizer = getattr(processor, "tokenizer", None)
        _profile.clear()
        _profile.update({
            "model": runtime.get("model") or str(getattr(cfg, "_name_or_path", "")),
            "context_window": int(pick("max_position_embeddings", 0) or 0),
            "sliding_window": int(pick("sliding_window", 0) or 0) if pick("use_sliding_window", False) else None,
            "layers": layers, "attention_heads": heads, "kv_heads": kv_heads, "head_dim": head_dim,
            "hidden_size": hidden, "dtype": dtype,
            "kv_bytes_per_token": 2 * layers * kv_heads * head_dim * dtype_bytes,
            "parameters": int(params), "weights_bytes": int(weights) if weights else None,
            "vocab_size": len(tokenizer) if tokenizer is not None else pick("vocab_size"),
            "image_token_id": getattr(cfg, "image_token_id", None),
            "image_patch": patch, "image_merge": merge,
            "image_min_pixels": int(min_px) if min_px else None,
            "image_max_pixels": int(max_px) if max_px else None,
            "image_tokens_min": int(min_px // unit) if min_px else None,
            "image_tokens_max": int(max_px // unit) if max_px else None,
            "device": runtime.get("device"), "attn": runtime.get("attn"),
            "quantized_4bit": bool(runtime.get("quantized_4bit")),
            "vram_limit_gb": runtime.get("vram_limit_gb"),
            "decoding": "greedy",
        })
    except Exception as e:
        logger.warning(f"[Telemetry] Could not read the model profile: {e}")


def profile() -> Dict[str, Any]:
    return dict(_profile)


def register_cache_reporter(name: str, fn: Callable[[], List[Dict[str, Any]]]) -> None:
    """fn() → [{"name", "entries", "max"?, "bytes"?, "note"?}] for the memory panel."""
    _cache_reporters[name] = fn


def gpu_snapshot() -> Optional[Dict[str, Any]]:
    try:
        import torch
        if not torch.cuda.is_available() or not torch.cuda.is_initialized():
            return None
        free, total = torch.cuda.mem_get_info(0)
        return {
            "device": torch.cuda.get_device_name(0),
            "total_mb": _mb(total), "free_mb": _mb(free), "used_all_processes_mb": _mb(total - free),
            "allocated_mb": _mb(torch.cuda.memory_allocated(0)),
            "reserved_mb": _mb(torch.cuda.memory_reserved(0)),
            "peak_mb": _mb(torch.cuda.max_memory_allocated(0)),
        }
    except Exception:
        return None


def memory_snapshot() -> Dict[str, Any]:
    snap: Dict[str, Any] = {"at": time.time(), "gpu": gpu_snapshot(), "process": None, "system": None, "caches": []}
    try:
        import psutil
        proc = psutil.Process()
        vm = psutil.virtual_memory()
        snap["process"] = {"rss_mb": _mb(proc.memory_info().rss), "threads": proc.num_threads()}
        snap["system"] = {"total_mb": _mb(vm.total), "available_mb": _mb(vm.available), "used_percent": vm.percent}
    except Exception:
        pass
    for name, fn in list(_cache_reporters.items()):
        try:
            snap["caches"].extend(fn() or [])
        except Exception as e:
            snap["caches"].append({"name": name, "error": str(e)[:200]})
    if _profile.get("weights_bytes"):
        snap["model_weights_mb"] = _mb(_profile["weights_bytes"])
    with _lock:
        snap["telemetry"] = {"runs_in_memory": len(_runs), "keep": KEEP_RUNS,
                             "saved_to": str(DIR) if SAVE else None, "save_text": SAVE_TEXT}
    return snap


def _mb(n: float) -> float:
    return round(float(n) / 2 ** 20, 1)


# ── What a run held in memory (its LangGraph state) ─────────────────────────────

def approx_size(obj: Any, node_budget: int = 300_000) -> int:
    """Approximate bytes of an object and everything it holds (shared objects counted once)."""
    seen: set = set()
    stack = [obj]
    total = 0
    nodes = 0
    while stack and nodes < node_budget:
        o = stack.pop()
        if id(o) in seen:
            continue
        seen.add(id(o))
        nodes += 1
        try:
            nbytes = getattr(o, "nbytes", None)
            if isinstance(nbytes, int) and not isinstance(o, (str, bytes)):
                total += nbytes          # numpy arrays / tensors: their data
                continue
            total += sys.getsizeof(o)
        except Exception:
            continue
        if isinstance(o, (str, bytes, bytearray, int, float, bool)) or o is None:
            continue
        if isinstance(o, dict):
            stack.extend(o.keys())
            stack.extend(o.values())
        elif isinstance(o, (list, tuple, set, frozenset)):
            stack.extend(o)
        elif hasattr(o, "__dict__"):
            stack.extend(vars(o).values())
        elif hasattr(o, "__slots__"):
            stack.extend(getattr(o, s) for s in o.__slots__ if hasattr(o, s))
    return total


def _items(value: Any) -> Optional[int]:
    try:
        return len(value) if isinstance(value, (str, bytes, list, tuple, dict, set)) else None
    except Exception:
        return None


def describe_state(state: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Each key of the final LangGraph state: type, items, approximate bytes in memory (and, for
    lists of files such as the page images, their size on disk) — biggest first."""
    rows: List[Dict[str, Any]] = []
    for key, value in state.items():
        try:
            row: Dict[str, Any] = {"key": key, "type": type(value).__name__, "items": _items(value),
                                   "bytes": approx_size(value)}
            if isinstance(value, list) and value and all(isinstance(v, str) for v in value[:3]):
                files = [v for v in value if isinstance(v, str) and len(v) < 500 and os.path.isfile(v)]
                if files:
                    row["files"] = len(files)
                    row["disk_bytes"] = sum(os.path.getsize(f) for f in files)
            rows.append(row)
        except Exception as e:
            rows.append({"key": key, "type": type(value).__name__, "error": str(e)[:100]})
    rows.sort(key=lambda r: r.get("bytes") or 0, reverse=True)
    return rows


# ── Totals ──────────────────────────────────────────────────────────────────────

def _p95(values: List[float]) -> Optional[float]:
    if not values:
        return None
    ordered = sorted(values)
    return round(ordered[min(len(ordered) - 1, int(round(0.95 * (len(ordered) - 1))))], 3)


def aggregate(calls: List[CallRecord]) -> Dict[str, Any]:
    """Totals and speeds of a group of calls (speeds weighted by tokens, not averaged per call)."""
    ttfts = [c.ttft_s for c in calls if c.ttft_s is not None]
    decoded = [c for c in calls if c.decode_s and c.output_tokens > 1]
    prefilled = [c for c in calls if c.ttft_s and c.input_tokens]
    seen_keys: Dict[tuple, int] = {}
    for c in calls:
        if c.purpose in ("text_eval", "diagram_eval") and c.question:
            seen_keys[(c.purpose, c.question)] = seen_keys.get((c.purpose, c.question), 0) + 1
    vram = [c.vram_peak_mb for c in calls if c.vram_peak_mb is not None]
    kv = [c.kv_cache_mb for c in calls if c.kv_cache_mb is not None]
    inp = sum(c.input_tokens for c in calls)
    out = sum(c.output_tokens for c in calls)
    return {
        "calls": len(calls),
        "failed": sum(1 for c in calls if not c.ok and c.error != STOPPED),
        "retries": sum(n - 1 for n in seen_keys.values()),
        "images": sum(c.images for c in calls),
        "input_tokens": inp,
        "image_tokens": sum(c.image_tokens for c in calls),
        "text_tokens": sum(c.text_tokens for c in calls),
        "system_tokens": sum(c.system_tokens for c in calls),
        "user_tokens": sum(c.user_tokens for c in calls),
        "output_tokens": out,
        "total_tokens": inp + out,
        "hit_limit": sum(1 for c in calls if c.hit_limit),
        "oom_retries": sum(1 for c in calls if c.oom_retry),
        "prep_s": round(sum(c.prep_s for c in calls), 2),
        "wait_s": round(sum(c.wait_s for c in calls), 2),
        "gen_s": round(sum(c.gen_s for c in calls), 2),
        "cost": gpu_cost(sum(c.gen_s for c in calls)),
        "ttft_avg_s": round(statistics.fmean(ttfts), 3) if ttfts else None,
        "ttft_p50_s": round(statistics.median(ttfts), 3) if ttfts else None,
        "ttft_p95_s": _p95(ttfts),
        "ttft_max_s": round(max(ttfts), 3) if ttfts else None,
        "prefill_tps": round(sum(c.input_tokens for c in prefilled) / sum(c.ttft_s for c in prefilled), 1)
        if prefilled else None,
        "decode_tps": round(sum(c.output_tokens - 1 for c in decoded) / sum(c.decode_s for c in decoded), 2)
        if decoded else None,
        "largest_prompt": max((c.input_tokens for c in calls), default=0),
        "max_new_tokens": max((c.max_new_tokens for c in calls), default=0),
        "largest_reply": max((c.output_tokens for c in calls), default=0),
        "vram_peak_mb": round(max(vram), 1) if vram else None,
        "kv_cache_peak_mb": round(max(kv), 1) if kv else None,
    }


def _group(calls: List[CallRecord], key: Callable[[CallRecord], str]) -> Dict[str, Dict[str, Any]]:
    groups: Dict[str, List[CallRecord]] = {}
    for c in calls:
        groups.setdefault(key(c) or "-", []).append(c)
    return {k: aggregate(v) for k, v in groups.items()}


def summarize(run: RunRecord) -> Dict[str, Any]:
    calls = list(run.calls)
    totals = aggregate(calls)
    window = _profile.get("context_window") or 0
    return {
        "totals": totals,
        "by_purpose": _group(calls, lambda c: c.purpose),
        "by_agent": _group(calls, lambda c: c.agent),
        "by_question": _group(calls, lambda c: c.question),
        "context_window": window or None,
        "largest_prompt_pct": round(100.0 * totals["largest_prompt"] / window, 2) if window else None,
    }


def run_to_dict(run: RunRecord, with_calls: bool = True) -> Dict[str, Any]:
    with _lock:
        data = {
            "run_id": run.run_id, "kind": run.kind, "status": run.status,
            "started_at": run.started_at, "ended_at": run.ended_at,
            "seconds": round((run.ended_at or time.time()) - run.started_at, 2),
            "meta": dict(run.meta), "counters": dict(run.counters), "result": dict(run.result),
            "error": run.error, "trace_id": run.trace_id,
            "summary": summarize(run), "resources": dict(run.resources),
        }
        if with_calls:
            data.update({
                "calls": [dataclasses.asdict(c) for c in run.calls],
                "agents": list(run.agents), "state": list(run.state), "memory": dict(run.memory),
            })
    return data


def _run_from_dict(data: Dict[str, Any]) -> RunRecord:
    call_fields = {f.name for f in dataclasses.fields(CallRecord)}
    run = RunRecord(run_id=str(data.get("run_id")), kind=data.get("kind", "evaluation"),
                    status=data.get("status", "ok"), started_at=float(data.get("started_at") or 0),
                    ended_at=data.get("ended_at"), meta=data.get("meta") or {},
                    counters=data.get("counters") or {}, result=data.get("result") or {},
                    error=data.get("error") or "", trace_id=data.get("trace_id") or "")
    run.calls = [CallRecord(**{k: v for k, v in c.items() if k in call_fields}) for c in data.get("calls") or []]
    run.agents = data.get("agents") or []
    run.state = data.get("state") or []
    run.memory = data.get("memory") or {}
    run.resources = data.get("resources") or {}
    if run.status == "running":
        run.status = "interrupted"   # the server stopped while it ran
    return run


# ── Store ───────────────────────────────────────────────────────────────────────

def _trim() -> None:
    while len(_runs) > KEEP_RUNS:
        oldest = next((k for k, r in _runs.items() if r.status != "running"), None)
        if oldest is None:
            break
        _runs.pop(oldest)


def get_run(run_id: str, load: bool = True) -> Optional[RunRecord]:
    """A run by id; "last" = the newest one."""
    if load:
        _ensure_history()
    with _lock:
        if run_id == "last":
            return next(reversed(_runs.values()), None) if _runs else None
        return _runs.get(run_id)


def list_runs(limit: int = 50) -> List[Dict[str, Any]]:
    """Newest first, without the per-call rows."""
    _ensure_history()
    with _lock:
        runs = list(reversed(_runs.values()))[:limit]
    out = []
    for run in runs:
        t = aggregate(list(run.calls))
        out.append({
            "run_id": run.run_id, "kind": run.kind, "status": run.status,
            "started_at": run.started_at, "ended_at": run.ended_at,
            "seconds": round((run.ended_at or time.time()) - run.started_at, 2),
            "meta": dict(run.meta), "result": dict(run.result), "trace_id": run.trace_id,
            "calls": t["calls"], "input_tokens": t["input_tokens"], "output_tokens": t["output_tokens"],
            "gen_s": t["gen_s"], "wait_s": t["wait_s"], "hit_limit": t["hit_limit"], "failed": t["failed"],
            "cost": t["cost"],
        })
    return out


def all_runs() -> List[RunRecord]:
    """Every run in memory, newest first (the report builds its rows from these)."""
    _ensure_history()
    with _lock:
        return list(reversed(_runs.values()))


def delete_runs(run_ids: Optional[List[str]] = None, everything: bool = False) -> int:
    """Delete finished runs from memory and from the saved files: the ones named, or with
    everything=True every finished run (also the saved ones too old to be in memory).
    A run still going on is never deleted. Returns how many runs were deleted."""
    _ensure_history()
    with _lock:
        running = {k for k, r in _runs.items() if r.status == "running"}
        if everything:
            doomed = {k for k in _runs if k not in running}
        else:
            doomed = {k for k in (run_ids or []) if k not in running}
        removed = {k for k in list(_runs) if k in doomed}
        for k in removed:
            _runs.pop(k, None)
        if SAVE and DIR.is_dir():
            for f in sorted(DIR.glob("runs-*.jsonl")):
                try:
                    lines = f.read_text(encoding="utf-8").splitlines()
                    kept = []
                    for line in lines:
                        try:
                            rid = json.loads(line).get("run_id")
                        except Exception:
                            rid = None
                        if (everything and rid not in running) or (rid is not None and rid in doomed):
                            if rid:
                                removed.add(rid)
                            continue
                        kept.append(line)
                    if len(kept) != len(lines):
                        if kept:
                            tmp = f.with_suffix(".jsonl.tmp")
                            tmp.write_text("".join(x + "\n" for x in kept), encoding="utf-8")
                            os.replace(tmp, f)
                        else:
                            f.unlink(missing_ok=True)
                except Exception as e:
                    logger.warning(f"[Telemetry] Could not delete runs from {f}: {e}")
    _bump()
    return len(removed)


def outside_calls() -> Dict[str, Any]:
    with _lock:
        calls = list(_outside)
    return {"summary": aggregate(calls), "calls": [dataclasses.asdict(c) for c in calls[-50:]]}


_cleaned_on: Optional[str] = None     # the day old files were last deleted


def _remove_old_files() -> None:
    """Delete the saved files dated more than KEEP_DAYS days ago (none with KEEP_DAYS=0)."""
    global _cleaned_on
    today = datetime.now().strftime("%Y-%m-%d")
    with _lock:
        _cleaned_on = today
        removed = remove_older_than(DIR, "runs-", ".jsonl", KEEP_DAYS, today=today)
    if removed:
        logger.info(f"[Telemetry] Deleted {removed} saved file(s) older than {KEEP_DAYS} days (TELEMETRY_KEEP_DAYS)")


def _save(run: RunRecord) -> None:
    if not SAVE:
        return
    try:
        DIR.mkdir(parents=True, exist_ok=True)
        day = datetime.fromtimestamp(run.started_at).strftime("%Y-%m-%d")
        line = json.dumps(run_to_dict(run), ensure_ascii=False, default=str)
        with _lock, open(DIR / f"runs-{day}.jsonl", "a", encoding="utf-8") as f:
            f.write(line + "\n")
        if _cleaned_on != datetime.now().strftime("%Y-%m-%d"):   # a new day: old files go
            _remove_old_files()
    except Exception as e:
        logger.warning(f"[Telemetry] Could not save run {run.run_id}: {e}")


def _ensure_history() -> None:
    """Once per process: delete the files older than KEEP_DAYS days, then load the newest saved runs."""
    global _history_loaded
    if _history_loaded:
        return
    with _lock:
        if _history_loaded:
            return
        _history_loaded = True
        if not SAVE or not DIR.is_dir():
            return
        try:
            _remove_old_files()
            files = sorted(DIR.glob("runs-*.jsonl"))
            loaded: List[RunRecord] = []
            for f in reversed([f for f in files if f.exists()]):
                lines = f.read_text(encoding="utf-8").splitlines()
                for line in reversed(lines):
                    if len(loaded) >= KEEP_RUNS:
                        break
                    try:
                        loaded.append(_run_from_dict(json.loads(line)))
                    except Exception:
                        continue
                if len(loaded) >= KEEP_RUNS:
                    break
            # `loaded` is newest first. Saved runs are older than any run started since: they go first.
            ordered = [(r.run_id, r) for r in reversed(loaded) if r.run_id not in _runs] + list(_runs.items())
            _runs.clear()
            _runs.update(ordered)
            _trim()
        except Exception as e:
            logger.warning(f"[Telemetry] Could not load saved runs from {DIR}: {e}")
