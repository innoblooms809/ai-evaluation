"""
report.py — the data behind GET /report: one row per answer-sheet evaluation, with its OCR (the
OCR server's record of reading the sheet) and its AI marking (this server's run), side by side:
time, tokens in / out, pages, speed, CPU, and the machine and settings both ran on.

Only measured figures are reported. Where a figure was not recorded it is None and the page says
"not recorded"; nothing is estimated or filled in. How an evaluation's OCR was found is always
stated (pairing.basis):

  run_id       the backend sent the same run id to the OCR server and to this server (one attempt)
  same_text    this attempt did not run the OCR; an earlier OCR of the same sheet produced exactly
               the text this evaluation received (same number of characters)
  latest       the latest OCR of the same sheet that finished before the evaluation started
               (evaluations recorded before run ids and text lengths were kept; or the length
               differs, which is then shown)
  none         no OCR record of this sheet before the evaluation

Pure Python: pipeline6.py fetches the OCR server's documents and passes them in; the functions
here only combine. Deleting data (POST /report/clear) also goes through here.
"""
from __future__ import annotations

import json
import os
import platform
import socket
import sys
import time
from functools import lru_cache
from typing import Any, Callable, Dict, Iterable, List, Optional, Set, Tuple
from urllib.parse import urlsplit

import telemetry

SAME_ATTEMPT_GAP_S = 120.0     # OCR end → AI start within this, without run ids: shown as one attempt
CLEAR_OLDEST = 20              # "Delete the oldest 20"
HIDDEN_FILE_NAME = "report-hidden-ocr.json"


# ── The machine ─────────────────────────────────────────────────────────────────

def _cpu_name() -> str:
    """The processor's name as the system reports it (not guessed from the architecture)."""
    try:
        if sys.platform == "win32":
            import winreg
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as k:
                return str(winreg.QueryValueEx(k, "ProcessorNameString")[0]).strip()
        if sys.platform.startswith("linux"):
            with open("/proc/cpuinfo", encoding="utf-8", errors="ignore") as f:
                for line in f:
                    if line.lower().startswith("model name"):
                        return line.split(":", 1)[1].strip()
        if sys.platform == "darwin":
            import subprocess
            return subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True,
                                  text=True, timeout=3).stdout.strip()
    except Exception:
        pass
    return platform.processor() or ""


def _os_name() -> str:
    """"Windows Server 2022 Standard" (Windows' own product name), else system + release."""
    if sys.platform == "win32":
        try:
            import winreg
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"SOFTWARE\Microsoft\Windows NT\CurrentVersion") as k:
                return str(winreg.QueryValueEx(k, "ProductName")[0]).strip()
        except Exception:
            pass
    if sys.platform.startswith("linux"):
        try:
            with open("/etc/os-release", encoding="utf-8") as f:
                for line in f:
                    if line.startswith("PRETTY_NAME="):
                        return line.split("=", 1)[1].strip().strip('"')
        except Exception:
            pass
    return f"{platform.system()} {platform.release()}".strip()


@lru_cache(maxsize=1)
def _static_machine() -> Dict[str, Any]:
    out: Dict[str, Any] = {
        "hostname": platform.node() or socket.gethostname(),
        "os": _os_name(),
        "os_version": platform.version(),
        "architecture": platform.machine(),
        "cpu": _cpu_name(),
        "logical_cpus": os.cpu_count(),
        "physical_cores": None,
        "python": platform.python_version(),
    }
    try:
        import psutil
        out["physical_cores"] = psutil.cpu_count(logical=False)
    except Exception:
        pass
    return out


def machine() -> Dict[str, Any]:
    """This machine: name, OS, processor, cores, memory now, GPU (None when there is none) and
    the torch build and threads the evaluator computes with."""
    out = dict(_static_machine())
    try:
        import psutil
        vm = psutil.virtual_memory()
        out.update(ram_total_mb=round(vm.total / 2 ** 20, 1), ram_available_mb=round(vm.available / 2 ** 20, 1),
                   ram_used_percent=vm.percent)
    except Exception:
        pass
    out["gpu"] = None
    try:
        import torch
        out["torch"] = torch.__version__
        out["torch_threads"] = torch.get_num_threads()
        out["cuda_available"] = bool(torch.cuda.is_available())
        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            out["gpu"] = {"name": props.name, "memory_mb": round(props.total_memory / 2 ** 20, 1),
                          "count": torch.cuda.device_count()}
    except Exception:
        pass
    return out


@lru_cache(maxsize=1)
def _local_names() -> frozenset:
    names = {"localhost", "127.0.0.1", "::1", "0.0.0.0"}
    try:
        host = socket.gethostname()
        names.add(host.lower())
        names.update(info[4][0] for info in socket.getaddrinfo(host, None))
    except Exception:
        pass
    return frozenset(names)


def same_machine(url: str) -> Optional[bool]:
    """Whether a server URL points at this machine (its host is this machine's name or address)."""
    try:
        host = (urlsplit(url).hostname or "").lower()
    except Exception:
        return None
    return host in _local_names() if host else None


# ── Parts of a row ──────────────────────────────────────────────────────────────

def _union_seconds(spans: Iterable[Tuple[float, float]]) -> float:
    """Seconds covered by at least one span (overlapping model calls are not counted twice)."""
    total, end = 0.0, None
    start = None
    for s, e in sorted((a, b) for a, b in spans if b > a):
        if end is None or s > end:
            if end is not None:
                total += end - start
            start, end = s, e
        else:
            end = max(end, e)
    if end is not None:
        total += end - start
    return total


def _device_of_run(run: Dict[str, Any]) -> Tuple[Optional[str], str]:
    """The device a run used: as recorded with the run, else from its end-of-run memory snapshot
    (a run that used the GPU has its GPU memory in that snapshot; one without it ran on the CPU)."""
    meta = run.get("meta") or {}
    if meta.get("device"):
        return str(meta["device"]), "recorded"
    memory = run.get("memory") or {}
    if memory.get("gpu"):
        return "cuda", "snapshot"
    if memory.get("process") or "gpu" in memory:
        return "cpu", "snapshot"
    return None, ""


def _device_of_doc(doc: Dict[str, Any]) -> Tuple[Optional[str], str]:
    """The same for an OCR document: GPU memory in its end snapshot, or measured in a batch → GPU."""
    memory = doc.get("memory") or {}
    if any(k.startswith("vram_") or k.startswith("gpu_") for k in memory) or any(
            b.get("vram_peak_mb") is not None for b in doc.get("batches") or []):
        return "cuda", "snapshot"
    if memory.get("rss_mb") is not None:
        return "cpu", "snapshot"
    return None, ""


def ai_part(run: Dict[str, Any], now: float, trace_url: Callable[[str], str] = lambda _id: "") -> Dict[str, Any]:
    """An evaluation run (telemetry.run_to_dict) as the report shows it."""
    summary = run.get("summary") or {}
    t = summary.get("totals") or {}
    calls = run.get("calls") or []
    started = float(run.get("started_at") or 0)
    ended = run.get("ended_at")
    seconds = (ended or now) - started if started else None
    busy = _union_seconds(
        (c["started_at"] + (c.get("prep_s") or 0) + (c.get("wait_s") or 0),
         c["started_at"] + (c.get("prep_s") or 0) + (c.get("wait_s") or 0) + (c.get("gen_s") or 0))
        for c in calls if c.get("started_at"))
    agents: Dict[str, float] = {}
    for a in run.get("agents") or []:
        agents[a.get("name", "")] = agents.get(a.get("name", ""), 0.0) + float(a.get("seconds") or 0)
    meta = run.get("meta") or {}
    process = (run.get("memory") or {}).get("process") or {}
    purposes = []
    for key, g in (summary.get("by_purpose") or {}).items():
        purposes.append({"purpose": key, "label": telemetry.purpose_label(key), "calls": g.get("calls", 0),
                         "input_tokens": g.get("input_tokens", 0), "image_tokens": g.get("image_tokens", 0),
                         "output_tokens": g.get("output_tokens", 0), "gen_s": g.get("gen_s", 0.0),
                         "hit_limit": g.get("hit_limit", 0)})
    purposes.sort(key=lambda g: g["gen_s"], reverse=True)
    device, device_source = _device_of_run(run)
    return {
        "run_id": run.get("run_id"), "kind": run.get("kind"), "status": run.get("status"),
        "error": run.get("error") or "",
        "started_at": started, "ended_at": ended, "seconds": round(seconds, 2) if seconds is not None else None,
        "student_id": meta.get("student_id"), "exam_id": meta.get("exam_id"), "source": meta.get("source"),
        "pages": meta.get("pages"), "structured_paper": meta.get("structured_paper"),
        "backend_run_id": meta.get("backend_run_id"), "text_chars": meta.get("ocr_chars"),
        "device": device, "device_source": device_source, "dtype": meta.get("dtype"), "model": meta.get("model"),
        "result": run.get("result") or {},
        "calls": t.get("calls", 0), "failed_calls": t.get("failed", 0), "retries": t.get("retries", 0),
        "hit_limit": t.get("hit_limit", 0), "images": t.get("images", 0),
        "input_tokens": t.get("input_tokens", 0), "image_tokens": t.get("image_tokens", 0),
        "text_tokens": t.get("text_tokens", 0), "system_tokens": t.get("system_tokens", 0),
        "user_tokens": t.get("user_tokens", 0), "output_tokens": t.get("output_tokens", 0),
        "total_tokens": t.get("total_tokens", 0),
        "model_busy_s": round(busy, 2),
        "model_busy_pct": round(100.0 * busy / seconds, 1) if seconds else None,
        "prep_s": t.get("prep_s"), "ttft_avg_s": t.get("ttft_avg_s"), "ttft_p95_s": t.get("ttft_p95_s"),
        "prefill_tps": t.get("prefill_tps"), "decode_tps": t.get("decode_tps"),
        "largest_prompt": t.get("largest_prompt"), "largest_reply": t.get("largest_reply"),
        "max_new_tokens": t.get("max_new_tokens"), "context_window": summary.get("context_window"),
        "vram_peak_mb": t.get("vram_peak_mb"), "kv_cache_peak_mb": t.get("kv_cache_peak_mb"),
        "by_purpose": purposes,
        "agents": [{"name": k, "seconds": round(v, 2)} for k, v in agents.items()],
        "counters": run.get("counters") or {},
        "resources": run.get("resources") or {},
        "rss_end_mb": process.get("rss_mb"),
        "trace_url": trace_url(run.get("trace_id") or "") if run.get("trace_id") else "",
    }


def ocr_part(doc: Dict[str, Any], now: float) -> Dict[str, Any]:
    """An OCR server document (/telemetry/documents) as the report shows it."""
    s = doc.get("summary") or {}
    batches = doc.get("batches") or []
    started = float(doc.get("started_at") or 0)
    ended = doc.get("ended_at")
    running = doc.get("status") == "running"
    seconds = doc.get("seconds") if not running else (now - started if started else None)
    pages_read = sorted({p for b in batches for p in b.get("pages") or []})
    confidence = doc.get("page_confidence") or {}
    per_page = []
    for b in batches:
        pages = b.get("pages") or []
        for i, p in enumerate(pages):
            def at(name: str) -> Any:
                values = b.get(name) or []
                return values[i] if i < len(values) else None
            per_page.append({"page": p, "reason": b.get("reason"), "batch_pages": len(pages),
                             "batch_gen_s": b.get("gen_s"), "ttft_s": b.get("ttft_s"),
                             "input_tokens": at("input_tokens_per_page"), "image_tokens": at("image_tokens_per_page"),
                             "output_tokens": at("tokens_per_page"), "max_tokens": b.get("max_tokens"),
                             "tokens_per_s": b.get("tokens_per_s"),
                             "cut_off": p in (b.get("cut_off_pages") or []),
                             "confidence": confidence.get(str(p))})
    pages = doc.get("pages") or 0
    device, device_source = _device_of_doc(doc) if not running else (None, "")
    return {
        "doc_id": doc.get("id"), "device": device, "device_source": device_source, "filename": doc.get("filename"), "bytes": doc.get("bytes"),
        "status": doc.get("status"), "error": doc.get("error") or "",
        "thread_id": doc.get("thread_id"), "backend_run_id": doc.get("backend_run_id"),
        "started_at": started, "ended_at": ended, "seconds": round(seconds, 2) if seconds is not None else None,
        "pages": pages if not running else None, "pages_read": len(pages_read),
        "blank_pages": doc.get("blank_pages") or [], "retried_pages": doc.get("retried_pages") or [],
        "cut_off_pages": doc.get("cut_off_pages") or [],
        "characters": doc.get("characters") if not running else None,
        "average_confidence": doc.get("average_confidence"),
        "warnings": len(doc.get("warnings") or []),
        "input_tokens": s.get("input_tokens"), "image_tokens": s.get("image_tokens"),
        "instruction_tokens": s.get("instruction_tokens"), "template_tokens": s.get("template_tokens"),
        "output_tokens": s.get("output_tokens"), "total_tokens": s.get("total_tokens"),
        "model_s": s.get("gen_s"), "wait_s": s.get("wait_s"),
        "render_s": doc.get("render_s"), "condition_s": doc.get("condition_s"),
        "tokens_per_s": s.get("tokens_per_s"), "ttft_avg_s": s.get("ttft_avg_s"), "prefill_tps": s.get("prefill_tps"),
        "seconds_per_page": round(seconds / pages, 2) if (seconds and pages and not running) else None,
        "batches": s.get("batches"), "rereads": s.get("rereads"),
        "max_tokens_per_page": max((b.get("max_tokens") or 0 for b in batches), default=None) or None,
        "page_sizes": doc.get("page_sizes") or [],
        "vram_peak_mb": s.get("vram_peak_mb"),
        "rss_end_mb": (doc.get("memory") or {}).get("rss_mb"),
        "per_page": per_page,
        "trace_url": doc.get("trace_url") or "",
    }


def _sum(*values: Optional[float]) -> Optional[float]:
    """The sum, or None when any part was not recorded (a partial sum would be a wrong total)."""
    if any(v is None for v in values):
        return None
    return round(sum(values), 2)


def both_part(ocr: Optional[Dict[str, Any]], ai: Optional[Dict[str, Any]], basis: str, now: float) -> Dict[str, Any]:
    out: Dict[str, Any] = {"ocr_s": ocr["seconds"] if ocr else None, "ai_s": ai["seconds"] if ai else None}
    if ocr and ai:
        out["processing_s"] = _sum(ocr["seconds"], ai["seconds"])
        gap = ai["started_at"] - ocr["ended_at"] if ocr.get("ended_at") else None
        out["gap_s"] = round(gap, 2) if gap is not None and gap >= 0 else None
        one_attempt = basis == "run_id" or (basis == "latest" and gap is not None and 0 <= gap <= SAME_ATTEMPT_GAP_S)
        out["one_attempt"] = one_attempt
        out["elapsed_s"] = round((ai["ended_at"] or now) - ocr["started_at"], 2) if one_attempt else None
        out["input_tokens"] = _sum(ocr["input_tokens"], ai["input_tokens"])
        out["output_tokens"] = _sum(ocr["output_tokens"], ai["output_tokens"])
        out["total_tokens"] = _sum(ocr["total_tokens"], ai["total_tokens"])
        pages = ocr.get("pages") or ai.get("pages")
        out["pages"] = pages
        out["processing_s_per_page"] = round(out["processing_s"] / pages, 2) if out["processing_s"] and pages else None
    else:
        part = ocr or ai or {}
        out.update(processing_s=part.get("seconds"), gap_s=None, one_attempt=None, elapsed_s=None,
                   input_tokens=part.get("input_tokens"), output_tokens=part.get("output_tokens"),
                   total_tokens=part.get("total_tokens"), pages=part.get("pages"), processing_s_per_page=None)
    return out


# ── Rows ────────────────────────────────────────────────────────────────────────

_PAIRING_TEXT = {
    "run_id": "Same attempt: the backend sent this run id to the OCR server and to the evaluator.",
    "same_text": "This attempt did not run the OCR: an earlier OCR of this sheet produced exactly the text "
                 "the evaluator received ({chars} characters).",
    "latest": "The latest OCR of this sheet that finished before the evaluation started. {why}",
    "none": "No OCR record of this sheet before this evaluation (the text may have been typed, the OCR record "
            "deleted, or read before the OCR server kept records).",
}


def _sheet_of(thread_id: Optional[str]) -> Optional[str]:
    if not thread_id:
        return None
    for prefix in ("sheet-", "recheck-", "cross-"):
        if thread_id.startswith(prefix):
            return thread_id[len(prefix):]
    return None


def _find_ocr(run: Dict[str, Any], docs: List[Dict[str, Any]], by_run_id: Dict[str, Dict[str, Any]]):
    meta = run.get("meta") or {}
    rid = meta.get("backend_run_id")
    if rid and rid in by_run_id:
        return by_run_id[rid], "run_id", _PAIRING_TEXT["run_id"]
    thread = meta.get("thread_id")
    started = float(run.get("started_at") or 0)
    if not _sheet_of(thread):
        return None, "none", "No sheet id was sent with this evaluation, so its OCR cannot be found."
    earlier = [d for d in docs if d.get("thread_id") == thread and d.get("status") == "ok"
               and d.get("ended_at") and d["ended_at"] <= started + 1.0]
    if not earlier:
        return None, "none", _PAIRING_TEXT["none"]
    chars = meta.get("ocr_chars")
    if chars is not None:
        same = [d for d in earlier if d.get("characters") == chars]
        if same:
            doc = max(same, key=lambda d: d["ended_at"])
            if rid:   # this attempt had its own run id, and no OCR ran under it
                return doc, "same_text", _PAIRING_TEXT["same_text"].format(chars=chars)
            return doc, "latest", _PAIRING_TEXT["latest"].format(
                why=f"Its text has exactly the {chars} characters the evaluator received.")
        doc = max(earlier, key=lambda d: d["ended_at"])
        return doc, "latest", _PAIRING_TEXT["latest"].format(
            why=f"Its text has {doc.get('characters')} characters but the evaluator received {chars}: "
                "the backend changed the text, or another OCR's text was used.")
    doc = max(earlier, key=lambda d: d["ended_at"])
    return doc, "latest", _PAIRING_TEXT["latest"].format(
        why="This evaluation was recorded before the evaluator kept the run id and the text length, "
            "so which OCR text it used is not certain.")


def build_rows(runs: List[Dict[str, Any]], docs: List[Dict[str, Any]], now: Optional[float] = None,
               trace_url: Callable[[str], str] = lambda _id: "") -> List[Dict[str, Any]]:
    """Every evaluation run with its OCR, then every OCR record no evaluation used. Newest first."""
    now = now or time.time()
    by_run_id = {d["backend_run_id"]: d for d in docs if d.get("backend_run_id")}
    rows: List[Dict[str, Any]] = []
    used: Set[str] = set()
    for run in runs:
        meta = run.get("meta") or {}
        ai = ai_part(run, now, trace_url)
        doc, basis, text = (None, "none", "") if run.get("kind") != "evaluation" else _find_ocr(run, docs, by_run_id)
        ocr = ocr_part(doc, now) if doc else None
        if doc:
            used.add(doc["id"])
        statuses = [p["status"] for p in (ocr, ai) if p]
        rows.append({
            "key": f"ai:{run.get('run_id')}", "kind": run.get("kind"),
            "sheet": _sheet_of(meta.get("thread_id")), "thread_id": meta.get("thread_id"),
            "student_id": meta.get("student_id"), "exam_id": meta.get("exam_id"),
            "status": _overall(statuses), "sort_at": ai["started_at"],
            "pairing": {"basis": basis, "text": text},
            "ocr": ocr, "ai": ai, "both": both_part(ocr, ai, basis, now),
        })
    for doc in docs:
        if doc.get("id") in used:
            continue
        ocr = ocr_part(doc, now)
        rows.append({
            "key": f"ocr:{doc.get('id')}", "kind": "ocr_only",
            "sheet": _sheet_of(doc.get("thread_id")), "thread_id": doc.get("thread_id"),
            "student_id": None, "exam_id": None, "status": _overall([ocr["status"]]), "sort_at": ocr["started_at"],
            "pairing": {"basis": "none", "text": (
                "No AI evaluation has used this OCR yet." if doc.get("thread_id") else
                "No sheet id was sent with this OCR (an uploaded model answer, or a direct call).")},
            "ocr": ocr, "ai": None, "both": both_part(ocr, None, "none", now),
        })
    # Re-evaluations of one sheet may share an OCR: say so, so its time and tokens are not read twice.
    seen: Dict[str, str] = {}
    for row in sorted(rows, key=lambda r: r["sort_at"]):
        doc_id = (row["ocr"] or {}).get("doc_id")
        if doc_id:
            row["ocr_shared_with"] = seen.get(doc_id)
            seen.setdefault(doc_id, row["key"])
    rows.sort(key=lambda r: r["sort_at"], reverse=True)
    return rows


def _overall(statuses: List[str]) -> str:
    if "running" in statuses:
        return "running"
    for bad in ("failed", "interrupted", "canceled"):
        if bad in statuses:
            return bad
    return "ok" if statuses else "unknown"


def totals(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Totals of the finished rows shown. An OCR shared by several evaluations is counted once."""
    done = [r for r in rows if r["status"] == "ok"]
    docs: Dict[str, Dict[str, Any]] = {}
    for r in done:
        if r["ocr"] and r["ocr"]["doc_id"]:
            docs[r["ocr"]["doc_id"]] = r["ocr"]
    ais = [r["ai"] for r in done if r["ai"] and r["kind"] == "evaluation"]
    pairs = [r for r in done if r["ocr"] and r["ai"] and r["kind"] == "evaluation"]

    def total(items: Iterable[Dict[str, Any]], key: str) -> Tuple[Optional[float], int]:
        values = [i.get(key) for i in items]
        known = [v for v in values if v is not None]
        return (round(sum(known), 2) if known else None), len(values) - len(known)

    out: Dict[str, Any] = {"evaluations": len(ais), "ocr_documents": len(docs), "with_both": len(pairs)}
    for name, items in (("ocr", list(docs.values())), ("ai", ais)):
        for key in ("seconds", "input_tokens", "output_tokens", "total_tokens"):
            value, missing = total(items, key)
            out[f"{name}_{key}"] = value
            out[f"{name}_{key}_missing"] = missing
    out["ocr_pages"] = sum(d.get("pages") or 0 for d in docs.values())
    if pairs:
        proc = [r["both"]["processing_s"] for r in pairs if r["both"]["processing_s"] is not None]
        out["avg_processing_s"] = round(sum(proc) / len(proc), 1) if proc else None
        out["avg_ocr_s"] = round(sum(r["ocr"]["seconds"] for r in pairs) / len(pairs), 1)
        out["avg_ai_s"] = round(sum(r["ai"]["seconds"] for r in pairs) / len(pairs), 1)
        pages = sum((r["both"].get("pages") or 0) for r in pairs)
        out["avg_processing_s_per_page"] = round(sum(proc) / pages, 1) if proc and pages else None
    return out


# ── Deleting data ───────────────────────────────────────────────────────────────

def clear_plan(rows: List[Dict[str, Any]], scope: str) -> Tuple[List[str], List[str]]:
    """The evaluation runs and OCR records to delete for "oldest20" (the 20 oldest finished rows;
    an OCR still used by a row that stays is kept) or "all" (everything finished).
    Nothing running is ever in the plan."""
    finished = [r for r in rows if r["status"] != "running"]
    if scope == "all":
        chosen = finished
    elif scope == "oldest20":
        chosen = sorted(finished, key=lambda r: r["sort_at"])[:CLEAR_OLDEST]
    else:
        raise ValueError(f"unknown scope {scope!r}")
    chosen_keys = {r["key"] for r in chosen}
    kept_docs = {(r["ocr"] or {}).get("doc_id") for r in rows if r["key"] not in chosen_keys}
    run_ids = [r["ai"]["run_id"] for r in chosen if r["ai"]]
    doc_ids = sorted({r["ocr"]["doc_id"] for r in chosen if r["ocr"] and r["ocr"]["status"] != "running"
                      and r["ocr"]["doc_id"] not in kept_docs})
    return run_ids, doc_ids


def hidden_file() -> "os.PathLike[str]":
    return telemetry.DIR / HIDDEN_FILE_NAME


def hidden_ocr() -> Set[str]:
    """OCR records deleted here while the OCR server could not delete them itself (an older OCR
    server): they are left out of the report until the OCR server deletes them."""
    try:
        return set(json.loads(open(hidden_file(), encoding="utf-8").read()).get("ids") or [])
    except Exception:
        return set()


def save_hidden_ocr(ids: Set[str]) -> None:
    path = hidden_file()
    try:
        if not ids:
            if os.path.exists(path):
                os.remove(path)
            return
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump({"ids": sorted(ids), "note": "OCR records deleted from /report while the OCR server could "
                       "not delete them; they are hidden from the report."}, f)
    except Exception:
        pass
