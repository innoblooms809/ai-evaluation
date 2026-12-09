# -*- coding: utf-8 -*-
"""GET /report: one row per evaluation with its OCR, figures only as measured, deleting data.

Every run, document, sheet and number here is made up.

Run:  python -m pytest tests/test_report.py -q
"""

import json
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import report  # noqa: E402
import telemetry  # noqa: E402

T0 = 1_800_000_000.0


def ocr_doc(doc_id, sheet, start, seconds, chars=1000, run_id=None, status="ok", pages=4):
    batches = [{"reason": "read", "pages": [p], "tokens_per_page": [300], "output_tokens": 300, "max_tokens": 3072,
                "start_s": 1.0 + p, "wait_s": 0.0, "gen_s": seconds / pages, "tokens_per_s": 1.5, "cut_off_pages": [],
                "vram_peak_mb": None, "error": "", "input_tokens_per_page": [3500], "image_tokens_per_page": [2900],
                "instruction_tokens": 579, "input_tokens": 3500, "ttft_s": 50.0, "prep_s": 0.3}
               for p in range(1, pages + 1)]
    running = status == "running"
    return {"id": doc_id, "filename": "1.pdf", "bytes": 1000, "pdf": True, "thread_id": f"sheet-{sheet}" if sheet else None,
            "backend_run_id": run_id, "started_at": start, "ended_at": None if running else start + seconds,
            "seconds": None if running else seconds, "status": status, "error": "", "pages": 0 if running else pages,
            "blank_pages": [], "retried_pages": [], "cut_off_pages": [], "characters": 0 if running else chars,
            "average_confidence": 0.9, "warnings": [], "render_s": 2.0, "condition_s": 1.0, "batches": batches,
            "page_sizes": ["1448x2048"], "memory": {"rss_mb": 9000.0},
            "summary": {"input_tokens": 3500 * pages, "image_tokens": 2900 * pages, "instruction_tokens": 579 * pages,
                        "template_tokens": 21 * pages, "output_tokens": 300 * pages, "total_tokens": 3800 * pages,
                        "gen_s": seconds, "wait_s": 0.0, "tokens_per_s": 1.5, "ttft_avg_s": 50.0, "prefill_tps": 70.0,
                        "batches": pages, "rereads": 0, "vram_peak_mb": None}}


def ai_run(run_id, sheet, start, seconds, backend_run_id=None, chars=None, status="ok", kind="evaluation"):
    meta = {"student_id": "S1", "exam_id": "E1", "thread_id": f"sheet-{sheet}", "pages": 4}
    if backend_run_id:
        meta["backend_run_id"] = backend_run_id
    if chars is not None:
        meta["ocr_chars"] = chars
        meta["device"] = "cpu"
    calls = [{"started_at": start + 10 * i, "prep_s": 0.5, "wait_s": 1.0, "gen_s": 8.0} for i in range(3)]
    return {"run_id": run_id, "kind": kind, "status": status, "started_at": start,
            "ended_at": None if status == "running" else start + seconds, "meta": meta, "calls": calls,
            "agents": [{"name": "Parallel Evaluator", "seconds": 20.0}, {"name": "Response Builder", "seconds": 0.1}],
            "result": {"questions": 5, "score": 7.0, "max": 10.0}, "resources": {"cpu_s": 300.0, "cores_avg": 10.0},
            "summary": {"totals": {"calls": 3, "input_tokens": 3000, "image_tokens": 0, "text_tokens": 3000,
                                   "output_tokens": 600, "total_tokens": 3600, "gen_s": 24.0},
                        "by_purpose": {"text_eval": {"calls": 3, "input_tokens": 3000, "output_tokens": 600, "gen_s": 24.0}}}}


def rows_of(runs, docs, now=T0 + 10_000):
    return {r["key"]: r for r in report.build_rows(runs, docs, now)}


# ── Which OCR belongs to which evaluation ─────────────────────────────────────

def test_the_same_run_id_pairs_the_ocr_with_its_evaluation():
    docs = [ocr_doc("o1", "A", T0, 600, run_id="sheet-A-1"), ocr_doc("o0", "A", T0 - 5000, 500, run_id="sheet-A-0")]
    rows = rows_of([ai_run("r1", "A", T0 + 605, 900, backend_run_id="sheet-A-1", chars=1000)], docs)
    row = rows["ai:r1"]
    assert row["pairing"]["basis"] == "run_id" and row["ocr"]["doc_id"] == "o1"
    b = row["both"]
    assert b["processing_s"] == 1500 and b["gap_s"] == 5 and b["one_attempt"] and b["elapsed_s"] == 1505
    assert b["input_tokens"] == 3500 * 4 + 3000 and b["output_tokens"] == 300 * 4 + 600
    assert "ocr:o0" in rows and rows["ocr:o0"]["kind"] == "ocr_only"        # an OCR no evaluation used


def test_a_reused_ocr_is_found_by_its_text_and_not_shown_as_one_attempt():
    docs = [ocr_doc("o1", "A", T0, 600, chars=1234, run_id="sheet-A-1"),
            ocr_doc("o2", "A", T0 + 700, 600, chars=999, run_id="sheet-A-2")]
    # A later attempt (its own run id) that ran no OCR and received the first OCR's 1234 characters.
    row = rows_of([ai_run("r3", "A", T0 + 5000, 900, backend_run_id="sheet-A-3", chars=1234)], docs)["ai:r3"]
    assert row["pairing"]["basis"] == "same_text" and row["ocr"]["doc_id"] == "o1"
    assert not row["both"]["one_attempt"] and row["both"]["elapsed_s"] is None
    assert "1234 characters" in row["pairing"]["text"]


def test_old_runs_without_ids_say_their_ocr_is_not_certain():
    docs = [ocr_doc("o1", "A", T0, 600), ocr_doc("late", "A", T0 + 9000, 600)]
    row = rows_of([ai_run("r1", "A", T0 + 2000, 900)], docs)["ai:r1"]
    assert row["pairing"]["basis"] == "latest" and row["ocr"]["doc_id"] == "o1"       # never an OCR from after
    assert "not certain" in row["pairing"]["text"]
    assert not row["both"]["one_attempt"]                 # 1400 s between them: not shown as one attempt
    row = rows_of([ai_run("r1", "A", T0 + 603, 900)], docs)["ai:r1"]
    assert row["both"]["one_attempt"] and row["both"]["elapsed_s"] == 1503             # handed over at once


def test_a_text_length_that_differs_is_said():
    row = rows_of([ai_run("r1", "A", T0 + 700, 900, chars=777)], [ocr_doc("o1", "A", T0, 600, chars=1000)])["ai:r1"]
    assert row["pairing"]["basis"] == "latest" and "777" in row["pairing"]["text"] and "1000" in row["pairing"]["text"]


def test_no_ocr_record_is_said_and_nothing_is_made_up():
    row = rows_of([ai_run("r1", "B", T0, 900, chars=10)], [ocr_doc("o1", "A", T0 - 1000, 600)])["ai:r1"]
    assert row["ocr"] is None and row["pairing"]["basis"] == "none"
    assert row["both"]["processing_s"] == 900 and row["both"]["gap_s"] is None


# ── Only measured figures ─────────────────────────────────────────────────────

def test_ocr_tokens_not_measured_make_no_total():
    doc = ocr_doc("o1", "A", T0, 600, run_id="x")
    doc["summary"].update(input_tokens=None, total_tokens=None)
    row = rows_of([ai_run("r1", "A", T0 + 601, 900, backend_run_id="x")], [doc])["ai:r1"]
    assert row["both"]["input_tokens"] is None and row["both"]["total_tokens"] is None   # not a partial sum
    assert row["both"]["output_tokens"] == 1800
    t = report.totals([row])
    assert t["ocr_total_tokens"] is None and t["ocr_total_tokens_missing"] == 1


def test_model_busy_time_counts_overlapping_calls_once():
    assert report._union_seconds([(0, 10), (5, 12), (20, 25)]) == 17
    run = ai_run("r1", "A", T0, 100)
    part = report.ai_part(run, T0 + 100)
    assert part["model_busy_s"] == 24.0 and part["model_busy_pct"] == 24.0


def test_running_parts_count_up_to_now():
    docs = [ocr_doc("o1", "A", T0, 0, status="running")]
    row = rows_of([], docs, now=T0 + 120)["ocr:o1"]
    assert row["status"] == "running" and row["ocr"]["seconds"] == 120 and row["ocr"]["pages"] is None
    assert row["ocr"]["pages_read"] == 4


def test_totals_count_a_shared_ocr_once():
    docs = [ocr_doc("o1", "A", T0, 600, chars=1000, run_id="sheet-A-1")]
    runs = [ai_run("r1", "A", T0 + 601, 900, backend_run_id="sheet-A-1", chars=1000),
            ai_run("r2", "A", T0 + 3000, 800, backend_run_id="sheet-A-2", chars=1000)]
    rows = report.build_rows(runs, docs, T0 + 10_000)
    t = report.totals(rows)
    assert t["evaluations"] == 2 and t["ocr_documents"] == 1 and t["ocr_seconds"] == 600 and t["ai_seconds"] == 1700
    assert [r["ocr_shared_with"] for r in rows if r["key"] == "ai:r2"] == ["ai:r1"]


def test_the_machine_is_read_not_assumed():
    m = report.machine()
    assert m["logical_cpus"] == os.cpu_count() and m["hostname"]
    assert report.same_machine("http://localhost:8000/ocrOutput") is True
    assert report.same_machine("http://203.0.113.9:8000/ocrOutput") is False


# ── Deleting data ─────────────────────────────────────────────────────────────

def test_clear_plan_keeps_running_rows_and_an_ocr_still_in_use():
    docs = [ocr_doc(f"o{i}", f"S{i}", T0 + 1000 * i, 100, run_id=f"run{i}") for i in range(25)]
    runs = [ai_run(f"r{i}", f"S{i}", T0 + 1000 * i + 101, 200, backend_run_id=f"run{i}") for i in range(25)]
    runs.append(ai_run("live", "S99", T0 + 90_000, 0, status="running"))
    runs.append(ai_run("again", "S0", T0 + 95_000, 200, backend_run_id="run-again", chars=1000))   # reuses o0
    rows = report.build_rows(runs, docs, T0 + 100_000)
    run_ids, doc_ids = report.clear_plan(rows, "oldest20")
    assert run_ids == [f"r{i}" for i in range(20)]
    assert "o0" not in doc_ids and doc_ids == sorted(f"o{i}" for i in range(1, 20))   # o0 is still used by "again"
    run_ids, doc_ids = report.clear_plan(rows, "all")
    assert "live" not in run_ids and len(run_ids) == 26 and len(doc_ids) == 25
    with pytest.raises(ValueError):
        report.clear_plan(rows, "newest")


@pytest.fixture
def telemetry_store(tmp_path, monkeypatch):
    monkeypatch.setattr(telemetry, "DIR", tmp_path)
    monkeypatch.setattr(telemetry, "SAVE", True)
    monkeypatch.setattr(telemetry, "_history_loaded", True)
    saved = dict(telemetry._runs)
    telemetry._runs.clear()
    yield tmp_path
    telemetry._runs.clear()
    telemetry._runs.update(saved)


def test_deleting_runs_removes_them_from_memory_and_files(telemetry_store):
    for i in range(3):
        token = telemetry.start_run(f"run{i}", exam_id="E")
        telemetry.finish_run(f"run{i}", token)
    live = telemetry.start_run("live", exam_id="E")
    assert telemetry.delete_runs(["run1", "live"]) == 1                      # a running one is kept
    on_disk = [json.loads(l)["run_id"] for f in telemetry_store.glob("runs-*.jsonl") for l in f.read_text().splitlines()]
    assert sorted(on_disk) == ["run0", "run2"]
    assert [r.run_id for r in telemetry.all_runs()] == ["live", "run2", "run0"]
    assert telemetry.delete_runs(everything=True) == 2
    assert [r.run_id for r in telemetry.all_runs()] == ["live"] and not list(telemetry_store.glob("runs-*.jsonl"))
    telemetry.finish_run("live", live)


def test_a_finished_run_keeps_its_cpu_time(telemetry_store):
    token = telemetry.start_run("cpu-run", exam_id="E")
    sum(i * i for i in range(200_000))
    run = telemetry.finish_run("cpu-run", token)
    if telemetry.process_cpu_seconds() is None:
        pytest.skip("psutil is not installed")
    assert run.resources["cpu_s"] >= 0 and run.resources["cores_avg"] >= 0
    saved = json.loads(next(telemetry_store.glob("runs-*.jsonl")).read_text().splitlines()[-1])
    assert saved["resources"]["cpu_s"] == run.resources["cpu_s"]


# ── The routes ────────────────────────────────────────────────────────────────

class _FakeResponse:
    def __init__(self, status, body):
        self.status_code, self._body = status, body

    def json(self):
        return self._body

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}")


class _FakeOcrClient:
    def __init__(self, status):
        self.status, self.posts = status, []

    async def post(self, url, json=None, timeout=None, headers=None):
        self.posts.append((url, json))
        return _FakeResponse(self.status, {"deleted": len((json or {}).get("ids") or [])})


@pytest.fixture
def app_client(telemetry_store, monkeypatch):
    from fastapi.testclient import TestClient
    import pipeline6 as p
    docs = [ocr_doc("o1", "A", T0, 600, run_id="sheet-A-1"), ocr_doc("o2", "B", T0 + 50, 600, run_id="sheet-B-1")]

    async def fake_documents():
        return {"available": True, "url": "http://localhost:8000/telemetry/documents",
                "server": {"model": "OCR", "device": "cpu"}, "memory": {"rss_mb": 1.0}, "documents": docs}

    monkeypatch.setattr(p, "_ocr_documents", fake_documents)
    monkeypatch.setattr(p, "INTERNAL_API_TOKEN", "")
    return TestClient(p.app), p


def test_report_page_and_the_old_dashboard_address(app_client):
    client, _ = app_client
    page = client.get("/report")
    assert page.status_code == 200 and "/report/data" in page.text and "/report/clear" in page.text
    old = client.get("/dashboard", follow_redirects=False)
    assert old.status_code == 307 and old.headers["location"] == "/report"


def test_report_data_has_the_machine_both_servers_and_rows(app_client):
    client, _ = app_client
    token = telemetry.start_run("r1", exam_id="E", thread_id="sheet-A", backend_run_id="sheet-A-1", ocr_chars=1000)
    telemetry.finish_run("r1", token)
    data = client.get("/report/data").json()
    assert data["machine"]["logical_cpus"] == os.cpu_count()
    assert data["evaluator"]["device"] in ("cpu", "cuda") and data["ocr"]["same_machine"] is True
    keys = [r["key"] for r in data["rows"]]
    assert "ai:r1" in keys and "ocr:o2" in keys
    row = next(r for r in data["rows"] if r["key"] == "ai:r1")
    assert row["pairing"]["basis"] == "run_id" and row["ocr"]["doc_id"] == "o1"


def test_clearing_with_an_ocr_server_that_cannot_delete_hides_its_records(app_client, monkeypatch):
    client, p = app_client
    token = telemetry.start_run("r1", exam_id="E", thread_id="sheet-A", backend_run_id="sheet-A-1")
    telemetry.finish_run("r1", token)
    old_server = _FakeOcrClient(404)
    monkeypatch.setattr(p, "get_ocr_client", lambda: old_server)
    out = client.post("/report/clear", json={"scope": "all"}).json()
    assert out["ai_deleted"] == 1 and out["ocr_deleted"] == 0 and out["ocr_hidden"] == 2 and "hidden" in out["ocr_note"]
    assert old_server.posts[0][1] == {"all": True}
    assert report.hidden_ocr() == {"o1", "o2"}
    assert client.get("/report/data").json()["rows"] == []           # hidden, and said so in the answer
    # Once the OCR server can delete, the hidden ones are deleted there too and nothing stays hidden.
    new_server = _FakeOcrClient(200)
    monkeypatch.setattr(p, "get_ocr_client", lambda: new_server)
    out = client.post("/report/clear", json={"scope": "oldest20"}).json()
    assert sorted(new_server.posts[0][1]["ids"]) == ["o1", "o2"] and out["ocr_deleted"] == 2
    assert report.hidden_ocr() == set()
    assert client.post("/report/clear", json={"scope": "newest"}).status_code == 400


def test_the_device_of_older_records_comes_from_their_memory_snapshot():
    run = ai_run("r1", "A", T0, 100)
    run["memory"] = {"gpu": None, "process": {"rss_mb": 1.0}}
    assert report.ai_part(run, T0 + 100)["device"] == "cpu"
    run["memory"] = {"gpu": {"device": "GPU"}, "process": {"rss_mb": 1.0}}
    assert report.ai_part(run, T0 + 100)["device"] == "cuda"
    run["memory"] = {}
    assert report.ai_part(run, T0 + 100)["device"] is None            # nothing recorded: not guessed
    run["meta"]["device"] = "cpu"
    part = report.ai_part(run, T0 + 100)
    assert part["device"] == "cpu" and part["device_source"] == "recorded"
    doc = ocr_doc("o1", "A", T0, 60)
    assert report.ocr_part(doc, T0 + 60)["device"] == "cpu"           # memory without GPU figures
    doc["memory"]["vram_allocated_mb"] = 900.0
    assert report.ocr_part(doc, T0 + 60)["device"] == "cuda"
