"""The token dashboard (telemetry.py, GET /dashboard, /telemetry/*) and LangSmith tracing
(langsmith_tracing.py), with a fake model behind the real generate_with_vl and a fake LangSmith
client: nothing leaves the machine.

Run:  python -m pytest tests/test_telemetry.py -q
"""
import os
import sys
import threading
import time
from types import SimpleNamespace

import pytest
import torch
from PIL import Image
from transformers import BatchFeature

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pipeline6 as p  # noqa: E402
import telemetry  # noqa: E402
import langsmith_tracing as lst  # noqa: E402
from tests.test_marking_flow import PAPER, STUDENT, fake_generate  # noqa: E402

IMAGE_TOKEN = 151655


class FakeProcessor:
    """Qwen-like processor: one token per prompt word, 64 image tokens per image (16×16 patches)."""

    image_processor = SimpleNamespace(patch_size=14, merge_size=2)

    def __init__(self, reply_fn):
        self.reply_fn = reply_fn
        self.local = threading.local()      # questions are marked in parallel threads

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True):
        self.local.prompt = [c["text"] for c in messages[0]["content"] if c.get("type") == "text"][-1]
        return self.local.prompt

    def tokenizer(self, text, add_special_tokens=False):
        return {"input_ids": [5] * len(text.split())}

    def __call__(self, text, images=None, padding=True, return_tensors="pt"):
        ids = [5] * (max(1, len(text[0].split())) + 3)    # + 3 chat-template tokens around the prompt
        data = {}
        if images:
            ids = [IMAGE_TOKEN] * (64 * len(images)) + ids
            data["image_grid_thw"] = torch.tensor([[1, 16, 16]] * len(images))
        data["input_ids"] = torch.tensor([ids])
        data["attention_mask"] = torch.ones_like(data["input_ids"])
        return BatchFeature(data=data)

    def reply(self):
        return self.reply_fn(self.local.prompt)

    def batch_decode(self, seqs, **_):
        return [self.reply()]


class FakeModel:
    """generate(): a short "prefill" pause, then one token per reply word, through the streamer."""

    device = torch.device("cpu")

    def __init__(self, processor, fail=False):
        self.processor = processor
        self.fail = fail

    def generate(self, input_ids, max_new_tokens, streamer=None, **_):
        if self.fail:
            raise ValueError("boom")
        if streamer is not None:
            streamer.put(input_ids)
        time.sleep(0.02)
        n = min(max(1, len(self.processor.reply().split())), max_new_tokens)
        for _ in range(n):
            if streamer is not None:
                streamer.put(torch.tensor([7]))
            time.sleep(0.001)
        return torch.cat([input_ids, torch.full((1, n), 7)], dim=1)


@pytest.fixture
def fake_vl(monkeypatch):
    processor = FakeProcessor(lambda prompt: "one two three four five six seven eight nine ten eleven twelve")
    model = FakeModel(processor)
    monkeypatch.setattr(p, "get_vl_model", lambda: (model, processor))
    monkeypatch.setattr(p, "INTERNAL_API_TOKEN", "")
    saved = dict(telemetry._profile)
    telemetry._profile.update(image_token_id=IMAGE_TOKEN, image_patch=14, image_merge=2,
                              kv_bytes_per_token=36864, context_window=128000)
    yield SimpleNamespace(model=model, processor=processor)
    telemetry._profile.clear()
    telemetry._profile.update(saved)


def page_image(tmp_path):
    path = tmp_path / "student_page_3.png"
    Image.new("RGB", (300, 400), "white").save(path)
    return str(path)


# ── Measuring a model call ──────────────────────────────────────────────────────

def test_a_model_call_is_measured(fake_vl, tmp_path):
    token = telemetry.start_run("t-measure", kind="evaluation", exam_id="E1")
    with telemetry.agent("parallel_evaluator"):
        p.ask_model("diagram_eval", "Mark this diagram please", question="Q.2",
                    image_paths=[page_image(tmp_path)], max_new_tokens=40)
        p.ask_model("text_eval", "Mark this answer", question="Q.1", max_new_tokens=5)
    telemetry.finish_run("t-measure", token)

    run = telemetry.get_run("t-measure")
    diagram, text = run.calls
    assert (diagram.purpose, diagram.question, diagram.agent) == ("diagram_eval", "Q.2", "parallel_evaluator")
    assert diagram.images == 1 and diagram.image_tokens == 64 and diagram.image_sizes == ["224x224"]
    assert diagram.text_tokens == diagram.input_tokens - 64 == 7
    assert (diagram.user_tokens, diagram.system_tokens) == (4, 3)      # our prompt / the chat template
    assert diagram.output_tokens == 12 and not diagram.hit_limit
    assert diagram.ttft_s >= 0.015 and diagram.decode_s > 0 and diagram.decode_tps > 0
    assert diagram.prefill_tps == pytest.approx(diagram.input_tokens / diagram.ttft_s, rel=0.05)  # ttft is rounded after
    assert diagram.kv_cache_mb == pytest.approx((71 + 12) * 36864 / 2 ** 20, abs=0.1)
    assert diagram.context_pct == pytest.approx(100 * 83 / 128000, abs=0.01)
    assert text.output_tokens == 5 and text.hit_limit            # the reply was cut at its limit

    s = telemetry.summarize(run)
    assert s["totals"]["calls"] == 2 and s["totals"]["hit_limit"] == 1
    assert s["by_purpose"]["text_eval"]["max_new_tokens"] == 5
    assert set(s["by_question"]) == {"Q.1", "Q.2"}
    assert run.agents and run.agents[0]["name"] == "parallel_evaluator"
    assert run.memory and "caches" in run.memory


def test_a_failed_call_is_recorded_and_still_raises(fake_vl):
    fake_vl.model.fail = True
    token = telemetry.start_run("t-fail")
    with pytest.raises(RuntimeError, match="boom"):
        p.ask_model("text_eval", "Mark this", question="Q.9", max_new_tokens=10)
    telemetry.finish_run("t-fail", token, status="failed", error="boom")
    call = telemetry.get_run("t-fail").calls[0]
    assert not call.ok and "boom" in call.error and call.question == "Q.9"


def test_calls_outside_a_run_are_kept_apart(fake_vl):
    before = telemetry.outside_calls()["summary"]["calls"]
    p.ask_model("self_test", "Reply OK", max_new_tokens=3)
    assert telemetry.outside_calls()["summary"]["calls"] == before + 1


def test_gpu_cost_follows_the_hourly_price(monkeypatch):
    monkeypatch.setattr(telemetry, "GPU_COST_PER_HOUR", 3.6)
    call = telemetry.CallRecord(gen_s=10.0)
    call.finish()
    assert call.cost == pytest.approx(0.01)
    assert telemetry.aggregate([call, call])["cost"] == pytest.approx(0.02)
    monkeypatch.setattr(telemetry, "GPU_COST_PER_HOUR", 0.0)
    assert telemetry.aggregate([call])["cost"] is None


def test_ocr_figures_unavailable_is_not_an_error(monkeypatch):
    from fastapi.testclient import TestClient
    monkeypatch.setattr(p, "get_vl_model", lambda: (None, None))
    monkeypatch.setattr(p, "INTERNAL_API_TOKEN", "")
    monkeypatch.setenv("OCR_TELEMETRY_URL", "http://127.0.0.1:9/telemetry/documents")
    with TestClient(p.app) as client:
        body = client.get("/telemetry/ocr").json()
    assert body["available"] is False and body["error"]


def test_token_clock_skips_the_prompt():
    clock = telemetry.TokenClock()
    clock.put("prompt ids")
    assert clock.first is None and clock.tokens == 0
    clock.put(1)
    clock.put(2)
    assert clock.tokens == 2 and clock.last >= clock.first


def test_retries_count_repeated_marking_of_one_part():
    calls = [telemetry.CallRecord(purpose="text_eval", question="Q.1"),
             telemetry.CallRecord(purpose="text_eval", question="Q.1"),
             telemetry.CallRecord(purpose="text_eval", question="Q.2")]
    assert telemetry.aggregate(calls)["retries"] == 1


def test_state_sizes_and_page_files(tmp_path):
    img = page_image(tmp_path)
    rows = {r["key"]: r for r in telemetry.describe_state(
        {"student_answer_text": "x" * 5000, "student_page_images": [img], "n": 3})}
    assert rows["student_answer_text"]["items"] == 5000 and rows["student_answer_text"]["bytes"] >= 5000
    assert rows["student_page_images"]["files"] == 1 and rows["student_page_images"]["disk_bytes"] > 0


# ── A whole evaluation, with the dashboard endpoints ────────────────────────────

@pytest.fixture
def evaluating_vl(monkeypatch):
    """The real generate_with_vl on a fake model whose replies come from test_marking_flow's fake."""
    processor = FakeProcessor(fake_generate)
    model = FakeModel(processor)
    monkeypatch.setattr(p, "get_vl_model", lambda: (model, processor))
    monkeypatch.setattr(p, "MARK_BY", "whole")      # that fake gives marks, not verdicts (test_marking_by_pieces.py)
    monkeypatch.setattr(p, "INTERNAL_API_TOKEN", "")
    p._KEY_EXTRACTION_CACHE.clear()
    p._SCHEME_READ_CACHE.clear()
    return model


def test_dashboard_shows_the_last_evaluation(evaluating_vl, monkeypatch):
    from fastapi.testclient import TestClient

    async def no_ocr_server():          # the report asks the OCR server for its records: none here
        return {"available": False, "url": "http://localhost:8000/telemetry/documents", "error": "test",
                "documents": []}

    monkeypatch.setattr(p, "_ocr_documents", no_ocr_server)
    with TestClient(p.app) as client:
        r = client.post("/evaluate-text", json={"student_id": "S7", "exam_id": "E7", "paper": PAPER,
                                                "student_answer_text": STUDENT},
                        headers={"X-Trace-Thread-Id": "sheet-123", "X-Trace-Run-Id": "sheet-123-run1"})
        assert r.status_code == 200, r.text
        page = client.get("/dashboard")          # the old address leads to the report
        assert page.status_code == 200 and "evaluation report" in page.text and "/report/data" in page.text
        report_rows = client.get("/report/data").json()["rows"]
        assert report_rows[0]["ai"]["backend_run_id"] == "sheet-123-run1" and report_rows[0]["sheet"] == "123"
        overview = client.get("/telemetry/overview").json()
        assert overview["runs"][0]["meta"]["exam_id"] == "E7"
        assert overview["langsmith"]["enabled"] is False
        run = client.get("/telemetry/runs/last").json()
        assert client.get("/telemetry/runs/nope").status_code == 404

    assert run["status"] == "ok" and run["meta"]["thread_id"] == "sheet-123"
    # Kept for the report: the backend's run id (also sent to the OCR server), the text's length,
    # the device, and the CPU time the run used.
    assert run["meta"]["backend_run_id"] == "sheet-123-run1" and run["meta"]["ocr_chars"] == len(STUDENT)
    assert run["meta"]["device"] in ("cpu", "cuda")
    assert telemetry.process_cpu_seconds() is None or run["resources"]["cpu_s"] >= 0
    assert [a["name"] for a in run["agents"]][:2] == ["exam_cache_loader", "student_ocr_normalizer"]
    assert len(run["agents"]) == 9
    assert run["calls"] and all(c["purpose"] != "model" for c in run["calls"])
    assert any(c["purpose"] == "text_eval" and c["question"] for c in run["calls"])
    assert run["summary"]["totals"]["input_tokens"] > 0
    keys = {row["key"] for row in run["state"]}
    assert {"evidence_packets", "aggregated_results", "student_answer_text"} <= keys


def test_dashboard_data_needs_the_token(monkeypatch):
    from fastapi.testclient import TestClient
    monkeypatch.setattr(p, "get_vl_model", lambda: (None, None))
    monkeypatch.setattr(p, "INTERNAL_API_TOKEN", "s3cret")
    with TestClient(p.app) as client:
        assert client.get("/dashboard").status_code == 200          # only the page, no data
        assert client.get("/telemetry/overview").status_code == 401
        ok = client.get("/telemetry/overview", headers={"X-Internal-Token": "s3cret"})
        assert ok.status_code == 200 and "runs" in ok.json()


# ── LangSmith: what is sent, and the shape of the trace ─────────────────────────

class FakeLangSmithClient:
    def __init__(self):
        self.created, self.updated = [], []
        self.lock = threading.Lock()

    def create_run(self, **kwargs):
        with self.lock:
            self.created.append(kwargs)

    def update_run(self, run_id=None, **kwargs):
        with self.lock:
            self.updated.append(dict(kwargs, id=run_id))


@pytest.fixture
def fake_langsmith(monkeypatch):
    # Nothing can leave: a fake client, a fake key and an endpoint nobody listens on.
    monkeypatch.setenv("LANGSMITH_TRACING", "true")
    monkeypatch.setenv("LANGSMITH_API_KEY", "lsv2_test_not_a_key")
    monkeypatch.setenv("LANGSMITH_ENDPOINT", "http://127.0.0.1:9")
    fake = FakeLangSmithClient()
    monkeypatch.setattr(lst, "_client_obj", fake)
    return fake


def test_clean_never_sends_images_or_long_text(monkeypatch):
    sent = lst._clean({"figure": "data:image/png;base64," + "A" * 5000, "blob": "QUJD" * 600,
                       "answer": "word " * 2000, "pages": list(range(100)), "n": 3})
    assert sent["figure"].startswith("<image data") and sent["blob"].startswith("<binary data")
    assert len(sent["answer"]) < 4100 and "characters not sent" in sent["answer"]
    assert len(sent["pages"]) == 41 and sent["n"] == 3
    prompt = lst._hide_inputs({"messages": [{"role": "user", "content": "w " * 6000}]})
    assert len(prompt["messages"][0]["content"]) == 12000          # prompts keep up to 20,000 characters
    monkeypatch.setenv("LANGSMITH_HIDE_INPUTS", "true")
    monkeypatch.setenv("LANGSMITH_HIDE_OUTPUTS", "true")
    assert lst._hide_inputs({"messages": []}) == {}
    usage = {"input_tokens": 1, "output_tokens": 2, "total_tokens": 3}
    assert lst._hide_outputs({"choices": [], "usage_metadata": usage}) == {"usage_metadata": usage}


def test_tracing_off_is_a_no_op():
    assert not lst.enabled()
    with lst.root("x") as root, lst.span("y") as span:
        assert not root and not span
    lst.log_llm("z", start=time.time(), end=time.time())
    assert lst.outbound_headers() == {}


def test_ocr_correlation_id_is_preserved_without_external_tracing():
    assert not lst.enabled()
    with lst.inbound({"X-Trace-Run-Id": "school-run-0001", "X-Internal-Token": "private"}):
        assert lst.outbound_headers() == {"X-Trace-Run-Id": "school-run-0001"}
    assert lst.outbound_headers() == {}


def test_trace_shape_of_an_evaluation(evaluating_vl, fake_langsmith):
    from fastapi.testclient import TestClient
    with TestClient(p.app) as client:
        r = client.post("/evaluate-text", json={"student_id": "S8", "exam_id": "E8", "paper": PAPER,
                                                "student_answer_text": STUDENT},
                        headers={"X-Trace-Thread-Id": "sheet-xyz", "X-Trace-Run-Id": "run-1"})
        assert r.status_code == 200, r.text

    runs = {str(c["id"]): c for c in fake_langsmith.created}
    by_name = {}
    for c in runs.values():
        by_name.setdefault(c["name"], []).append(c)
    root = by_name["evaluate · exam E8 · student S8"][0]
    assert root.get("parent_run_id") is None
    meta = root["extra"]["metadata"]
    assert meta["thread_id"] == "sheet-xyz" and meta["backend_run_id"] == "run-1" and meta["service"] == "ai-evaluator"

    agents = ["exam_cache_loader", "student_ocr_normalizer", "rubric_preprocessor", "hybrid_answer_mapper",
              "mapping_validator", "evidence_selector", "parallel_evaluator", "score_aggregator", "response_builder"]
    for name in agents:
        assert str(by_name[name][0]["parent_run_id"]) == str(root["id"]), name
    evaluator = by_name["parallel_evaluator"][0]
    questions = [c for n, cs in by_name.items() if n.startswith("question ") for c in cs]
    assert questions and all(str(q["parent_run_id"]) == str(evaluator["id"]) for q in questions)

    llm = [c for c in runs.values() if c["run_type"] == "llm"]
    assert llm, "every model call is an llm run"
    for c in llm:
        parent = runs[str(c["parent_run_id"])]
        assert parent["name"].startswith("question ") or parent["name"] in agents
        assert str(c["trace_id"]) == str(root["id"])
        meta = c["extra"]["metadata"]
        assert meta["thread_id"] == "sheet-xyz" and meta["usage_metadata"]["input_tokens"] > 0
        assert meta["ls_model_name"] == p.VL_MODEL_VERSION and "gpu_wait_s" in meta
        assert any(e["name"] == "new_token" for e in c.get("events") or [])
        assert c["outputs"]["choices"][0]["message"]["content"]
    # LangGraph's own tracer stayed off: no run named after the graph.
    assert "LangGraph" not in by_name


def test_inbound_trace_headers_continue_the_callers_trace(fake_langsmith):
    caller = lst._RunTree(name="backend sheet job", run_type="chain", client=fake_langsmith)
    headers = caller.to_headers()
    with lst.inbound(headers), lst.root("ocr · sheet.pdf") as run:
        assert run and lst.outbound_headers()["langsmith-trace"].startswith(caller.dotted_order)
    sent = [c for c in fake_langsmith.created if c["name"] == "ocr · sheet.pdf"][0]
    assert str(sent["parent_run_id"]) == str(caller.id) and str(sent["trace_id"]) == str(caller.trace_id)


def test_status_flags_project_next_to_agent(monkeypatch):
    monkeypatch.setenv("LANGSMITH_AGENT_ID", "via-exam")
    monkeypatch.setenv("LANGSMITH_AGENT_ENVIRONMENT", "local")
    monkeypatch.setenv("LANGSMITH_PROJECT", "something")
    status = lst.status()
    assert status["destination"] == "agent via-exam / local"
    assert any("LANGSMITH_PROJECT" in problem for problem in status["problems"])


# ── Live updates: pushed when a run starts or finishes, never polled ────────────

def test_stream_sends_one_event_until_something_changes(monkeypatch):
    import json
    from fastapi.testclient import TestClient
    monkeypatch.setattr(p, "get_vl_model", lambda: (None, None))
    monkeypatch.setattr(p, "INTERNAL_API_TOKEN", "")
    monkeypatch.setenv("OCR_TELEMETRY_URL", "http://127.0.0.1:9/telemetry/documents")   # no OCR server
    v0 = telemetry.version()
    token = telemetry.start_run("t-version")
    assert telemetry.version() == v0 + 1
    telemetry.finish_run("t-version", token)
    assert telemetry.version() == v0 + 2
    with TestClient(p.app) as client, client.stream("GET", "/telemetry/stream?max_seconds=1.5") as r:
        assert r.headers["content-type"].startswith("text/event-stream")
        events = [line for line in "".join(r.iter_text()).splitlines() if line.startswith("data:")]
    assert len(events) == 1                                  # nothing changed: nothing more was sent
    first = json.loads(events[0][5:])
    assert first["ai"] == telemetry.version() and first["ocr_live"] is False
