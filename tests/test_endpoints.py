"""HTTP layer of pipeline6: auth, readiness, capabilities, /v1/evaluate, back-pressure.

Run:  python -m pytest tests/test_endpoints.py -q
"""

import copy
import os
import sys
import threading

import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pipeline6 as p  # noqa: E402
from tests.test_paper_structure import PAPER, STUDENT  # noqa: E402
from tests.test_pipeline_structured import fake_generate  # noqa: E402


@pytest.fixture(autouse=True)
def fake_model(monkeypatch):
    monkeypatch.setattr(p, "get_vl_model", lambda: (None, None))
    monkeypatch.setattr(p, "generate_with_vl", fake_generate)
    monkeypatch.setattr(p, "MARK_BY", "whole")      # this fake gives marks, not verdicts (test_marking_by_pieces.py)
    monkeypatch.setattr(p, "INTERNAL_API_TOKEN", "")


client = TestClient(p.app)   # no lifespan: the real model is never loaded


def test_health_and_ready():
    assert client.get("/health").status_code == 200
    r = client.get("/ready")
    assert r.status_code == 503 and r.json()["ready"] is False


def test_capabilities():
    body = client.get("/v1/capabilities").json()
    assert body["paper_schema"] == "viaexam.paper/v1"
    assert "comprehension" in body["question_types"] and body["structure"]["internal_choice_or"] is True


def test_v1_evaluate():
    r = client.post("/v1/evaluate", json={"paper": copy.deepcopy(PAPER), "studentAnswerText": STUDENT,
                                           "studentId": "s1", "examId": "e1"})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["summary"]["totalMarks"] == 19
    assert {n["id"] for n in body["tree"]} == {f"Q.{i}" for i in range(1, 9)}


def test_v1_evaluate_rejects_bad_input():
    assert client.post("/v1/evaluate", json={"paper": {"questions": []}, "studentAnswerText": "x"}).status_code == 422
    assert client.post("/v1/evaluate", json={"paper": copy.deepcopy(PAPER)}).status_code == 422


def test_evaluate_text_backward_compatible():
    r = client.post("/evaluate-text", json={
        "question_paper_text": "1. What is photosynthesis? [Marks: 2]",
        "answer_key_text": "1. Expected Answer: Plants make food using sunlight and water",
        "student_answer_text": "1. Plants make food using sunlight and water",
    })
    assert r.status_code == 200 and r.json()["summary"]["obtainedMarks"] == 2


def test_internal_token(monkeypatch):
    monkeypatch.setattr(p, "INTERNAL_API_TOKEN", "s3cret")
    assert client.get("/v1/capabilities").status_code == 401
    assert client.get("/v1/capabilities", headers={"X-Internal-Token": "wrong"}).status_code == 401
    assert client.get("/v1/capabilities", headers={"X-Internal-Token": "s3cret"}).status_code == 200
    assert client.get("/v1/capabilities", headers={"Authorization": "Bearer s3cret"}).status_code == 200
    assert client.get("/health").status_code == 200          # health stays open


def test_back_pressure(monkeypatch):
    monkeypatch.setattr(p, "MAX_CONCURRENT_EVALUATIONS", 1)
    monkeypatch.setattr(p, "MAX_WAITING_EVALUATIONS", 0)
    gate = threading.Event()
    started = threading.Event()
    real = p.run_pipeline6

    def slow(*args, **kwargs):
        started.set()
        gate.wait(10)
        return real(*args, **kwargs)

    monkeypatch.setattr(p, "run_pipeline6", slow)
    body = {"question_paper_text": "1. Q? [Marks: 1]", "answer_key_text": "1. Expected Answer: yes", "student_answer_text": "1. yes"}
    results = {}
    t = threading.Thread(target=lambda: results.setdefault("first", client.post("/evaluate-text", json=body)))
    t.start()
    assert started.wait(10)
    second = client.post("/evaluate-text", json=body)
    assert second.status_code == 503 and second.headers.get("retry-after") == "30"
    gate.set()
    t.join(20)
    assert results["first"].status_code == 200
