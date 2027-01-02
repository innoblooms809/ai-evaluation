"""End-to-end tests of pipeline6 with a fake model (no GPU, no weights).

The fake model gives full marks when the student's answer shares enough words with the
model answer, and answers the mapper's / key-reader's JSON prompts sensibly. That is
enough to check what the pipeline itself decides: which answer goes to which part,
rule-marked objective questions, OR and "attempt any N", uploaded model answers, totals.

Run:  python -m pytest tests/test_pipeline_structured.py -q
"""

import copy
import json
import os
import re
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pipeline6 as p  # noqa: E402
from tests.test_paper_structure import KEY_SHEET, PAPER, STUDENT  # noqa: E402

CALLS = []


def _words(text):
    return {w for w in re.findall(r"[a-z]{4,}", (text or "").lower())}


def fake_generate(prompt, image_paths=None, max_new_tokens=1024):
    CALLS.append(prompt)
    if "MODEL ANSWER SHEET" in prompt:          # key reader: nothing it can add
        return json.dumps({"answers": []})
    if '"is_match"' in prompt:                   # Stage 2 adjudication
        return json.dumps({"is_match": True, "confidence": 0.9, "reasoning": "ok"})
    if '"found"' in prompt:                       # Stage 2b search
        return json.dumps({"found": False, "answer_text": "", "confidence": 0.0, "reasoning": "-"})
    if '"answers"' in prompt:                     # Stage 3 whole-sheet
        return json.dumps({"answers": []})
    if '"visual_score"' in prompt:
        return json.dumps({"visual_score": 0, "diagram_feedback": "", "labels_correct": [], "labels_missing": []})
    if '"text_marks"' in prompt:
        return json.dumps({"text_marks": 1, "visual_marks": 0, "has_diagram": False})
    marks = float(re.search(r"Text Marks: ([\d.]+)", prompt).group(1))
    student = re.search(r"<STUDENT_ANSWER>\n(.*)\n</STUDENT_ANSWER>", prompt, re.DOTALL).group(1)
    m = re.search(r"MODEL ANSWER:\n(.*?)\n\nRUBRIC:", prompt, re.DOTALL)
    model = m.group(1) if m else ""
    if not model:   # no key: the fake gives half marks to any answer
        score = marks / 2
    else:
        overlap = len(_words(student) & _words(model)) / max(len(_words(model)), 1)
        score = marks if overlap >= 0.3 else 0.0
    return json.dumps({"score": score, "reasoning": "fake", "feedback": "fake", "strengths": [], "missing_concepts": []})


@pytest.fixture(autouse=True)
def fake_model(monkeypatch):
    CALLS.clear()
    monkeypatch.setattr(p, "get_vl_model", lambda: (None, None))
    monkeypatch.setattr(p, "generate_with_vl", fake_generate)
    monkeypatch.setattr(p, "MARK_BY", "whole")      # this fake gives marks, not verdicts (test_marking_by_pieces.py)
    p._KEY_EXTRACTION_CACHE.clear()


def by_id(result):
    return {q.questionId: q for q in result.questions}


@pytest.mark.parametrize("show_text", [True, False])
def test_inspection_log_follows_the_nine_agents_and_the_actual_score(caplog, monkeypatch, show_text):
    monkeypatch.setattr(p.inspection, "SHOW_TEXT", show_text)
    caplog.set_level("INFO", logger="pipeline6")
    result = p.run_pipeline6("", "", STUDENT, student_id="case", exam_id="log", paper=copy.deepcopy(PAPER))
    text = caplog.text
    assert "Could not format" not in text and "Could not build evaluation report" not in text
    for n in range(1, 10):
        assert f"[Agent {n} |" in text
    assert "attempt any 2 of 3" in text
    assert "Q.5.b.i | COUNTED" in text and "Q.5.c | EXCLUDED" in text
    assert "Q.7 | EXCLUDED" in text and "Q.7.or | COUNTED" in text
    assert "whole sheet threshold 50%" in text
    summary = result.summary
    assert f"FINAL | {summary.obtainedMarks:g}/{summary.totalMarks:g}" in text
    assert f"score {summary.obtainedMarks:.1f}/{summary.totalMarks:.1f}" in text
    assert "Q.5.c: student answer NOT FOUND" not in text
    assert ("Model answer | Ribosome" in text) == show_text
    assert ("Student answer | Ribosome" in text) == show_text
    assert ("Define a cell" in text) == show_text
    if not show_text:
        assert "Ribosome" not in text and "chlorophyll" not in text


def test_log_formatter_cannot_break_evaluation(monkeypatch, caplog):
    def broken(*args):
        raise ValueError("broken log formatter")
    monkeypatch.setattr(p.inspection, "_lines", broken)
    caplog.set_level("INFO", logger="pipeline6")
    result = p.run_pipeline6("", "", STUDENT, student_id="case", exam_id="log", paper=copy.deepcopy(PAPER))
    assert result.status == "success"
    assert "Could not format exam_cache_loader log" in caplog.text


def test_structured_paper_typed_keys():
    r = p.run_pipeline6("", "", STUDENT, student_id="s1", exam_id="e1", paper=copy.deepcopy(PAPER))
    q = by_id(r)
    assert list(q) == ["Q.1", "Q.2", "Q.3", "Q.4", "Q.5.a", "Q.5.b.i", "Q.5.b.ii", "Q.5.c",
                       "Q.6.i", "Q.6.ii", "Q.7", "Q.7.or", "Q.8"]
    # Objective questions: marked by rule, no model call.
    assert q["Q.1"].method == "rule_mcq" and q["Q.1"].marks.obtained == 1
    assert q["Q.2"].method == "rule_true_false" and q["Q.2"].marks.obtained == 1
    assert q["Q.3"].method == "rule_blank" and q["Q.3"].marks.obtained == 1
    assert q["Q.4"].method == "rule_match" and q["Q.4"].marks.obtained == 3
    assert q["Q.6.i"].method == "rule_mcq" and q["Q.6.i"].marks.obtained == 1
    assert q["Q.8"].method == "rule_assertion_reason" and q["Q.8"].marks.obtained == 1
    # Sub-parts keep their own answers and marks.
    assert q["Q.5.b.i"].studentAnswer == "Ribosome" and q["Q.5.b.i"].marks.maximum == 1
    assert q["Q.5.b.ii"].label == "5 (b) (ii)" and q["Q.5.b.ii"].parentId == "Q.5.b" and q["Q.5.b.ii"].rootId == "Q.5"
    assert q["Q.5.b.ii"].path == ["Q.5", "Q.5.b", "Q.5.b.ii"]
    # Q5 is "attempt any 2": (c) was not answered and does not count.
    assert q["Q.5.c"].counted is False
    # Q7: the student wrote OR — the alternative counts, the main question does not.
    assert q["Q.7"].counted is False and q["Q.7"].status == "Not Attempted"
    assert q["Q.7.or"].counted is True and q["Q.7.or"].marks.obtained == 5
    assert r.orChoices["Q.7"] == "or"
    # Comprehension parts get the passage in their prompt.
    assert any("PASSAGE / CASE" in c and "Forests are home" in c for c in CALLS)
    assert r.summary.totalMarks == 19
    tree = {n["id"]: n for n in r.tree}
    assert tree["Q.5"]["marks"] == {"obtained": 4.0, "maximum": 4.0} and tree["Q.5"]["attemptAny"] == 2
    assert tree["Q.7"]["chosen"] == "or"
    assert r.summary.obtainedMarks == sum(n["marks"]["obtained"] for n in r.tree)


def test_structured_paper_uploaded_key():
    data = copy.deepcopy(PAPER)
    for q in data["questions"]:
        q.pop("answer", None)
        for part in q.get("parts", []):
            part.pop("answer", None)
            for sub in part.get("parts", []):
                sub.pop("answer", None)
        if "or" in q:
            q["or"].pop("answer", None)
    r = p.run_pipeline6("", KEY_SHEET, STUDENT, student_id="s1", exam_id="e1", paper=data)
    q = by_id(r)
    # The uploaded (OCR, markdown) key is read per part, so objective questions still mark by rule.
    assert q["Q.1"].method == "rule_mcq" and q["Q.1"].marks.obtained == 1
    assert q["Q.4"].method == "rule_match" and q["Q.4"].marks.obtained == 3
    assert q["Q.5.b.i"].expectedAnswer == "Ribosome"
    assert q["Q.7.or"].expectedAnswer.startswith("Carbon moves")
    assert not any(qq.needsReview and "No model answer" in " ".join(qq.reviewReasons) for qq in r.questions)


def test_part_without_any_key_is_marked_and_flagged():
    data = copy.deepcopy(PAPER)
    data["questions"][4]["parts"][0].pop("answer")   # Q.5 (a) has no model answer
    r = p.run_pipeline6("", "", STUDENT, paper=data)
    qa = by_id(r)["Q.5.a"]
    assert qa.marks.obtained == 1          # the fake model's "half marks" for an unkeyed part
    assert qa.needsReview and any("No model answer" in x for x in qa.reviewReasons)


def test_or_answered_without_writing_or():
    sheet = STUDENT.replace("7. OR\n", "7. ")
    r = p.run_pipeline6("", "", sheet, paper=copy.deepcopy(PAPER))
    assert r.orChoices["Q.7"] == "or"
    assert by_id(r)["Q.7.or"].marks.obtained == 5


def test_plain_text_paper_still_works():
    paper_text = "1. What is photosynthesis? [Marks: 2]\n2. Name the powerhouse of the cell. [Marks: 1]"
    key_text = "1. Expected Answer: Plants make food using sunlight water and carbon dioxide\n2. Expected Answer: Mitochondria"
    student = "1. Plants make their food using sunlight and water\n2. Mitochondria"
    r = p.run_pipeline6(paper_text, key_text, student)
    q = by_id(r)
    assert q["Q.1"].marks.obtained == 2
    assert q["Q.2"].marks.obtained == 1
    assert r.summary.totalMarks == 3 and r.tree == []


def test_markdown_key_in_plain_text_mode():
    paper_text = "1. What is photosynthesis? [Marks: 2]\n2. Name the powerhouse of the cell. [Marks: 1]"
    key_md = "## Answers\n**1.** Plants make food using sunlight water and carbon dioxide\n---\n**2.** Mitochondria"
    student = "1. Plants make their food using sunlight and water\n2. Mitochondria"
    r = p.run_pipeline6(paper_text, key_md, student)
    q = by_id(r)
    assert q["Q.1"].expectedAnswer.startswith("Plants make food")
    assert q["Q.2"].marks.obtained == 1


# ── Uploaded model answers the label reader can't place ──────────────────────

ONE_PART_PAPER = {
    "schema": "viaexam.paper/v1",
    "questions": [{"number": 1, "type": "long_answer", "text": "Explain photosynthesis.", "marks": 5}],
}
TWO_PART_PAPER = {
    "schema": "viaexam.paper/v1",
    "questions": [
        {"number": 1, "type": "short_answer", "text": "What is osmosis?", "marks": 2},
        {"number": 2, "type": "short_answer", "text": "What is diffusion?", "marks": 2},
    ],
}
# A model answer sheet without question numbers, as OCR reads it.
UNNUMBERED_KEY = (
    "--- Page 1 ---\n\nPhotosynthesis is the process by which green plants make their food "
    "from carbon dioxide and water using sunlight energy."
)


def test_one_part_paper_takes_the_whole_uploaded_key():
    student = "1. Photosynthesis: green plants make their food from carbon dioxide and water using sunlight energy."
    r = p.run_pipeline6("", UNNUMBERED_KEY, student, paper=copy.deepcopy(ONE_PART_PAPER))
    (q,) = r.questions
    assert q.expectedAnswer.startswith("Photosynthesis is the process")
    assert "Page" not in q.expectedAnswer
    assert not any("No model answer" in x for x in q.reviewReasons)
    assert q.marks.obtained == 5                    # matched against the key, not half marks for "no key"
    assert not any("MODEL ANSWER SHEET" in c for c in CALLS)   # no model call needed to place it


def test_a_failed_key_read_is_not_remembered(monkeypatch):
    def broken(prompt, image_paths=None, max_new_tokens=1024):
        if "MODEL ANSWER SHEET" in prompt:
            raise RuntimeError("model busy")
        return fake_generate(prompt, image_paths, max_new_tokens)

    monkeypatch.setattr(p, "generate_with_vl", broken)
    assert p.fill_missing_keys_with_model(p.ps.parse_paper(copy.deepcopy(TWO_PART_PAPER)), "Osmosis is water moving.") == 0
    assert not p._KEY_EXTRACTION_CACHE              # the next student asks again

    key = "Osmosis is the movement of water through a membrane.\nDiffusion is particles spreading out from a crowded place."

    def reader(prompt, image_paths=None, max_new_tokens=1024):
        if "MODEL ANSWER SHEET" in prompt:
            return json.dumps({"answers": _key_lines_for(prompt, key)})
        return fake_generate(prompt, image_paths, max_new_tokens)

    monkeypatch.setattr(p, "generate_with_vl", reader)
    roots = p.ps.parse_paper(copy.deepcopy(TWO_PART_PAPER))
    assert p.fill_missing_keys_with_model(roots, key) == 2
    assert all(leaf.answer.text and leaf.answer.source == "uploaded" for leaf in p.ps.leaves(roots))
    assert [leaf.answer.text.split()[0] for leaf in p.ps.leaves(roots)] == ["Osmosis", "Diffusion"]


def _key_lines_for(prompt, key):
    """A fake key reader: for each part asked, the key sheet's line about its topic."""
    out = []
    for qid, question in re.findall(r"^- (\S+) \([^)]*\): (.*)$", prompt, re.MULTILINE):
        topic = re.search(r"What is (\w+)", question).group(1).lower()
        line = next((ln for ln in key.split("\n") if ln.lower().startswith(topic)), "")
        if line:
            out.append({"question_id": qid, "answer_text": line})
    return out


def test_one_part_asked_and_one_answer_under_another_name(monkeypatch):
    key = "Osmosis is water moving across a membrane. Diffusion is particles spreading out evenly."

    def reader(prompt, image_paths=None, max_new_tokens=1024):
        if "MODEL ANSWER SHEET" in prompt:
            asked = re.search(r"^- \S+ \([^)]*\): (.*)$", prompt, re.MULTILINE).group(1)
            topic = "Osmosis" if "osmosis" in asked.lower() else "Diffusion"
            sentence = next(s for s in key.split(". ") if s.startswith(topic))
            return json.dumps({"answers": [{"question_id": "Q1", "answer_text": sentence}]})
        return fake_generate(prompt, image_paths, max_new_tokens)

    monkeypatch.setattr(p, "generate_with_vl", reader)
    roots = p.ps.parse_paper(copy.deepcopy(TWO_PART_PAPER))
    assert p.fill_missing_keys_with_model(roots, key) == 2
    texts = [leaf.answer.text for leaf in p.ps.leaves(roots)]
    assert "osmosis" in texts[0].lower() and "diffusion" in texts[1].lower()


def test_a_key_the_model_writes_itself_is_dropped(monkeypatch):
    # The key sheet says nothing about diffusion: an answer the model makes up is not the teacher's.
    key = "Osmosis is the movement of water through a semi-permeable membrane."

    def reader(prompt, image_paths=None, max_new_tokens=1024):
        if "MODEL ANSWER SHEET" in prompt:
            return json.dumps({"answers": [
                {"question_id": "Q.1", "answer_text": "Osmosis is the movement of water through a semi permeable membrane"},
                {"question_id": "Q.2", "answer_text": "Diffusion is the net movement of particles from high to low concentration."},
            ]})
        return fake_generate(prompt, image_paths, max_new_tokens)

    monkeypatch.setattr(p, "generate_with_vl", reader)
    roots = p.ps.parse_paper(copy.deepcopy(TWO_PART_PAPER))
    assert p.fill_missing_keys_with_model(roots, key) == 1
    q1, q2 = p.ps.leaves(roots)
    assert q1.answer.text == key                     # the teacher's own words from the sheet
    assert q2.answer.is_empty()


def test_placed_key_is_kept_on_disk_for_the_next_students(monkeypatch, tmp_path):
    monkeypatch.setattr(p, "KEY_MAP_CACHE_DIR", str(tmp_path))
    key = "Osmosis is the movement of water through a membrane.\nDiffusion is particles spreading out from a crowded place."
    asked = []

    def reader(prompt, image_paths=None, max_new_tokens=1024):
        if "MODEL ANSWER SHEET" in prompt:
            asked.append(prompt)
            return json.dumps({"answers": _key_lines_for(prompt, key)})
        return fake_generate(prompt, image_paths, max_new_tokens)

    monkeypatch.setattr(p, "generate_with_vl", reader)
    assert p.fill_missing_keys_with_model(p.ps.parse_paper(copy.deepcopy(TWO_PART_PAPER)), key) == 2
    calls = len(asked)
    p._KEY_EXTRACTION_CACHE.clear()                  # a restart: memory is gone, the file is not
    roots = p.ps.parse_paper(copy.deepcopy(TWO_PART_PAPER))
    assert p.fill_missing_keys_with_model(roots, key) == 2
    assert len(asked) == calls and list(tmp_path.glob("*.json"))   # not asked again
    assert p.ps.leaves(roots)[1].answer.text.startswith("Diffusion")
