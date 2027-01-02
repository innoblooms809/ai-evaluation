# -*- coding: utf-8 -*-
"""End-to-end: the teacher's marking scheme, notes, keywords and reference diagrams drive the marks.

A fake model (no GPU) gives every written criterion its full marks and every diagram criterion
half, and records the images each diagram call was given — enough to check what the pipeline
decides: the split, which criteria go to the model, which pages and reference it sees, what
the report says.

Run:  python -m pytest tests/test_marking_flow.py -q
"""

import base64
import copy
import io
import json
import os
import re
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pipeline6 as p  # noqa: E402

CALLS = []


def fake_generate(prompt, image_paths=None, max_new_tokens=1024):
    CALLS.append((prompt, list(image_paths or [])))
    if "Turn it into marking criteria" in prompt:            # reading a free-text scheme
        total = float(re.search(r"QUESTION \(([\d.]+) marks\)", prompt).group(1))
        return json.dumps({"criteria": [{"label": "Main idea", "kind": "point", "marks": total - 1},
                                        {"label": "Example", "kind": "point", "marks": 1}]})
    if "MODEL ANSWER SHEET" in prompt:
        return json.dumps({"answers": []})
    if '"is_match"' in prompt:
        return json.dumps({"is_match": True, "confidence": 0.9, "reasoning": "ok"})
    if '"found"' in prompt:
        return json.dumps({"found": False, "answer_text": "", "confidence": 0.0, "reasoning": "-"})
    if '"answers"' in prompt:
        return json.dumps({"answers": []})
    rubric = [(cid, float(m)) for cid, m in re.findall(r"^- (C\d+) \(max ([\d.]+)\)", prompt, re.MULTILINE)]
    if '"visual_score"' in prompt:
        awards = [{"id": cid, "awarded": m / 2, "reason": "half"} for cid, m in rubric]
        return json.dumps({"diagram_found": True, "criteria": awards, "visual_score": sum(a["awarded"] for a in awards),
                           "diagram_feedback": "Chloroplast labelled; stomata missing.",
                           "labels_correct": ["chloroplast"], "labels_missing": ["stomata"]})
    awards = [{"id": cid, "awarded": m, "reason": "fake"} for cid, m in rubric]
    return json.dumps({"criteria": awards, "score": sum(a["awarded"] for a in awards),
                       "reasoning": "fake", "feedback": "fake", "strengths": [], "missing_concepts": []})


@pytest.fixture(autouse=True)
def fake_model(monkeypatch):
    CALLS.clear()
    monkeypatch.setattr(p, "get_vl_model", lambda: (None, None))
    monkeypatch.setattr(p, "generate_with_vl", fake_generate)
    monkeypatch.setattr(p, "MARK_BY", "whole")      # this fake gives marks, not verdicts (test_marking_by_pieces.py)
    p._KEY_EXTRACTION_CACHE.clear()
    p._SCHEME_READ_CACHE.clear()


def _png(tmp_path, name, color=(255, 255, 255)):
    from PIL import Image
    path = tmp_path / f"{name}.png"
    Image.new("RGB", (40, 30), color).save(path)
    return str(path)


def _data_url():
    from PIL import Image
    buf = io.BytesIO()
    Image.new("RGB", (20, 20), (0, 128, 0)).save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def by_id(result):
    return {q.questionId: q for q in result.questions}


def diagram_calls():
    return [(prompt, images) for prompt, images in CALLS if '"visual_score"' in prompt]


PAPER = {
    "schema": "viaexam.paper/v1",
    "questions": [
        {"number": 1, "type": "long_answer", "marks": 5,
         "text": "Explain photosynthesis with the help of a labelled diagram.",
         "answer": {"text": "Green plants make food from carbon dioxide and water using sunlight in chloroplasts.",
                    "markingScheme": "Diagram 2 marks, explanation 3 marks",
                    "notes": "Accept 'food making' for photosynthesis."}},
        {"number": 2, "type": "short_answer", "marks": 2, "text": "What is osmosis?",
         "answer": {"text": "Movement of water across a semi-permeable membrane.",
                    "keywords": ["water", "membrane"], "markingScheme": "1 mark each keyword"}},
    ],
}

STUDENT = """--- Page 1 ---

1. Photosynthesis is the process by which green plants make their food using sunlight, water and carbon dioxide in the chloroplasts.

--- Page 2 ---

[labelled diagram of a leaf]

--- Page 3 ---

2. Osmosis is the movement of water through a semi permeable membrane.
"""


def test_teacher_scheme_splits_text_and_diagram(tmp_path):
    pages = [_png(tmp_path, f"page{i}") for i in (1, 2, 3)]
    paper = copy.deepcopy(PAPER)
    paper["questions"][0]["answer"]["diagrams"] = [_data_url()]
    r = p.run_pipeline6("", "", STUDENT, paper=paper, student_page_images=pages)
    q1 = by_id(r)["Q.1"]

    # "Diagram 2 marks, explanation 3 marks": 3 for the writing, 2 for the drawing.
    assert (q1.marks.text_maximum, q1.marks.visual_maximum) == (3.0, 2.0)
    assert q1.markingSource == "teacher" and q1.markingScheme.startswith("Diagram 2 marks")
    assert [(c.label, c.part, c.maxMarks, c.awarded) for c in q1.criteria] == [
        ("Explanation", "text", 3.0, 3.0), ("Diagram", "diagram", 2.0, 1.0)]
    assert q1.marks.obtained == 4.0

    # The written part's prompt carries the teacher's scheme and notes.
    text_prompt = next(pr for pr, _ in CALLS if "Text Marks: 3" in pr)
    assert "TEACHER'S MARKING SCHEME (this part): Diagram 2 marks" in text_prompt
    assert "EXAMINER'S NOTES (this part)" in text_prompt and "food making" in text_prompt

    # The diagram call sees the answer's page and the next one, then the teacher's reference.
    (prompt, images), = diagram_calls()
    assert images[:2] == [pages[0], pages[1]] and len(images) == 3
    assert "Image 3: the teacher's reference diagram" in prompt
    assert q1.diagram.studentPages == [1, 2] and "teacher" in q1.diagram.reference
    assert q1.diagram.labelsMissing == ["stomata"] and q1.diagram.evaluated
    assert q1.answerPages == [1, 2] and q1.keySource == "typed"     # the drawing on page 2 is part of the answer
    assert 0 < q1.gradingConfidence <= 1


def test_marks_per_keyword_need_no_model_call(tmp_path):
    r = p.run_pipeline6("", "", STUDENT, paper=copy.deepcopy(PAPER), student_page_images=[_png(tmp_path, "p1")])
    q2 = by_id(r)["Q.2"]
    assert q2.method == "keywords" and q2.marks.obtained == 2.0
    assert [(c.label, c.awarded) for c in q2.criteria] == [("Key term: water", 1.0), ("Key term: membrane", 1.0)]
    assert not any("What is osmosis" in pr for pr, _ in CALLS)      # marked in code, no model call
    assert q2.gradingConfidence == 0.95


def test_missing_key_term_is_left_to_the_model(tmp_path):
    sheet = STUDENT.replace("semi permeable membrane", "thin layer")
    r = p.run_pipeline6("", "", sheet, paper=copy.deepcopy(PAPER), student_page_images=[_png(tmp_path, "p1")])
    q2 = by_id(r)["Q.2"]
    prompt = next(pr for pr, _ in CALLS if "What is osmosis" in pr)
    assert "not written word for word: membrane" in prompt
    assert q2.method == "model"
    water = next(c for c in q2.criteria if c.label == "Key term: water")
    assert water.found == ["water"]


def test_default_split_when_no_scheme(tmp_path):
    paper = copy.deepcopy(PAPER)
    paper["questions"][0]["answer"].pop("markingScheme")
    r = p.run_pipeline6("", "", STUDENT, paper=paper, student_page_images=[_png(tmp_path, f"p{i}") for i in (1, 2, 3)])
    q1 = by_id(r)["Q.1"]
    # A written question that also asks for a diagram: diagram 30 % of 5 = 1.5.
    assert (q1.marks.text_maximum, q1.marks.visual_maximum) == (3.5, 1.5)
    assert q1.markingSource == "default"
    assert q1.diagram.reference == ""          # no reference given: judged from the text answer


def test_diagram_not_seen_is_flagged_not_guessed():
    r = p.run_pipeline6("", "", STUDENT, paper=copy.deepcopy(PAPER), student_page_images=[])
    q1 = by_id(r)["Q.1"]
    assert not diagram_calls()                                   # never "evaluated" without the page
    assert q1.diagram.evaluated is False and q1.marks.visual_obtained == 0
    assert "PDF" in q1.diagram.notEvaluatedReason
    assert q1.needsReview and any("Diagram not seen" in x for x in q1.reviewReasons)
    assert r.review.needsReview >= 1 and r.review.items[0].questionId == "Q.1"


def test_question_level_notes_reach_every_part(tmp_path):
    paper = {
        "schema": "viaexam.paper/v1",
        "questions": [{
            "number": 1, "type": "group", "text": "Answer the following.",
            "answer": {"notes": "Ignore spelling mistakes.", "markingScheme": "1 mark each part"},
            "parts": [{"type": "short_answer", "text": "Define evaporation.", "marks": 2,
                       "answer": {"text": "Change of a liquid into vapour below its boiling point."}},
                      {"type": "short_answer", "text": "Define condensation.", "marks": 2,
                       "answer": {"text": "Change of vapour into liquid on cooling."}}],
        }],
    }
    sheet = "1. (a) Liquid changes to vapour below boiling point\n(b) Vapour changes into liquid when cooled"
    p.run_pipeline6("", "", sheet, paper=paper)
    prompts = [pr for pr, _ in CALLS if "Text Marks:" in pr]
    assert len(prompts) == 2
    assert all("EXAMINER'S NOTES (for the whole question 1)" in pr and "Ignore spelling" in pr for pr in prompts)
    # A parent's scheme is an instruction for its parts, not a split of each part.
    assert all("TEACHER'S MARKING SCHEME (for the whole question 1): 1 mark each part" in pr for pr in prompts)


def test_part_uses_only_its_own_question_level_keywords():
    # The website keeps keywords per question; part (a)'s "1 mark each keyword" uses only the
    # question's keywords that its own model answer uses — never part (b)'s.
    paper = {
        "schema": "viaexam.paper/v1",
        "questions": [{
            "number": 1, "type": "group", "text": "Answer the following.",
            "answer": {"keywords": ["water", "membrane", "particles", "concentration"]},
            "parts": [{"type": "short_answer", "text": "What is osmosis?", "marks": 2,
                       "answer": {"text": "Movement of water across a membrane.", "markingScheme": "1 mark each keyword"}},
                      {"type": "short_answer", "text": "What is diffusion?", "marks": 2,
                       "answer": {"text": "Spreading of particles from high to low concentration."}}],
        }],
    }
    r = p.run_pipeline6("", "", "1. (a) Water moves through a membrane\n(b) Particles spread out", paper=paper)
    qa = by_id(r)["Q.1.a"]
    assert [c.label for c in qa.criteria] == ["Key term: water", "Key term: membrane"]
    assert qa.marks.obtained == 2.0 and qa.method == "keywords"


def test_uploaded_key_page_is_the_diagram_reference(tmp_path):
    paper = copy.deepcopy(PAPER)
    paper["questions"][0].pop("answer")
    key_text = ("--- Page 1 ---\n\nModel answers\n\n--- Page 2 ---\n\n1. Green plants make food from carbon "
                "dioxide and water using sunlight; see the labelled leaf diagram.\n\n--- Page 3 ---\n\n"
                "2. Movement of water across a semi-permeable membrane.")
    key_pages = [_png(tmp_path, f"key{i}", (200, 200, 255)) for i in (1, 2, 3)]
    r = p.run_pipeline6("", key_text, STUDENT, paper=paper, student_page_images=[_png(tmp_path, f"p{i}") for i in (1, 2, 3)],
                        answer_key_page_images=key_pages)
    q1 = by_id(r)["Q.1"]
    assert q1.keySource == "uploaded"
    (prompt, images), = diagram_calls()
    assert key_pages[1] in images and "the model answer sheet, page 2" in prompt
    assert q1.diagram.reference == "the model answer sheet, page 2"


def test_free_text_scheme_is_read_by_the_model_once():
    paper = copy.deepcopy(PAPER)
    paper["questions"][1]["answer"] = {"text": "Movement of water across a semi-permeable membrane.",
                                       "markingScheme": "full marks only if both ideas present else 1 for the main idea"}
    sheet = STUDENT.replace("semi permeable membrane", "thin layer")
    r = p.run_pipeline6("", "", sheet, paper=copy.deepcopy(paper))
    q2 = by_id(r)["Q.2"]
    assert q2.markingSource == "teacher_model_read"
    assert [c.label for c in q2.criteria] == ["Main idea", "Example"]
    reads = sum(1 for pr, _ in CALLS if "Turn it into marking criteria" in pr)
    p.run_pipeline6("", "", sheet, paper=copy.deepcopy(paper))      # the next student: read from the cache
    assert sum(1 for pr, _ in CALLS if "Turn it into marking criteria" in pr) == reads == 1


def test_unplaced_writing_is_reported():
    sheet = "These are my rough notes about plants and water that belong to no question.\n" + STUDENT
    r = p.run_pipeline6("", "", sheet, paper=copy.deepcopy(PAPER))
    assert any("rough notes" in u.text for u in r.unplacedText)


def test_page_helpers():
    text = "[[PAGE:1]]\n1. First answer starts here and goes on\n[[PAGE:2]]\nand ends on page two.\n[[PAGE:3]]\n"
    assert p.detect_page_span(text, "First answer starts here and goes on\nand ends on page two.") == (1, 2)
    assert p.detect_page_span(text, "not on the sheet at all") == (-1, -1)
    texts = p.page_texts(text)
    assert p.find_diagram_pages((1, 2), texts, 3) == [1, 2]       # the answer's own pages
    assert p.find_diagram_pages((1, 1), texts, 3) == [1, 2]       # one page: it and the next
    assert p.find_diagram_pages((3, 3), texts, 3) == [3]
    # A long answer over five pages: three pages, the one that is mostly a drawing kept.
    long_text = "".join(f"[[PAGE:{i}]]\n" + ("words " * 80 if i != 4 else "aorta") + "\n" for i in range(1, 6))
    assert 4 in p.find_diagram_pages((1, 5), p.page_texts(long_text), 5)
    assert p.find_diagram_pages((-1, -1), texts, 3, root_number=1) == [1, 2]
    assert p.find_diagram_pages((1, 1), texts, 0) == []
    assert p.materialize_image("https://example.com/x.png", "t", "x") is None      # never downloaded


def test_numerical_detection_ignores_hyphens():
    qt = p.detect_question_type
    assert qt("Explain the long-term effects of deforestation.", []) != p.QuestionType.NUMERICAL
    assert qt("Write a note in 30-50 words on pollution.", []) != p.QuestionType.NUMERICAL
    assert qt("Find v if u = 20 m/s and t = 5 s.", []) == p.QuestionType.NUMERICAL
    assert qt("Calculate the resistance.", []) == p.QuestionType.NUMERICAL
