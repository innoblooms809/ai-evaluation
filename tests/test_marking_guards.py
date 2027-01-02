# -*- coding: utf-8 -*-
"""Checks in code around the model's marks, for any paper:

  - an answer that is only a question label ("(b)", "ii)") has nothing to mark: Unanswered;
  - writing that has nothing to do with its question (the answer of another question placed
    under it) gets no marks, and the teacher is asked to check;
  - (almost) full marks for a final value that is not the model answer's lose the final-answer mark;
  - the feedback check does not mistake "write the correct sequence" for praise;
  - diagram marks given from whole pages (no OCR layout) go to the teacher.

Every question, answer and model reply here is made up; no student's writing is in this file.

Run:  python -m pytest tests/test_marking_guards.py -q
"""

import json
import os
import re
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import marking_plan as mp  # noqa: E402
import pipeline6 as p  # noqa: E402

QT = p.QuestionType

IONS_Q = "Explain why ionic compounds conduct electricity when molten but not when solid."
IONS_KEY = ("In the solid the ions are held in fixed positions in the lattice and cannot move. When molten "
            "the ions are free to move, so they carry charge through the liquid and it conducts electricity.")
RATE_ANSWER = ("The rate of reaction increases with temperature because more particles have energy above the "
               "activation energy, so collisions are more successful and frequent.")
CURRENT_Q = "Calculate the current through a 6 Ω resistor connected across a 12 V battery."
CURRENT_KEY = "I = V/R = 12/6 = 2 A"

CALLS = []
REPLIES = []


def fake_generate(prompt, image_paths=None, max_new_tokens=1024):
    CALLS.append(prompt)
    if REPLIES:
        return REPLIES.pop(0)
    marks = float(re.search(r"Text Marks: ([\d.]+)", prompt).group(1))
    return json.dumps({"score": marks, "reasoning": "fake", "feedback": "Correct.", "strengths": [], "missing_concepts": []})


@pytest.fixture(autouse=True)
def fake_model(monkeypatch):
    CALLS.clear()
    REPLIES.clear()
    monkeypatch.setattr(p, "get_vl_model", lambda: (None, None))
    monkeypatch.setattr(p, "generate_with_vl", fake_generate)
    monkeypatch.setattr(p, "MARK_BY", "whole")      # this fake gives marks, not verdicts (test_marking_by_pieces.py)


def evidence(question, key, answer, marks=2.0, qtype=QT.SHORT_ANSWER, scheme="", visual=0.0, **kw):
    plan = mp.build_plan(marks, qtype.value, question, scheme=scheme)
    rubric = p.RubricAllocation(question_id="Q.1", total_marks=marks, text_marks=marks - visual, visual_marks=visual,
                                has_diagram=visual > 0, plan=plan)
    return p.EvidencePacket(question_id="Q.1", question_text=question, question_type=qtype, expected_answer=key,
                            student_answer=answer, rubric=rubric, answer_source=kw.pop("answer_source", "label"), **kw)


def mark(ev, visual=None):
    text = p.evaluate_text_answer(ev)
    return text, p.aggregate_marks(ev, text, visual or p.VisualEvalResult(skipped=True))


# ── An answer that is only a label ────────────────────────────────────────────

@pytest.mark.parametrize("answer", ["(b)", "ii)", "Ans.", "(c) .", "Q.5 (a)"])
def test_a_label_alone_is_no_answer(answer):
    text, agg = mark(evidence(IONS_Q, IONS_KEY, answer))
    assert text.method == "rule_no_answer" and text.score == 0 and not CALLS
    assert agg.status == "Unanswered" and agg.final_score == 0


def test_a_drawing_is_an_answer_too():
    # With the OCR layout a drawing is "[drawing on page N, …]" in the answer: not a label alone,
    # not unrelated writing.
    for answer in ("(b) [drawing on page 3, not read as text]",
                   "[drawing on page 3, marked from the image] arrows point the other way for the reverse flow"):
        CALLS.clear()
        text, _ = mark(evidence(IONS_Q, IONS_KEY, answer))
        assert text.method == "model" and CALLS, answer


def test_a_label_the_question_offers_is_an_answer():
    question = "Which of these is a noble gas, (a) oxygen (b) neon (c) nitrogen? Give a reason for your choice."
    text, _ = mark(evidence(question, "(b) neon, because its outer shell is full of electrons and stable", "(b)"))
    assert text.method == "model" and CALLS
    # A short model answer ("12 electrons"): a lone "12." is the student's value, not a label.
    text, _ = mark(evidence("How many electrons are in a magnesium ion?", "10 electrons", "10."))
    assert text.method != "rule_no_answer"


# ── Writing that does not answer the question ─────────────────────────────────

def test_writing_about_another_question_gets_no_marks_and_a_review():
    text, agg = mark(evidence(IONS_Q, IONS_KEY, RATE_ANSWER))
    assert text.method == "rule_unrelated" and text.score == 0 and 0 <= text.relevance < p.UNRELATED_MAX
    assert not CALLS                                     # no model call to give it marks
    assert agg.final_score == 0 and agg.status == "Incorrect"
    assert any("does not seem to answer it" in r for r in agg.review_reasons)


def test_a_genuine_answer_in_other_words_is_marked_by_the_model():
    answer = "Solid: ions locked in the lattice, can't move. Molten: ions move freely and carry the charge, so it conducts."
    text, agg = mark(evidence(IONS_Q, IONS_KEY, answer))
    assert text.method == "model" and text.relevance >= 0.29 and text.score == 2
    assert not any("answer this question" in r or "answer it" in r for r in agg.review_reasons)


def test_short_answers_and_other_scripts_are_not_judged_by_their_words():
    assert p._answer_relevance(IONS_Q, IONS_KEY, "ions move") == -1.0                      # too short to tell
    hindi = "ठोस अवस्था में आयन जालक में स्थिर रहते हैं, पिघली अवस्था में आयन गति करते हैं इसलिए विद्युत चालन होता है।"
    assert p._answer_relevance(IONS_Q, IONS_KEY, hindi) == -1.0                            # Hindi answer, English key
    # An answer read from the page image is left to the model.
    text, _ = mark(evidence(IONS_Q, IONS_KEY, RATE_ANSWER, answer_source="image"))
    assert text.method == "model"


def test_few_shared_words_with_marks_go_to_review():
    ev = evidence(IONS_Q, IONS_KEY, RATE_ANSWER)
    text = p.TextEvalResult(score=1.0, max_marks=2.0, method="model", relevance=0.08, feedback="Partly right.")
    agg = p.aggregate_marks(ev, text, p.VisualEvalResult(skipped=True))
    assert agg.final_score == 1 and any("very few of the words" in r for r in agg.review_reasons)


# ── A final value that is not the model answer's ──────────────────────────────

def test_full_marks_with_a_wrong_final_value_lose_the_answer_mark():
    ev = evidence(CURRENT_Q, CURRENT_KEY, "I = V/R = 12/6 = 3 A", qtype=QT.NUMERICAL, scheme="formula 1, answer 1")
    text, agg = mark(ev)
    assert text.final_check == "differ" and text.final_deducted == 1 and text.score == 1
    rows = {r["label"]: r["awarded"] for r in text.criteria}
    assert rows == {"Formula": 1.0, "Answer": 0.0}                     # the answer's criterion, not the formula's
    assert "final-answer mark was not given" in text.feedback
    assert any("taken off" in r and "OCR may have misread" in r for r in agg.review_reasons)


def test_the_right_final_value_keeps_its_marks():
    text, agg = mark(evidence(CURRENT_Q, CURRENT_KEY, "By Ohm's law the current is 12 divided by 6, so I = 2 A",
                              qtype=QT.NUMERICAL))
    assert text.method == "model" and text.final_check == "match"
    assert text.final_deducted == 0 and text.score == 2


def test_the_final_value_check_reads_the_key_s_last_value():
    import science_text as st
    # "≈ 5.8 ppm" is the key's final value, not the "1000 g" given before it.
    key = "ppm = (mass of solute / mass of solution) × 10^6 = (5 × 10^-3 g / 1000 g) × 10^6 ≈ 5 ppm"
    assert st.compare_final("(5 × 10⁻³ / 1000) × 10⁶ = 5", key).verdict == "match"
    assert st.compare_final("= 50 ppm", key).verdict == "differ"
    # A value written after the key's result (a given value): never "differ" from it, still "match".
    assert st.compare_final("v = 25 m/s", "v = 20 m/s, taking g = 10").verdict == ""
    assert st.compare_final("v = 20 m/s", "v = 20 m/s, taking g = 10").verdict == "match"


def test_the_final_mark_without_an_answer_criterion():
    rows = [{"label": "Overall answer", "awarded": 2.0}]
    assert p._take_final_mark(rows, 2.0, 2.0, 0.5) == (1.0, 1.0) and rows[0]["awarded"] == 1.0
    rows = [{"label": "Overall answer", "awarded": 1.0}]
    assert p._take_final_mark(rows, 1.0, 1.0, 0.5) == (0.5, 0.5)       # ½ on a 1-mark part
    rows = [{"label": "Method", "awarded": 2.0}, {"label": "Value of slope", "awarded": 1.0}, {"label": "Ea with unit", "awarded": 1.0}]
    assert p._take_final_mark(rows, 4.0, 4.0, 0.5) == (3.0, 1.0) and rows[2]["awarded"] == 0.0
    # The value's own criterion, not the one for the unit alone.
    rows = [{"label": "Formula", "awarded": 1.0}, {"label": "Correct answer", "awarded": 1.0}, {"label": "Unit", "awarded": 0.5}]
    assert p._take_final_mark(rows, 2.5, 2.5, 0.5) == (1.5, 1.0) and rows[1]["awarded"] == 0.0 and rows[2]["awarded"] == 0.5


# ── Feedback that disagrees with the marks ────────────────────────────────────

@pytest.mark.parametrize("score, feedback, flagged", [
    (0.0, "Write the correct sequence of the bases.", False),        # advice, not praise
    (0.0, "The correct answer is neon.", False),
    (0.0, "Well done, the answer is correct.", True),
    (0.0, "You correctly identified the gas.", True),
    (0.0, "You did not correctly identify the gas.", False),
    (2.0, "The answer is incorrect.", True),
    (2.0, "The formula is correct but the unit is missing.", False),  # mixed: no flag either way
    (2.0, "Good answer.", False),
])
def test_feedback_that_disagrees_with_the_marks(score, feedback, flagged):
    text = p.TextEvalResult(score=score, max_marks=2.0, method="model", feedback=feedback)
    assert bool(p._feedback_disagrees(text, 2.0)) is flagged


# ── Diagram marks from whole pages ────────────────────────────────────────────

def test_diagram_marks_from_whole_pages_go_to_review():
    ev = evidence("Draw a labelled diagram of a dry cell and explain how it works.", IONS_KEY,
                  "A dry cell has a zinc case and a carbon rod in the middle with a paste around it.",
                  marks=3.0, visual=1.0, student_page_images=["page2.png"], student_pages=[2])
    visual = p.VisualEvalResult(score=1.0, max_marks=1.0, student_pages=[2])
    _, agg = mark(ev, visual)
    assert any("whole page 2" in r for r in agg.review_reasons)
    # With the drawing cut from the page by the OCR layout, no such doubt.
    ev.drawing_crops = True
    CALLS.clear()
    _, agg = mark(ev, visual)
    assert not any("whole page" in r for r in agg.review_reasons)
