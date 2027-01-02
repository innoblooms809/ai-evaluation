# -*- coding: utf-8 -*-
"""A question answered as one piece of writing under its number, none of its parts labelled.

Physics Final (Dec 2026): Q25 (parts a, b) and Q26 (parts a, b) were each written as one answer under
"Q) 25.)" / "Q) 26.)". The parts then waited for the model's search to copy each one out of the block,
and it missed 26(b) although "c = 1/√(εμ)" was written. Now each written part is marked from the
whole answer, against its own model answer, as a teacher reads it: no search, the same result every
time. Choice parts never get a block (a letter is not read out of one), and a question with any part
labelled is left to its labels.

Every case is synthetic. Run:  python -m pytest tests/test_whole_answers.py -q
"""

import copy
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import paper_structure as ps  # noqa: E402
import pipeline6 as p  # noqa: E402
from tests import test_science_evaluation as sci  # noqa: E402

PAPER = {"schema": "viaexam.paper/v1", "questions": [
    {"number": 1, "type": "group", "marks": 3, "text": "A coil and a bulb are joined in series across an ac source.",
     "parts": [
         {"type": "short_answer", "marks": 1, "text": "Name the element that opposes a change of current.",
          "answer": {"text": "The coil (inductor)."}},
         {"type": "short_answer", "marks": 2, "text": "How does the glow change when an iron rod is put in the coil?",
          "answer": {"text": "Inductance and reactance rise, the current falls: the bulb glows dimmer."}},
     ]},
    {"number": 2, "type": "group", "marks": 2, "text": "About a cell.", "parts": [
        {"type": "mcq", "marks": 1, "text": "The SI unit of emf is", "options": ["volt", "ampere", "ohm", "watt"],
         "answer": {"correctOption": 0}},
        {"type": "short_answer", "marks": 1, "text": "Define the internal resistance of a cell.",
         "answer": {"text": "The resistance of the electrolyte and electrodes inside the cell."}},
    ]},
    {"number": 3, "type": "group", "marks": 2, "text": "Lenses.", "parts": [
        {"type": "short_answer", "marks": 1, "text": "Define focal length.",
         "answer": {"text": "The distance between the optical centre and the principal focus."}},
        {"type": "short_answer", "marks": 1, "text": "Define the power of a lens.",
         "answer": {"text": "The reciprocal of its focal length in metres; unit dioptre."}},
    ]},
]}
Q1 = ("The coil is the inductor, it opposes a change of current. With an iron rod inside, its inductance "
      "rises, so the current falls and the bulb glows dimmer.")
Q2 = "The internal resistance is the resistance of the electrolyte inside the cell. Its unit is the volt."
Q3A = "Focal length is the distance from the optical centre to the principal focus."
SHEET = f"Q1) {Q1}\n\nQ2) {Q2}\n\nQ3) a) {Q3A}\n"


def answers(sheet=SHEET, paper=PAPER):
    roots = ps.parse_paper(copy.deepcopy(paper))
    blocks, _, _, _, info = p.structured_answer_blocks(roots, sheet)
    return {b.detected_q_id: b.raw_text for b in blocks if b.detected_q_id}, info["placed"]


def test_each_written_part_is_marked_from_the_whole_answer():
    got, placed = answers()
    assert got["Q.1.a"] == Q1 and got["Q.1.b"] == Q1
    assert placed["Q.1.b"] == {"how": "whole", "moved_from": "Q.1"}
    assert "Q.1" not in got                                   # the question's own block became its parts'


def test_a_choice_part_never_gets_a_block():
    got, _ = answers()
    assert got["Q.2.b"] == Q2
    assert "Q.2.a" not in got        # "volt" is in the writing, but it is not the student's choice for (a)


def test_a_question_with_a_labelled_part_is_left_to_its_labels():
    got, _ = answers()
    assert got["Q.3.a"] == Q3A and "Q.3.b" not in got


def test_writing_moved_to_another_question_is_not_its_whole_answer():
    """31(i)(b)'s answer was labelled "ii)" (read first as 31(ii)): 31(ii)'s parts do not get it."""
    paper = {"schema": "viaexam.paper/v1", "questions": [
        {"number": 4, "type": "group", "marks": 5, "parts": [
            {"type": "group", "marks": 2, "text": "A bulb and a coil are in series across an ac source. How does the glow change when",
             "parts": [{"type": "short_answer", "marks": 1, "text": "an iron bar is put inside the coil"},
                       {"type": "short_answer", "marks": 1, "text": "the frequency of the source is decreased"}]},
            {"type": "group", "marks": 3, "text": "A series LCR circuit has R = 400 Ω. Calculate",
             "parts": [{"type": "numerical", "marks": 1, "text": "the impedance of the circuit"},
                       {"type": "numerical", "marks": 2, "text": "the rms current"}]},
        ]}]}
    sheet = ("Q4) a) i) Inserting an iron bar increases the inductance, so the current falls and the bulb glows dimmer.\n"
             "ii) Decreasing the frequency decreases the reactance, the current increases and the bulb glows brighter.\n")
    got, _ = answers(sheet, paper)
    assert not any(k.startswith("Q.4.ii") for k in got), got


@pytest.fixture
def fake_model(monkeypatch):
    sci.CALLS.clear()
    sci.TEXT_REPLIES.clear()
    monkeypatch.setattr(p, "get_vl_model", lambda: (None, None))
    monkeypatch.setattr(p, "generate_with_vl", sci.fake_generate)
    monkeypatch.setattr(p, "MARK_BY", "whole")      # this fake gives marks, not verdicts (test_marking_by_pieces.py)
    p._KEY_EXTRACTION_CACHE.clear()


def test_the_parts_are_marked_and_the_teacher_is_told_why(fake_model):
    r = p.run_pipeline6("", "", SHEET, student_id="s1", exam_id="e1", paper=copy.deepcopy(PAPER))
    q = {item.questionId: item for item in r.questions}
    for qid in ("Q.1.a", "Q.1.b"):
        assert q[qid].status != "Unanswered" and q[qid].studentAnswer == Q1, qid
        assert q[qid].answerSource == "content"
        assert any("Written under 1 as one answer, without part labels" in x for x in q[qid].reviewReasons)
    # Q2's only written part already had the block (placed by its content); the MCQ part is not given it.
    assert q["Q.2.b"].studentAnswer == Q2 and q["Q.2.a"].status == "Unanswered"
    assert q["Q.3.b"].status == "Unanswered"
    searched = [c for c in sci.CALLS if "copy ONLY the text" in c]
    assert not any("Question (Q.1." in c for c in searched)          # no model search for Q1's parts
    assert any("Question (Q.3.b)" in c for c in searched)             # 3(b) is still looked for
