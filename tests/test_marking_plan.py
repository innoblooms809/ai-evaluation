# -*- coding: utf-8 -*-
"""Marking plans: the teacher's marking scheme → criteria, and the defaults by question type.

Run:  python -m pytest tests/test_marking_plan.py -q
"""

import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import marking_plan as mp  # noqa: E402


def crit(scheme, total, keywords=()):
    criteria, warnings, unread = mp.read_scheme(scheme, total, keywords)
    return ([(c.kind, c.label, c.marks) for c in criteria] if criteria else None), warnings, unread


# ── The teacher's scheme ─────────────────────────────────────────────────────

def test_diagram_and_explanation_marks():
    assert crit("Diagram 2 marks, explanation 3 marks", 5)[0] == [("diagram", "Diagram", 2.0), ("point", "Explanation", 3.0)]
    assert crit("diagram 2 marks and explanation 3 marks", 5)[0] == [("diagram", "Diagram", 2.0), ("point", "Explanation", 3.0)]
    assert crit("5 marks: 1 for definition, 2 for diagram and 2 for explanation", 5)[0] == [
        ("point", "Definition", 1.0), ("diagram", "Diagram", 2.0), ("point", "Explanation", 2.0)]


def test_diagram_share_as_a_percentage():
    # "diagram 30%" on a 10-mark part: 3 marks for the diagram, the rest for the writing.
    assert crit("diagram 30%", 10)[0] == [("diagram", "Diagram", 3.0), ("overall", "Written answer", 7.0)]
    assert crit("2 marks for labelled diagram", 5)[0] == [("diagram", "Labelled diagram", 2.0), ("overall", "Written answer", 3.0)]


def test_marks_per_point():
    (c,), _, _ = mp.read_scheme("1 mark each point", 3)
    assert (c.kind, c.marks, c.pick, c.per) == ("point", 3, 3, 1.0)
    (c,), _, _ = mp.read_scheme("½ mark each for any four points", 2)
    assert (c.marks, c.pick, c.per) == (2.0, 4, 0.5)
    (c,), _, _ = mp.read_scheme("2 marks each for any two differences", 4)
    assert (c.label, c.marks, c.pick, c.per) == ("Differences", 4.0, 2, 2.0)


def test_marks_per_keyword():
    kws = ["chlorophyll", "sunlight", "carbon dioxide"]
    assert crit("1 mark each keyword", 3, kws)[0] == [("keyword", f"Key term: {k}", 1.0) for k in kws]
    assert crit("1/2 mark per keyword", 2, ["a", "b", "c", "d"])[0] == [("keyword", f"Key term: {k}", 0.5) for k in "abcd"]
    # "Keywords 2 marks" shares the 2 marks among the listed terms.
    got = crit("keywords 2 marks, explanation 1", 3, ["osmosis", "membrane", "water", "concentration"])[0]
    assert got[:4] == [("keyword", "Key term: osmosis", 0.5), ("keyword", "Key term: membrane", 0.5),
                       ("keyword", "Key term: water", 0.5), ("keyword", "Key term: concentration", 0.5)]
    assert got[4] == ("point", "Explanation", 1.0)
    (pool,), _, _ = mp.read_scheme("any 2 keywords ½ each", 1, ["xylem", "phloem", "cambium"])
    assert (pool.kind, pool.pick, pool.per, pool.marks) == ("keyword", 2, 0.5, 1.0)


def test_step_and_writing_criteria():
    assert crit("Formula 1, substitution 1, answer with unit 1", 3)[0] == [
        ("step", "Formula", 1.0), ("step", "Substitution", 1.0), ("step", "Answer with unit", 1.0)]
    assert crit("formula 1, answer 1", 2)[0] == [("step", "Formula", 1.0), ("step", "Answer", 1.0)]
    assert crit("Format 1, Content 3, Expression 1", 5)[0] == [
        ("writing", "Format", 1.0), ("writing", "Content", 3.0), ("writing", "Expression", 1.0)]
    assert crit("Intro 1 body 2 conclusion 1", 4)[0] == [
        ("writing", "Intro", 1.0), ("writing", "Body", 2.0), ("writing", "Conclusion", 1.0)]


def test_fractions_hindi_and_arabic():
    assert crit("Diagram: 1½, explanation: 1½", 3)[0] == [("diagram", "Diagram", 1.5), ("point", "Explanation", 1.5)]
    assert crit("चित्र 2 अंक, व्याख्या 3 अंक", 5)[0] == [("diagram", "चित्र", 2.0), ("point", "व्याख्या", 3.0)]
    assert crit("الرسم 2 درجة، الشرح 3 درجات", 5)[0] == [("diagram", "الرسم", 2.0), ("point", "الشرح", 3.0)]
    assert mp.scheme_unit("¼ mark per keyword") == 0.25 and mp.scheme_unit("1 mark each") == 0.5


def test_instructions_and_totals_are_not_a_split():
    for scheme in ("accept any correct example", "2 marks", "Total 5 marks", "Award marks as per points in the answer"):
        criteria, _, unread = mp.read_scheme(scheme, 5)
        assert criteria is None and not unread, scheme
    # A deduction rule is an instruction for the model, not a criterion.
    assert crit("deduct ½ mark for missing unit; formula 1, answer 1", 2)[0] == [("step", "Formula", 1.0), ("step", "Answer", 1.0)]


def test_scheme_that_does_not_add_up_is_scaled_and_warned():
    got, warnings, _ = crit("definition 1 + example 1", 3)
    assert got == [("point", "Definition", 1.5), ("point", "Example", 1.5)]
    assert warnings and "adds up to 2" in warnings[0]


def test_unreadable_marks_ask_the_model():
    plan = mp.build_plan(5, "long_answer", "Explain photosynthesis.", scheme="3 marks if fully correct else 1")
    assert plan.needs_model_read and plan.source == "default" and plan.scheme_text


def test_model_reply_is_checked():
    ok = mp.plan_from_model_reply({"criteria": [{"label": "Diagram", "kind": "diagram", "marks": 2},
                                                {"label": "Explanation", "kind": "point", "marks": 3}]}, 5)
    assert [(c.kind, c.marks) for c in ok] == [("diagram", 2.0), ("point", 3.0)]
    pct = mp.plan_from_model_reply({"criteria": [{"label": "Diagram", "kind": "diagram", "marks": 40},
                                                 {"label": "Text", "kind": "point", "marks": 60}]}, 5)
    assert [c.marks for c in pct] == [2.0, 3.0]
    assert mp.plan_from_model_reply({"criteria": [{"label": "A", "kind": "point", "marks": 2}]}, 5) is None
    assert mp.plan_from_model_reply({"criteria": [{"label": "A", "kind": "point", "marks": -1}]}, 5) is None
    assert mp.plan_from_model_reply("not json", 5) is None


# ── Defaults when the teacher wrote no split ─────────────────────────────────

@pytest.mark.parametrize("question,total,qtype,diagram,text", [
    ("Draw a labelled diagram of the human heart.", 3, "diagram", 3.0, 0.0),
    ("Draw the structure of a neuron and name its parts.", 3, "diagram", 3.0, 0.0),
    ("Human heart", 3, "diagram", 3.0, 0.0),
    # A written question that also asks for a diagram: diagram 30 %.
    ("Draw a labelled diagram of the human heart and explain double circulation.", 5, "long_answer", 1.5, 3.5),
    ("Explain photosynthesis with the help of a labelled diagram.", 5, "long_answer", 1.5, 3.5),
    # A Map / Diagram question that also asks to write: diagram 70 %.
    ("Draw a neat diagram of the eye and explain how we see.", 5, "diagram", 3.5, 1.5),
    ("On the outline map of India, locate and label Delhi, Mumbai and Chennai.", 3, "diagram", 3.0, 0.0),
    # Reading a printed figure, or a figure that only illustrates the question: written answers.
    ("Name the parts marked A, B and C in the given figure.", 3, "diagram", 0.0, 3.0),
    ("Calculate the current in the circuit shown in the figure.", 3, "short_answer", 0.0, 3.0),
    ("What is osmosis?", 2, "short_answer", 0.0, 2.0),
])
def test_default_diagram_split(question, total, qtype, diagram, text):
    plan = mp.default_plan(total, qtype, question)
    assert (plan.diagram_marks, plan.text_marks) == (diagram, text)
    assert round(sum(c.marks for c in plan.criteria), 2) == total


def test_default_diagram_criteria():
    plan = mp.default_plan(3, "diagram", "Draw a labelled diagram of the human heart.")
    assert [(c.label, c.marks) for c in plan.criteria] == [("Drawing correct and complete", 1.5), ("Labels correct", 1.5)]
    plan = mp.default_plan(3, "diagram", "On the outline map of India, locate and label Delhi, Mumbai and Chennai.")
    assert [c.label for c in plan.criteria] == ["Map work: places correctly located and named"]


def test_teacher_scheme_wins_over_the_default():
    plan = mp.build_plan(5, "long_answer", "Explain photosynthesis with a labelled diagram.", scheme="diagram 2, explanation 3")
    assert plan.source == "teacher" and (plan.diagram_marks, plan.text_marks) == (2.0, 3.0)


# ── Rounding and keywords ────────────────────────────────────────────────────

def test_rounding_and_splitting():
    assert mp.round_to_unit(1.3) == 1.5 and mp.round_to_unit(1.2) == 1.0 and mp.round_to_unit(1.25) == 1.5
    assert mp.round_to_unit(0.6, 0.25) == 0.5 and mp.round_to_unit(0.65, 0.25) == 0.75
    assert mp.split_marks(3, 2) == [1.5, 1.5] and mp.split_marks(2, 4) == [0.5, 0.5, 0.5, 0.5]
    assert sum(mp.split_marks(2, 3)) == 2


def test_keyword_matching():
    assert mp.keyword_found("chlorophyll", "the green pigment chlorophyl absorbs light")   # spelling slip
    assert mp.keyword_found("carbon dioxide", "uses Carbon-dioxide and water")
    assert mp.keyword_found("ribosomes", "Ribosome")
    assert mp.keyword_found("التمثيل الضوئي", "يحدث التمثيل الضوئى في الأوراق")          # ى / ي
    assert not mp.keyword_found("osmosis", "diffusion of water")
    c = mp.Criterion("C1", "keyword", "Any 2 key terms", 1.0, ["xylem", "phloem", "cambium"], pick=2, per=0.5)
    assert mp.keyword_award(c, "xylem and phloem carry water and food")[0] == 1.0
    assert mp.keyword_award(c, "only xylem")[0] == 0.5
