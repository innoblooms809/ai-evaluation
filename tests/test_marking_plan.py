# -*- coding: utf-8 -*-
"""Marking plans: the teacher's marking scheme → criteria, and the defaults by question type.

Run:  python -m pytest tests/test_marking_plan.py -q
"""

import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import marking_plan as mp  # noqa: E402


@pytest.mark.parametrize("question, count", [
    ("What is weathering? Name its two types.", 2), ("What are the three states of matter?", 3), ("Which are the two houses of the parliament?", 2),
    ("State the two laws of reflection.", 2), ("ما هي دورة الماء؟ اذكر مرحلتين.", 2), ("اذكر فائدتين للماء.", 2),
    ("Why do two magnets attract?", 1), ("What are magnets?", 1), ("اكتب البروتين الموجود في الحليب.", 1),
])
def test_how_many_things_are_asked(question, count):
    assert mp.question_asks(question)[-1].count == count


def test_the_same_thing_asked_twice_is_one_ask():
    (ask,) = mp.question_asks("Explain how a dam is useful. Give any three uses.")
    assert ask.count == 3
    assert [a.count for a in mp.question_asks("How does a magnet work? Give any two uses.")] == [1, 2]


def test_a_difference_has_no_list_of_names():
    """The example crops in the last cell are no answer by themselves."""
    key = "Rabi | Kharif | sown in winter | sown in the rains | Example: wheat, gram | Example: rice, maize"
    (line,) = mp.question_plan(2, "short_answer", "Distinguish between rabi crops and kharif crops.", model_answer=key)
    assert line.pairs and not line.names


def test_the_list_behind_a_heading_of_a_model_answer():
    key = "Weathering is the breaking down of rocks by heat, water or living things. Types: physical weathering, chemical weathering."
    assert mp.key_list(key) == ("Weathering is the breaking down of rocks by heat, water or living things", ["physical weathering", "chemical weathering"])
    assert mp.listed_names("هي حركة الماء. المراحل: التبخر والتكاثف، الهطول") == ["التبخر", "التكاثف", "الهطول"]
    assert mp.listed_names("Iron, copper and gold") == ["Iron", "copper", "gold"]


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


def test_marks_for_each_of_a_counted_number():
    (c,), _, _ = mp.read_scheme("½ for each of the six blanks, including other right examples. Rice, wheat, give marks.", 3)
    assert (c.kind, c.label, c.marks, c.pick, c.per) == ("point", "Blanks", 3.0, 6, 0.5)
    (c,), _, _ = mp.read_scheme("½ mark for each of the four empty boxes in the table", 2)
    assert (c.label, c.marks, c.pick, c.per) == ("Empty boxes in the table", 2.0, 4, 0.5)
    # "1 for X and 1 per Y" are two rules; "1 mark each for name and function" is one.
    both, _, _ = mp.read_scheme("1 for a clear outline of the leaf and 1 per correctly placed label.", 3)
    assert [(c.label, c.marks, c.pick) for c in both] == [("Clear outline of the leaf", 1.0, 0), ("Correctly placed label", 2.0, 2)]
    (c,), _, _ = mp.read_scheme("1 mark each for name and function", 2)
    assert (c.marks, c.pick, c.per) == (2, 2, 1.0)
    # On a part that only asks for a drawing both are about the drawing.
    plan = mp.build_plan(3, "diagram", "Sketch and label.", scheme="1 for a clear outline of the leaf and 1 per correctly placed label.")
    assert (plan.diagram_marks, plan.text_marks) == (3.0, 0.0)


# ── One line of the plan for each thing the question asks ────────────────────

def lines(question, total, qtype="short_answer", **kw):
    criteria = mp.question_plan(total, qtype, question, **kw)
    return [(c.marks, c.pick, c.per) for c in criteria] if criteria else None


@pytest.mark.parametrize("question,total,plan", [
    ("What is soil erosion? Write any four ways to stop soil erosion.", 3, [(1.0, 0, 0), (2.0, 4, 0.5)]),
    ("What is meant by friction? Write any two uses of friction.", 3, [(1.0, 0, 0), (2.0, 2, 1.0)]),
    ("Define a catalyst and give any two examples.", 2, [(1.0, 0, 0), (1.0, 2, 0.5)]),
    ("Write the names of any two rivers of the Deccan.", 1, [(1.0, 2, 0.5)]),
    ("State the difference between weather and climate.", 2, [(2.0, 2, 1.0)]),
    ("Which metals are liquid? Why are they kept in closed bottles?", 3, [(1.5, 0, 0), (1.5, 0, 0)]),
    ("I have six legs. I make honey. Who am I? What class do I belong to?", 1, [(0.5, 0, 0), (0.5, 0, 0)]),
    ("State two similarities and two differences between a lake and a pond.", 4, [(2.0, 2, 1.0), (2.0, 2, 1.0)]),
    ("State Hooke's law and write its formula. (1+2)", 3, [(1.0, 0, 0), (2.0, 0, 0)]),
    ("Define diffusion. Explain how it takes place in gases.", 5, [(1.0, 0, 0), (4.0, 0, 0)]),
    ("घर्षण क्या है? इसके कोई चार उपयोग लिखिए।", 3, [(1.0, 0, 0), (2.0, 4, 0.5)]),
    ("عرف الاحتكاك واذكر مثالين عليه.", 2, [(1.0, 0, 0), (1.0, 2, 0.5)]),
    # The second sentence only says how many reasons / effects the first one asks for.
    ("Why did the strike fail? Give any three reasons.", 3, [(3.0, 3, 1.0)]),
    ("What are the effects of a drought? Write any four.", 2, [(2.0, 4, 0.5)]),
    ("हड़ताल क्यों असफल हुई? कोई तीन कारण लिखिए।", 3, [(3.0, 3, 1.0)]),
    ("لماذا فشل الإضراب؟ اذكر ثلاثة أسباب.", 3, [(3.0, 3, 1.0)]),
    ("Which gas do plants take in? Give two reasons.", 3, [(1.0, 0, 0), (2.0, 2, 1.0)]),
])
def test_a_line_for_each_thing_asked(question, total, plan):
    assert lines(question, total) == plan


@pytest.mark.parametrize("question,total,qtype", [
    ("Explain the water cycle.", 2, "short_answer"),                          # one thing
    ("Give scientific reasons. Ice floats on water.", 2, "short_answer"),
    ("Why do two magnets attract each other?", 2, "short_answer"),            # "two" is not what is asked
    ("Explain with two examples how levers help us.", 3, "short_answer"),
    ("Write a letter to the mayor and explain why the road is not safe.", 5, "long_answer"),   # one piece of writing
    ("Explain the tides. OR Describe the seasons.", 3, "short_answer"),        # one side is answered
    ("Explain any two of the following laws.", 4, "short_answer"),
    ("Answer any two questions.", 2, "short_answer"),
    ("Calculate the speed and find the time taken.", 3, "numerical"),
    ("Who built the fort, and when was it built, and why?", 0.5, "very_short_answer"),         # too few marks to share
])
def test_one_line_when_nothing_can_be_split(question, total, qtype):
    assert lines(question, total, qtype) is None
    assert [c.kind for c in mp.default_plan(total, qtype, question).criteria] == ["overall"]


def test_an_instruction_over_several_parts():
    over = "Name the state of each city and write one fact about it."
    assert lines(over, 1, of_group=True) == [(0.5, 0, 0), (0.5, 0, 0)]
    assert lines("Write short notes on any three.", 3, of_group=True) is None      # a choice of parts
    assert lines("Give any two uses of each.", 2, of_group=True) == [(2.0, 2, 1.0)]


def test_the_lines_add_up_and_the_teacher_still_decides():
    for total in (1, 2, 3, 4, 5, 6, 8, 10):
        for question in ("What is a fossil? Write any four uses of fossils.", "Define heat and give any three examples.",
                         "What is a dam? Why is it built? Who pays for it?", "State any five rules and two limits."):
            criteria = mp.question_plan(total, "short_answer", question)
            if criteria:
                assert abs(sum(c.marks for c in criteria) - total) < 0.01
                assert all(abs(c.marks * 2 - round(c.marks * 2)) < 1e-6 and c.marks > 0 for c in criteria)
    plan = mp.build_plan(3, "short_answer", "What is a fossil? Write any two uses.", scheme="Meaning 2, uses 1")
    assert plan.source == "teacher" and [c.marks for c in plan.criteria] == [2.0, 1.0]


def test_symbols_to_identify_are_read_not_drawn():
    plan = mp.default_plan(2, "diagram", "Identify the following symbols and state their meaning.")
    assert (plan.diagram_marks, plan.text_marks) == (0.0, 2.0) and [c.marks for c in plan.criteria] == [1.0, 1.0]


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


@pytest.mark.parametrize("question, exact", [
    ("Change the voice: She sings a song.", True), ("Rewrite the sentence in the past tense.", True), ("Correct the following sentence: He have a cow.", True),
    ("Change into indirect speech.", True), ("Use the correct form of the verb.", True), ("वाच्य बदलिए।", True), ("वाक्य शुद्ध कीजिए।", True), ("أعرب الجملة", True),
    ("What happens when two gases combine?", False), ("Is the plane mirror used in cars? Give reasons.", False), ("What is an active volcano?", False),
    ("Write the correct reason for the change of seasons.", False), ("संधि के कारण लिखिए।", False),
])
def test_questions_for_the_exact_words(question, exact):
    assert mp.asks_exact_words(question) is exact


@pytest.mark.parametrize("term, other", [
    ("aerobic", "anaerobic"), ("saturated", "unsaturated"), ("mitosis", "meiosis"), ("absorption", "adsorption"), ("reflection", "refraction"),
    ("nitrate", "nitrite"), ("sulphate", "sulphite"), ("ethane", "ethene"), ("amylase", "amylose"), ("ferrous", "ferric"),
    ("hypotonic", "hypertonic"), ("exothermic", "endothermic"), ("intercellular", "intracellular"), ("microscopic", "macroscopic"),
    ("genotype", "phenotype"), ("latitude", "altitude"), ("afferent", "efferent"), ("neuron", "neutron"), ("nucleus", "nucleolus"),
    ("वायवीय", "अवायवीय"), ("संतृप्त", "असंतृप्त"), ("परावर्तन", "अपवर्तन"), ("هوائي", "لاهوائي")])
def test_a_term_that_looks_alike_is_no_spelling_slip(term, other):
    for a, b in ((term, other), (other, term)):
        assert not mp.keyword_found(a, f"it is {b} here") and mp.keyword_found(a, f"it is {a} here")
    assert not mp.keyword_found(f"{term} process", f"the {other} process")


@pytest.mark.parametrize("term, written", [
    ("phosphorus", "phosphorous"), ("anaerobic", "anerobic"), ("photosynthesis", "photosynthasis"), ("mitochondria", "mitocondria"),
    ("chloroplast", "cloroplast"), ("respiration", "respiraton"), ("विविधता", "वीवीधता"), ("प्रकाश संश्लेषण", "प्रकाश संशलेषण")])
def test_a_spelling_slip_of_a_long_term_is_found(term, written):
    assert mp.keyword_found(term, f"it is {written} here")


# ── The list in a model answer ───────────────────────────────────────────────

@pytest.mark.parametrize("key,head,items", [
    ("Rocks break down slowly. Types: i) physical ii) chemical", "Rocks break down slowly. Types", ["physical", "chemical"]),
    ("Metals that rust are few. Examples: iron, mild steel, cast iron.", "Metals that rust are few", ["iron", "mild steel", "cast iron"]),
    ("Ways:\n• Close the tap\n• Mend the pipe", "Ways", ["Close the tap", "Mend the pipe"]),
    ("(a) Close the tap (b) Mend the pipe", "", ["Close the tap", "Mend the pipe"]),
    ("1) Causes: a) rain b) wind 2) Effects: a) floods b) hunger", "", ["Causes: a) rain b) wind", "Effects: a) floods b) hunger"]),
    ("Snake – Reptile i) Its skin is dry", "Snake – Reptile", ["Its skin is dry"]),
    ("Iron, copper and zinc", "", ["Iron", "copper", "zinc"]),
    ("तेल तथा कोयला जलते हैं। उदाहरण: पेट्रोल, डीजल", "तेल तथा कोयला जलते हैं।", ["पेट्रोल", "डीजल"]),
    # No lists.
    ("From equation (i) the speed is 2 m/s", "From equation (i) the speed is 2 m/s", []),
    ("Ice is light, and it floats on water.", "Ice is light, and it floats on water.", []),
    ("Metals such as iron, copper and gold are strong.", "Metals such as iron, copper and gold are strong.", []),
])
def test_the_list_of_a_model_answer(key, head, items):
    assert mp.key_list(key) == (head, items)


def test_names_are_found_by_code():
    (line,) = mp.question_plan(1, "short_answer", "Write the names of any two rocks.", model_answer="Granite, basalt (trap), marble")
    assert line.names == ["Granite", "basalt (trap)", "marble"]
    assert mp.names_award(line, "granit and trap rock")[0] == 1.0 and mp.names_award(line, "sand and marble")[0] == 0.5
    # Sentences are for the model to judge.
    (line,) = mp.question_plan(2, "short_answer", "Give any two uses of rocks.", model_answer="i) They are used for building houses and roads ii) They are cut into statues")
    assert line.names == []


@pytest.mark.parametrize("question,shown", [
    ("Observe the picture and answer. What gives the energy?", True), ("Identify the following symbols.", True),
    ("दिए गए चित्र को देखकर उत्तर लिखिए।", True), ("Draw a picture of a leaf.", False), ("Explain the water cycle.", False)])
def test_a_question_about_a_printed_picture(question, shown):
    assert mp.shows_picture(question) is shown
