"""Unit tests for paper_structure.py (no model needed).

Run:  python -m pytest tests/test_paper_structure.py -q
"""

import copy
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import paper_structure as ps  # noqa: E402

# A paper with every question type the paper builder offers.
PAPER = {
    "schema": "viaexam.paper/v1",
    "questions": [
        {"number": 1, "type": "mcq", "text": "Which organelle is the powerhouse of the cell?",
         "options": ["Nucleus", "Mitochondria", "Ribosome", "Golgi body"], "marks": 1,
         "answer": {"correctOption": 1}},
        {"number": 2, "type": "true_false", "text": "Plants make their food by photosynthesis.", "marks": 1,
         "answer": {"trueFalse": True}},
        {"number": 3, "type": "fill_in_the_blank", "text": "The green pigment in leaves is ______.", "marks": 1,
         "answer": {"text": "chlorophyll"}},
        {"number": 4, "type": "match", "text": "Match the animals with their homes:",
         "match": {"left": ["Lion", "Fish", "Eagle"], "right": ["Water", "Sky", "Forest"]}, "marks": 3,
         "answer": {"matchKey": [2, 0, 1]}},
        {"number": 5, "type": "group", "text": "Answer any two of the following:", "numbering": "alpha", "attemptAny": 2,
         "parts": [
             {"type": "short_answer", "text": "Define a cell.", "marks": 2,
              "answer": {"text": "A cell is the basic structural and functional unit of life."}},
             {"type": "group", "text": "Name the organelle", "numbering": "roman", "parts": [
                 {"type": "very_short_answer", "text": "that makes proteins.", "marks": 1, "answer": {"text": "Ribosome"}},
                 {"type": "very_short_answer", "text": "that stores water.", "marks": 1, "answer": {"text": "Vacuole"}},
             ]},
             {"type": "short_answer", "text": "What is osmosis?", "marks": 2,
              "answer": {"text": "Osmosis is the movement of water across a semi-permeable membrane."}},
         ]},
        {"number": 6, "type": "comprehension", "text": "Read the passage and answer the questions that follow.",
         "passage": {"title": "The Forest", "text": "Forests are home to many animals. They give us oxygen, wood and medicines."},
         "numbering": "roman", "parts": [
             {"type": "mcq", "text": "Forests give us", "options": ["oxygen", "plastic", "steel", "glass"], "marks": 1,
              "answer": {"correctOption": 0}},
             {"type": "short_answer", "text": "Name one thing forests are home to.", "marks": 2,
              "answer": {"text": "Forests are home to many animals."}},
         ]},
        {"number": 7, "type": "long_answer", "text": "Explain the water cycle.", "marks": 5, "wordLimit": "80-100 words",
         "answer": {"text": "Water evaporates, condenses into clouds, falls as precipitation and collects in rivers and oceans."},
         "or": {"type": "long_answer", "text": "Explain the carbon cycle.", "marks": 5,
                "answer": {"text": "Carbon moves between the atmosphere, plants, animals and oceans through photosynthesis and respiration."}}},
        {"number": 8, "type": "assertion_reason", "assertion": "The sun rises in the east.",
         "reason": "The earth rotates from west to east.", "marks": 1, "answer": {"correctOption": 0}},
    ],
}


def roots():
    return ps.parse_paper(copy.deepcopy(PAPER))


# ── Parsing ────────────────────────────────────────────────────────────────────

def test_parse_ids_types_and_marks():
    r = roots()
    ids = [n.id for n in ps.leaves(r)]
    assert ids == ["Q.1", "Q.2", "Q.3", "Q.4", "Q.5.a", "Q.5.b.i", "Q.5.b.ii", "Q.5.c",
                   "Q.6.i", "Q.6.ii", "Q.7", "Q.7.or", "Q.8"]
    idx = ps.node_index(r)
    assert idx["Q.5"].type == "group" and idx["Q.5.b"].type == "group"
    assert idx["Q.6"].type == "comprehension"
    # attempt any 2 of (a)=2, (b)=1+1, (c)=2 → 4
    assert ps.computed_marks(idx["Q.5"]) == 4
    assert ps.computed_marks(idx["Q.6"]) == 3
    assert ps.total_marks(r) == 1 + 1 + 1 + 3 + 4 + 3 + 5 + 1
    assert idx["Q.5.b.ii"].path_label == "5 (b) (ii)"
    assert idx["Q.7.or"].path_label == "7 OR"


def test_parse_rejects_non_papers_and_numbers_duplicates():
    for bad in [None, "[]", {"questions": []}, {"nope": 1}]:
        try:
            ps.parse_paper(bad)
        except (ValueError, TypeError):
            pass
        else:
            raise AssertionError(f"should reject {bad!r}")
    r = ps.parse_paper({"questions": [{"text": "a", "marks": 1}, {"number": 1, "text": "b", "marks": 1}]})
    assert [n.id for n in r] == ["Q.1", "Q.2"]


def test_question_and_context_text():
    idx = ps.node_index(roots())
    assert "Name the organelle that makes proteins." in ps.question_text(idx["Q.5.b.i"])
    assert ps.context_text(idx["Q.6.ii"]).startswith('"The Forest": Forests are home')
    assert "(b) Mitochondria" in ps.question_text(idx["Q.1"])
    assert ps.model_answer_text(idx["Q.1"]) == "Correct option: (b) Mitochondria"
    assert ps.model_answer_text(idx["Q.4"]).startswith("1 → (c) Forest")
    assert "Assertion (A): The sun rises" in ps.question_text(idx["Q.8"])


# ── OCR markdown ───────────────────────────────────────────────────────────────

def test_clean_ocr_markdown():
    md = "## Answer Sheet\n**1.** (b) Mitochondria\n- 2) True\n| 3 | chlorophyll |\n|---|---|\n~~wrong~~ right\n\n---\n\n### Q4 1-c"
    out = ps.clean_ocr_markdown(md).split("\n")
    assert "1. (b) Mitochondria" in out
    assert "2) True" in out
    assert "3. chlorophyll" in out
    assert "right" in out and not any("wrong" in l for l in out)
    assert "[[PAGE:2]]" in out
    assert "Q4 1-c" in out
    assert ps.clean_ocr_markdown("--- Page 3 ---\nx").split("\n")[0] == "[[PAGE:3]]"
    assert ps.clean_ocr_markdown("प्रश्न १. सत्य") == "प्रश्न 1. सत्य"


# ── Reading a student's sheet ──────────────────────────────────────────────────

STUDENT = """Q1. (b) Mitochondria
2. True
3. chlorophyll
4. 1-c, 2-a, 3-b
5 (a) A cell is the basic unit of life.
(b) (i) Ribosome
(ii) Vacuole
---
6. (i) (a)
(ii) Many animals live in forests.
7. OR
Carbon moves through photosynthesis and respiration between plants and the atmosphere.
8. (a)
"""


def test_segment_student_sheet():
    r = roots()
    texts = ps.texts_by_node(ps.segment_answers(r, STUDENT))
    assert texts["Q.1"] == "(b) Mitochondria"
    assert texts["Q.2"] == "True"
    assert texts["Q.3"] == "chlorophyll"
    assert texts["Q.4"] == "1-c, 2-a, 3-b"
    assert texts["Q.5.a"] == "A cell is the basic unit of life."
    assert texts["Q.5.b.i"] == "Ribosome"
    assert texts["Q.5.b.ii"] == "Vacuole"
    assert "Q.5.c" not in texts
    assert texts["Q.6.i"] == "(a)"
    assert texts["Q.6.ii"] == "Many animals live in forests."
    assert texts["Q.7.or"].startswith("Carbon moves")
    assert "Q.7" not in texts
    assert texts["Q.8"] == "(a)"


def test_segment_pages_are_kept_on_segments():
    segs = ps.segment_answers(roots(), STUDENT)
    by_id = {s.node_id: s for s in segs if s.node_id}
    assert by_id["Q.5.b.ii"].page == 1
    assert by_id["Q.6.ii"].page == 2


def test_label_spellings():
    r = roots()
    cases = {
        "5b(ii) Vacuole": "Q.5.b.ii",
        "5.b.ii Vacuole": "Q.5.b.ii",
        "5bii Vacuole": "Q.5.b.ii",
        "Q.5(b)(i) Ribosome": "Q.5.b.i",
        "Ans 5 (c): Osmosis is movement of water": "Q.5.c",
        "Question 6 (ii) Animals": "Q.6.ii",
    }
    for line, expected in cases.items():
        texts = ps.texts_by_node(ps.segment_answers(r, line))
        assert expected in texts, (line, texts)


def test_inline_parts_on_one_line():
    texts = ps.texts_by_node(ps.segment_answers(roots(), "5. (a) A cell is the unit of life (c) Osmosis is movement of water"))
    assert texts["Q.5.a"] == "A cell is the unit of life"
    assert texts["Q.5.c"] == "Osmosis is movement of water"


def test_mcq_answer_on_next_line_is_not_the_next_part():
    texts = ps.texts_by_node(ps.segment_answers(roots(), "6 (i)\n(a)\n(ii) Many animals live there"))
    assert texts["Q.6.i"] == "(a)"
    assert texts["Q.6.ii"] == "Many animals live there"


def test_numbered_points_inside_an_answer_are_not_questions():
    paper = {"questions": [
        {"number": 1, "type": "short_answer", "text": "Name two organelles.", "marks": 2, "answer": {"text": "Mitochondria, Ribosome"}},
        {"number": 2, "type": "short_answer", "text": "What is a cell?", "marks": 2, "answer": {"text": "The basic unit of life."}},
        {"number": 3, "type": "short_answer", "text": "What is osmosis?", "marks": 2, "answer": {"text": "Movement of water."}},
    ]}
    r = ps.parse_paper(paper)
    sheet = "1. Organelles are:\n1. Mitochondria\n2. Ribosome\n2. A cell is the basic unit of life.\n3. Osmosis is the movement of water."
    texts = ps.texts_by_node(ps.segment_answers(r, sheet))
    assert texts["Q.1"].split("\n") == ["Organelles are:", "1. Mitochondria", "2. Ribosome"]
    assert texts["Q.2"] == "A cell is the basic unit of life."
    assert texts["Q.3"] == "Osmosis is the movement of water."


OUT_OF_ORDER_PAPER = {"questions": [
    {"number": 1, "text": "What is photosynthesis?", "marks": 2, "answer": {"text": "Plants make food using sunlight, water and carbon dioxide."}},
    {"number": 2, "text": "What is respiration?", "marks": 2, "answer": {"text": "Breaking down glucose to release energy."}},
    {"number": 3, "text": "What is digestion?", "marks": 2, "answer": {"text": "Breaking down food into simple substances."}},
]}


def test_out_of_order_answer_is_found_by_its_content():
    r = ps.parse_paper(copy.deepcopy(OUT_OF_ORDER_PAPER))
    sheet = "3. Digestion is breaking down food into simple substances.\n1. Photosynthesis: plants make food using sunlight and water."
    texts = ps.texts_by_node(ps.segment_answers(r, sheet))
    assert texts["Q.3"].startswith("Digestion")
    assert texts["Q.1"].startswith("Photosynthesis")


def test_answers_are_placed_by_the_question_paper_not_the_model_answer():
    # "1." after question 3, with words of question 1's MODEL answer but not of question 1 itself: the
    # label reader no longer reads the model answer, so the line stays where it is (the AI search,
    # which reads the questions, places it later — checked against the sheet).
    r = ps.parse_paper(copy.deepcopy(OUT_OF_ORDER_PAPER))
    sheet = "3. Digestion is breaking down food into simple substances.\n1. Plants make food using sunlight and water."
    texts = ps.texts_by_node(ps.segment_answers(r, sheet))
    assert "Q.1" not in texts
    assert texts["Q.3"].endswith("1. Plants make food using sunlight and water.")


def test_plain_number_at_line_start_is_not_a_question():
    texts = ps.texts_by_node(ps.segment_answers(roots(), "1. (b)\n2 molecules of oxygen are made\n"))
    assert texts["Q.1"].split("\n") == ["(b)", "2 molecules of oxygen are made"]


def test_hindi_labels():
    texts = ps.texts_by_node(ps.segment_answers(roots(), "प्रश्न १. (ख)\nउत्तर 2: सत्य"))
    assert texts["Q.1"] == "(ख)"
    assert texts["Q.2"] == "सत्य"


# ── OR ─────────────────────────────────────────────────────────────────────────

def test_or_side_found_from_content_when_not_written():
    r = roots()
    segs = ps.segment_answers(r, "7. Carbon moves between the atmosphere, plants and animals through photosynthesis and respiration.")
    choices = ps.resolve_or_choices(r, segs)
    assert choices["Q.7"] == "or"
    assert ps.texts_by_node(segs).keys() == {"Q.7.or"}


def test_or_main_side_stays():
    r = roots()
    segs = ps.segment_answers(r, "7. Water evaporates and condenses into clouds, then falls as rain.")
    assert ps.resolve_or_choices(r, segs)["Q.7"] == "main"


# ── Deterministic marking ──────────────────────────────────────────────────────

def test_grade_objective():
    idx = ps.node_index(roots())
    assert ps.grade_objective(idx["Q.1"], "(b) Mitochondria").score == 1
    assert ps.grade_objective(idx["Q.1"], "Option B").score == 1
    assert ps.grade_objective(idx["Q.1"], "Mitochondria").score == 1
    assert ps.grade_objective(idx["Q.1"], "(c)").score == 0
    # Two options picked: no marks by rule and flagged for the teacher — never sent to the model.
    two = ps.grade_objective(idx["Q.1"], "(b) or (c)")
    assert two.score == 0 and two.confidence < 0.5 and "Could not read which option" in two.reasoning
    assert ps.grade_objective(idx["Q.1"], "ख").score == 1                # Hindi letter
    assert ps.grade_objective(idx["Q.2"], "True").score == 1
    assert ps.grade_objective(idx["Q.2"], "F").score == 0
    assert ps.grade_objective(idx["Q.2"], "सत्य").score == 1
    assert ps.grade_objective(idx["Q.3"], "Chlorophyl").score == 1        # OCR / spelling slip
    assert ps.grade_objective(idx["Q.3"], "xylem") is None                # the model decides
    g = ps.grade_objective(idx["Q.4"], "1-c, 2-a, 3-b")
    assert g.score == 3 and g.method == "rule_match"
    assert ps.grade_objective(idx["Q.4"], "1-c, 2-b, 3-a").score == 1
    assert ps.grade_objective(idx["Q.4"], "Lion - Forest, Fish - Water, Eagle - Sky").score == 3
    assert ps.grade_objective(idx["Q.8"], "(a)").score == 1
    assert ps.grade_objective(idx["Q.6.i"], "(a) oxygen").score == 1
    assert ps.grade_objective(idx["Q.5.a"], "A cell is …") is None       # subjective
    assert ps.grade_objective(idx["Q.1"], "") is None


def test_multi_blank():
    r = ps.parse_paper({"questions": [{"number": 1, "type": "fill_in_the_blank",
                                         "text": "Water is made of ______ and ______.", "marks": 2,
                                         "answer": {"text": "hydrogen, oxygen"}}]})
    leaf = r[0]
    assert ps.grade_objective(leaf, "hydrogen, oxygen").score == 2
    assert ps.grade_objective(leaf, "hydrogen, nitrogen").score == 1


# ── Uploaded model answer ──────────────────────────────────────────────────────

KEY_SHEET = """# Model Answer
**1.** (b) Mitochondria
**2.** True
3. chlorophyll
4. 1 - c, 2 - a, 3 - b
5. (a) A cell is the basic structural unit of life.
(b) (i) Ribosome (ii) Vacuole
(c) Osmosis is the movement of water.

---

6. (i) (a) oxygen
(ii) Animals
7. Evaporation, condensation, precipitation and collection.
OR
Carbon moves through photosynthesis and respiration.
8. (a)
"""


def test_apply_uploaded_key():
    data = copy.deepcopy(PAPER)
    for q in data["questions"]:          # an uploaded key: the paper has no typed answers
        q.pop("answer", None)
        for p in q.get("parts", []):
            p.pop("answer", None)
            for pp in p.get("parts", []):
                pp.pop("answer", None)
        if "or" in q:
            q["or"].pop("answer", None)
    r = ps.parse_paper(data)
    applied = ps.apply_key_text(r, KEY_SHEET)
    idx = ps.node_index(r)
    assert idx["Q.1"].answer.correct_option == 1
    assert idx["Q.2"].answer.true_false is True
    assert idx["Q.4"].answer.match_key == [2, 0, 1]
    assert idx["Q.5.b.i"].answer.text == "Ribosome"
    assert idx["Q.5.b.ii"].answer.text == "Vacuole"
    assert idx["Q.6.i"].answer.correct_option == 0
    assert idx["Q.7"].answer.text.startswith("Evaporation")
    assert idx["Q.7.or"].answer.text.startswith("Carbon moves")
    assert idx["Q.8"].answer.correct_option == 0
    assert set(applied) == {n.id for n in ps.leaves(r)}
    # …and the uploaded key marks objective answers deterministically.
    assert ps.grade_objective(idx["Q.1"], "(b)").score == 1
    assert ps.grade_objective(idx["Q.4"], "1-c 2-a 3-b").score == 3


def test_typed_key_is_not_overwritten_by_upload():
    r = roots()
    ps.apply_key_text(r, "1. (c)")
    assert ps.node_index(r)["Q.1"].answer.correct_option == 1


# ── Totals ─────────────────────────────────────────────────────────────────────

def test_aggregate_attempt_any_and_or():
    r = roots()
    S = ps.LeafScore
    scores = {
        "Q.1": S(1, 1, True), "Q.2": S(1, 1, True), "Q.3": S(1, 1, True), "Q.4": S(3, 3, True),
        "Q.5.a": S(2, 2, True), "Q.5.b.i": S(1, 1, True), "Q.5.b.ii": S(0, 1, True), "Q.5.c": S(2, 2, True),
        "Q.6.i": S(1, 1, True), "Q.6.ii": S(1, 2, True),
        "Q.7": S(0, 5, False), "Q.7.or": S(4, 5, True), "Q.8": S(1, 1, True),
    }
    totals, obtained, maximum = ps.aggregate(r, scores, {"Q.7": "or"})
    # Q5: best two of (a)=2, (b)=1, (c)=2 → 4; (b) is not counted
    assert totals["Q.5"].obtained == 4 and totals["Q.5"].maximum == 4
    assert totals["Q.5.b"].counted is False and "Attempt any 2" in totals["Q.5.b"].reason
    assert totals["Q.5.b.i"].counted is False
    assert totals["Q.5.a"].counted and totals["Q.5.c"].counted
    # Q7: the OR side counts
    assert totals["Q.7.or"].counted and not totals["Q.7"].counted
    assert totals["Q.7"].chosen == "or"
    assert maximum == 19
    assert obtained == 1 + 1 + 1 + 3 + 4 + 2 + 4 + 1


def test_aggregate_or_both_answered_takes_better():
    r = roots()
    S = ps.LeafScore
    totals, obtained, _ = ps.aggregate(r, {"Q.7": S(2, 5, True), "Q.7.or": S(3, 5, True)}, {"Q.7": "both"})
    assert totals["Q.7.or"].counted and not totals["Q.7"].counted
    assert obtained == 3
