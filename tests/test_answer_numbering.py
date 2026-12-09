"""Answers whose numbers do not match the paper's, and labels the OCR or the student wrote oddly:
"1. 1.) C" (a number written twice), a whole section numbered 2 lower than the paper, answers out of
order, an earlier copy of an answer written again, "111)" for "iii)". Synthetic papers and sheets.

Run:  python -m pytest tests/test_answer_numbering.py -q
"""

import copy
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import paper_structure as ps  # noqa: E402


def mcq(text, options, correct):
    return {"type": "mcq", "text": text, "marks": 1, "options": options, "answer": {"correctOption": correct}}


PAPER = {"questions": [
    mcq("Which gas do plants take in for photosynthesis?", ["Oxygen", "Nitrogen", "Carbon dioxide", "Helium"], 2),
    mcq("What is the SI unit of force?", ["Newton", "Joule", "Watt", "Pascal"], 0),
    mcq("Which organ pumps blood through the body?", ["Lungs", "Heart", "Liver", "Kidney"], 1),
    mcq("Which metal is liquid at room temperature?", ["Iron", "Copper", "Mercury", "Zinc"], 2),
    {"type": "group", "text": "Answer the following:", "numbering": "roman", "parts": [
        {"type": "very_short_answer", "text": "Why do leaves look green in sunlight?", "marks": 1},
        {"type": "very_short_answer", "text": "Name the pigment that absorbs light in chloroplasts.", "marks": 1}],
     "or": {"type": "group", "text": "Answer the following:", "numbering": "roman", "parts": [
         {"type": "very_short_answer", "text": "Why does iron rust faster in humid coastal air than in dry desert air?", "marks": 1},
         {"type": "very_short_answer", "text": "Write the balanced equation for the rusting of iron with oxygen and water.", "marks": 1}]}},
    {"type": "short_answer", "marks": 2,
     "text": "“The speed of a stone dropped from a tower stays constant while it falls.” Is this statement true? Justify."},
    {"type": "short_answer", "marks": 2,
     "text": "How does a nitro group at the para position change the reactivity of chlorobenzene towards nucleophilic substitution?"},
    {"type": "group", "text": "Name the reaction and complete it:", "numbering": "roman", "parts": [
        {"type": "short_answer", "text": "2CH3CHO with dilute NaOH gives CH3CH(OH)CH2CHO", "marks": 1},
        {"type": "short_answer", "text": "Toluene with chromyl chloride CrO2Cl2 in CS2, then H3O+, gives benzaldehyde", "marks": 1},
        {"type": "short_answer", "text": "A carbonyl compound with hydrazine NH2NH2, then KOH in ethylene glycol on heating, gives an alkane", "marks": 1}]},
    {"type": "group", "text": "Answer the following:", "numbering": "roman", "parts": [
        {"type": "short_answer", "text": "What is osmosis? Why does a raisin swell in water?", "marks": 1},
        {"type": "short_answer", "text": "Calculate the concentration in ppm of 6 g of dissolved salt in 1000 g of sea water.", "marks": 1}]},
    {"type": "group", "text": "Answer the following:", "numbering": "roman", "parts": [
        {"type": "short_answer", "text": "Why is acetylation of aniline needed to obtain monosubstituted products in electrophilic substitution?", "marks": 1},
        {"type": "short_answer", "text": "Convert benzoic acid to benzylamine.", "marks": 1}]},
    {"type": "short_answer", "marks": 3,
     "text": "Explain the mechanism of the acid-catalysed dehydration of ethanol to ethene at 443 K."},
]}


def read(paper, sheet):
    roots = ps.parse_paper(copy.deepcopy(paper))
    segs = ps.segment_answers(roots, sheet)
    return roots, segs, ps.texts_by_node(segs)


# ── A question number written twice ─────────────────────────────────────────

def test_number_written_twice_before_the_letter():
    roots, segs, texts = read(PAPER, "1. 1.) C\n2. 2) A\nQ3) 3) (b)\n4. 4.) C")
    index = ps.node_index(roots)
    assert texts["Q.1"] == "C" and texts["Q.2"] == "A" and texts["Q.3"] == "(b)" and texts["Q.4"] == "C"
    assert ps.grade_objective(index["Q.1"], texts["Q.1"]).score == 1.0
    assert ps.grade_objective(index["Q.3"], texts["Q.3"]).score == 1.0


def test_the_letter_reader_drops_the_question_number_too():
    q1 = ps.node_index(ps.parse_paper(copy.deepcopy(PAPER)))["Q.1"]
    assert ps.read_option_choice(q1, "1.) C") == 2
    assert ps.read_option_choice(q1, "1) (c)") == 2


def test_a_number_in_the_answer_is_kept():
    assert ps._drop_repeated_number("1.5 m", 1) == "1.5 m"
    assert ps._drop_repeated_number("5 - 3 = 2", 5) == "5 - 3 = 2"
    assert ps._drop_repeated_number("3)", 3) == "3)"             # an option number written alone
    assert ps._drop_repeated_number("12. 12) A", 12) == "12) A"   # only one repeat is dropped
    assert ps._drop_repeated_number("10) A", 1) == "10) A"


# ── Whole answers numbered as other questions ───────────────────────────────

SHIFTED = (
    "1. 1.) C\n2. 2.) A\n"
    "3.) (B) i) Iron rusts faster in humid coastal air because water and oxygen together oxidise the iron; "
    "dry desert air has little moisture.\n"
    "ii) 4Fe + 3O2 + 2xH2O gives 2Fe2O3.xH2O, the balanced equation for rusting.\n"
    "4.) The statement is not true. A dropped stone speeds up as it falls, because gravity accelerates it; "
    "its speed stays constant only if air resistance balances its weight.\n"
    "5.) A nitro group at the para position withdraws electrons and stabilises the negative intermediate, "
    "so chlorobenzene reacts faster with nucleophiles in substitution.\n"
    "6.) i) Aldol addition: 2CH3CHO with dilute NaOH gives CH3CH(OH)CH2CHO.\n"
    "ii) Etard reaction: toluene with CrO2Cl2 in CS2, then H3O+, gives benzaldehyde.\n"
    "iii) Wolff-Kishner reduction: the carbonyl compound with NH2NH2 gives a hydrazone; KOH in ethylene glycol "
    "on heating gives the alkane.\n"
)


def test_a_section_numbered_two_lower_goes_to_the_questions_it_answers():
    roots, segs, texts = read(PAPER, SHIFTED)
    assert texts["Q.5.or.i"].startswith("Iron rusts faster")
    assert texts["Q.5.or.ii"].startswith("4Fe + 3O2")
    assert texts["Q.6"].startswith("The statement is not true")
    assert texts["Q.7"].startswith("A nitro group")
    # The part labels are read under the question the answer is moved to: (iii) exists there.
    assert texts["Q.8.i"].startswith("Aldol addition")
    assert texts["Q.8.iii"].startswith("Wolff-Kishner")
    # The objective questions numbered 3 and 4 get no written answer.
    assert "Q.3" not in texts and "Q.4" not in texts
    moved = {s.node_id: s.renumbered_from for s in segs if s.renumbered_from}
    assert moved["Q.5.or.i"] == "Q.3" and moved["Q.6"] == "Q.4" and moved["Q.8.iii"] == "Q.6"
    assert ps.resolve_or_choices(roots, segs)["Q.5"] == "or"


def test_answers_with_the_right_numbers_stay():
    sheet = (
        "5) i) Leaves look green because chlorophyll reflects green light and absorbs the rest of sunlight.\n"
        "ii) Chlorophyll is the pigment.\n"
        "6) No. The speed of a dropped stone increases while it falls because of gravity.\n"
        "7) The nitro group withdraws electrons, so chlorobenzene reacts faster with nucleophiles.\n"
        "8) i) Aldol reaction.\nii) Etard reaction.\niii) Wolff-Kishner reduction.\n"
        "10) Acetylation reduces the activating effect of the amino group, so only one substitution happens.\n"
        "11) Ethanol is protonated by the acid, loses water to give a carbocation, which loses a proton to give ethene.\n"
    )
    roots, segs, texts = read(PAPER, sheet)
    assert not [s for s in segs if s.renumbered_from]
    assert texts["Q.6"].startswith("No. The speed")
    assert texts["Q.10.i"].startswith("Acetylation") if "Q.10.i" in texts else texts["Q.10"].startswith("Acetylation")
    assert texts["Q.11"].startswith("Ethanol is protonated")


def test_a_weak_answer_is_not_pulled_to_an_unanswered_question():
    # 7's answer is thin and shares a few words with 10, which has no answer: it stays at 7.
    sheet = "6) The speed increases because of gravity.\n7) Substitution is faster with the electron withdrawing group.\n"
    roots, segs, texts = read(PAPER, sheet)
    assert texts["Q.7"].startswith("Substitution is faster")
    assert not [s for s in segs if s.renumbered_from]


def test_an_answer_written_out_of_order_is_found():
    # Numbered 2 lower AND out of order: "7.) ii)" after "8.)". The reader took the going-back number
    # for a list item of the answer before it, whose question it does not answer either.
    sheet = (
        "6.) i) Aldol addition: 2CH3CHO with dilute NaOH gives CH3CH(OH)CH2CHO.\n"
        "ii) Etard reaction: toluene with CrO2Cl2 in CS2, then H3O+, gives benzaldehyde.\n"
        "8.) i) Acetylation of aniline protects the amino group and reduces its activating effect, "
        "so electrophilic substitution gives monosubstituted products.\n"
        "7.) ii) Concentration in ppm = mass of dissolved salt / mass of sea water x 10^6 = 6/1000 x 10^6 = 6000 ppm.\n"
    )
    roots, segs, texts = read(PAPER, sheet)
    assert texts["Q.8.i"].startswith("Aldol addition")
    assert texts["Q.10.i"].startswith("Acetylation of aniline")
    assert texts["Q.9.ii"].startswith("Concentration in ppm")
    assert "6000 ppm" not in texts["Q.10.i"]


def test_an_earlier_copy_of_an_answer_is_not_read():
    flow = ("Flowchart: add sodium bicarbonate to each sample; the acid gives brisk effervescence of carbon dioxide, "
            "the alcohol and the aldehyde do not. Then add the DNP reagent: the aldehyde gives an orange precipitate.")
    sheet = f"6) The statement is not true; gravity accelerates the stone so its speed increases.\n9) B.) {flow}\n" \
            f"11) Ethanol is protonated, loses water to a carbocation and then a proton to give ethene.\nii) {flow}\n"
    roots, segs, texts = read(PAPER, sheet)
    assert sum(t.count("Flowchart") for t in texts.values()) == 1
    assert not any(k.startswith("Q.9") for k in texts)


# ── Labels the OCR read oddly ───────────────────────────────────────────────

def test_ocr_digits_for_a_roman_part_label():
    sheet = "8) i) Aldol addition.\nii) Etard reaction.\n111) Wolff-Kishner reduction with hydrazine."
    roots, segs, texts = read(PAPER, sheet)
    assert texts["Q.8.iii"].startswith("Wolff-Kishner")


def test_eleven_is_a_question_when_the_paper_has_one():
    sheet = "8) i) Aldol addition.\nii) Etard reaction.\n11) Ethanol is protonated, loses water and gives ethene."
    roots, segs, texts = read(PAPER, sheet)
    assert texts["Q.11"].startswith("Ethanol is protonated")


def test_side_label_with_a_dot_inside_the_brackets():
    sheet = "5) (B.) i) Iron rusts faster in humid air because of moisture.\nii) 4Fe + 3O2 + 2xH2O gives rust."
    roots, segs, texts = read(PAPER, sheet)
    assert texts["Q.5.or.i"].startswith("Iron rusts")
    assert "Q.5" not in texts      # no "(B.)" left behind as an answer


def test_mcq_answer_with_an_explanation_stays_with_its_question():
    sheet = "1) Answer: (C) Plants take in carbon dioxide and give out oxygen during photosynthesis in sunlight."
    roots, segs, texts = read(PAPER, sheet)
    assert texts["Q.1"].startswith("Answer: (C)")
    assert not [s for s in segs if s.renumbered_from]


def test_working_that_starts_with_a_number_is_not_a_label():
    sheet = "8) i) Aldol addition.\n7A = 2CH3CHO with dilute NaOH\nii) Etard reaction."
    roots, segs, texts = read(PAPER, sheet)
    assert "7A = 2CH3CHO" in texts["Q.8.i"]
    assert not [s for s in segs if s.renumbered_from]


def test_formula_words_written_in_latex_match_the_paper():
    assert ps.content_tokens(r"2\text{CH}_3\text{CHO} - \text{dilute NaOH}") == ["2ch3cho", "dilute", "naoh"]
    assert ps.content_tokens(r"H_2SO_4 and x_{1}") == ["h2so4", "x1"]
    assert ps.content_tokens("2CH3CHO with dilute NaOH") == ["2ch3cho", "dilute", "naoh"]
