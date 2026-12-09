# -*- coding: utf-8 -*-
"""Reading the teacher's marking scheme the way schemes are really written: formulas and ions
in the text, "1 mark: …", "½ for X", choices (A) / (B), "½ × 4", sentences. Synthetic schemes.

Run:  python -m pytest tests/test_scheme_reading.py -q
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import marking_plan as mp  # noqa: E402


def crit(scheme, total, keywords=()):
    criteria, warnings, unread = mp.read_scheme(scheme, total, keywords)
    return ([(c.kind, c.label, c.marks) for c in criteria] if criteria else None), warnings, unread


def pooled(scheme, total):
    criteria, _, unread = mp.read_scheme(scheme, total)
    assert criteria and not unread, scheme
    return [(c.label, c.marks, c.pick, c.per) for c in criteria]


def test_ion_charges_and_equations_are_text_not_marks():
    # The "+" of Fe³⁺ used to split the scheme, and the 3 of "Fe3" was read as 3 marks.
    assert crit("1 mark: largest [Fe³⁺]/[Fe²⁺] ratio (most positive E)", 1)[0] == [
        ("point", "Largest [Fe3+]/[Fe2+] ratio (most positive E)", 1.0)]
    assert crit("½ for Cu²⁺ + 2e⁻ → Cu, ½ for the E° value", 1)[0] == [
        ("point", "Cu2+ + 2e− → Cu", 0.5), ("point", "E° value", 0.5)]
    assert crit("1 mark: v = u + at; 1 mark: substitution", 2)[0] == [
        ("point", "v = u + at", 1.0), ("step", "Substitution", 1.0)]


def test_marks_written_before_the_point():
    # "1 mark: …" gives the marks of what follows (it used to be dropped as a total).
    assert crit("1 mark: formula with substitution; 1 mark: answer with unit", 2)[0] == [
        ("step", "Formula with substitution", 1.0), ("step", "Answer with unit", 1.0)]
    assert crit("1 mark: two reasons; 1 mark: Q", 2)[0] == [("point", "2 reasons", 1.0), ("point", "Q", 1.0)]
    assert crit("1 mark: not always, the rate falls with time; 1 mark: example", 2)[0] == [
        ("point", "Not always, the rate falls with time", 1.0), ("point", "Example", 1.0)]
    # A real total before the points is still not a point.
    assert crit("4 marks: 1 for the aim, 3 for the method", 4)[0] == [("point", "Aim", 1.0), ("step", "Method", 3.0)]


def test_one_letter_names_and_case_are_kept():
    assert crit("½ for P, ½ for reason", 1)[0] == [("point", "P", 0.5), ("point", "Reason", 0.5)]
    assert crit("1 mark: NaCl is ionic; 1 mark: pH of the buffer", 2)[0] == [
        ("point", "NaCl is ionic", 1.0), ("point", "pH of the buffer", 1.0)]
    # "½ formula" is the formula ("for" inside a word is not "for").
    assert crit("½ formula, ½ index of refraction", 1)[0] == [("step", "Formula", 0.5), ("point", "Index of refraction", 0.5)]


def test_subject_words_are_not_deductions():
    assert crit("½ more than 50 mL, ½ reason (negative deviation)", 1)[0] == [
        ("point", "More than 50 mL", 0.5), ("point", "Reason (negative deviation)", 0.5)]
    assert crit("½ less basic, ½ loses electrons more easily", 1)[0] == [
        ("point", "Less basic", 0.5), ("point", "Loses electrons more easily", 0.5)]
    # A deduction is still an instruction, not a point.
    assert crit("−½ for a missing unit; formula 1, answer 1", 2)[0] == [("step", "Formula", 1.0), ("step", "Answer", 1.0)]
    assert crit("½ mark to be deducted for no unit; formula 1, answer 1", 2)[0] == [("step", "Formula", 1.0), ("step", "Answer", 1.0)]


def test_brackets_names_and_numbers_inside_the_text():
    assert crit("1 for the explanation (resonance; inductive effect), 1 for the order", 2)[0] == [
        ("point", "Explanation (resonance; inductive effect)", 1.0), ("point", "Order", 1.0)]
    assert crit("1 mark: 2,4-DNP test; 1 mark: Tollens' test", 2)[0] == [
        ("point", "2,4-DNP test", 1.0), ("point", "Tollens' test", 1.0)]
    assert crit("½ loss of 2°/3° structure, ½ slope = −Ea/2.303R", 1)[0] == [
        ("point", "Loss of 2°/3° structure", 0.5), ("point", "Slope = −Ea/2.303R", 0.5)]
    assert crit("1 mark for the full sequence (½ if one name is missing)", 1)[0] == [
        ("point", "Full sequence (0.5 if 1 name is missing)", 1.0)]


def test_halves_added_and_marks_for_each():
    assert crit("½ + ½ for the two products, 1 for the mechanism", 2)[0] == [
        ("point", "2 products", 1.0), ("point", "Mechanism", 1.0)]
    assert pooled("½ for each half-reaction", 1) == [("Half-reaction", 1.0, 2, 0.5)]
    # Two "each" rules share the marks left.
    assert pooled("½ each half-reaction, ½ each use", 2) == [("Half-reaction", 1.0, 2, 0.5), ("Use", 1.0, 2, 0.5)]
    assert pooled("each correct step carries 1 mark", 3) == [("Step", 3.0, 3, 1.0)]


def test_marks_times_points():
    assert pooled("½ × 4 = 2", 2) == [("Points", 2.0, 4, 0.5)]
    assert pooled("Any four differences (½ × 4)", 2) == [("Differences", 2.0, 4, 0.5)]
    assert pooled("1 × 3 = 3", 3) == [("Points", 3.0, 3, 1.0)]


def test_choices_a_and_b_are_marked_one_at_a_time():
    # "Attempt either (A) or (B)": each choice is worth the part's 2 marks, not 4 together.
    got = crit("(A) 1 mark for the isomer + 1 mark for reason; (B) 1 mark for 'more acidic' + 1 mark for using "
               "the table values", 2)[0]
    assert got == [("point", "(A) Isomer / (B) 'more acidic'", 1.0), ("point", "(A) Reason / (B) Using the table values", 1.0)]
    assert crit("(A) 1 for the name + 1 for the use OR (B) 1 for the colour + 1 for the reason", 2)[0] == [
        ("point", "(A) Name / (B) Colour", 1.0), ("point", "(A) Use / (B) Reason", 1.0)]
    # Choices marked differently: the whole part, with the scheme for the AI (not a sum of both).
    got, warnings, unread = crit("(A) 1 for X + 1 for Y; (B) 2 for the derivation", 2)
    assert got is None and not unread and warnings
    # Sub-parts whose marks add up to the part are read as one scheme.
    assert crit("(a) 1 mark, (b) 1 mark", 2)[0] == [("point", "Part (a)", 1.0), ("point", "Part (b)", 1.0)]


def test_reading_a_graph_is_not_a_diagram():
    assert crit("1 mark for the trend, 1 mark for using the graph values", 2)[0] == [
        ("point", "Trend", 1.0), ("point", "Using the graph values", 1.0)]
    plan = mp.build_plan(2, "short_answer", "Use the graph to compare the two acids.",
                         scheme="1 mark for the trend, 1 mark for using the graph values")
    assert plan.diagram_marks == 0 and plan.text_marks == 2
    # Drawing the graph is still diagram work.
    assert crit("2 marks for the graph, 1 for the slope", 3)[0] == [("diagram", "Graph", 2.0), ("point", "Slope", 1.0)]


def test_in_terms_of_is_not_a_key_term():
    assert crit("1 mark: explanation in terms of bond energy, 1 mark: example", 2, ["bond energy"])[0] == [
        ("point", "Explanation in terms of bond energy", 1.0), ("point", "Example", 1.0)]


def test_award_sentences_square_brackets_and_decimal_commas():
    assert crit("Award 1 mark for the definition and 1 mark for an example", 2)[0] == [
        ("point", "Definition", 1.0), ("point", "Example", 1.0)]
    assert crit("1 mark for the correct answer. ½ mark for the unit. ½ mark for the formula.", 2)[0] == [
        ("step", "Correct answer", 1.0), ("step", "Unit", 0.5), ("step", "Formula", 0.5)]
    assert crit("1 mark: an example, e.g. sodium chloride", 1)[0] == [("point", "Example, e.g. sodium chloride", 1.0)]
    assert crit("Definition [1]\nExample [1]", 2)[0] == [("point", "Definition", 1.0), ("point", "Example", 1.0)]
    assert crit("Definition [1] Example [1]", 2)[0] == [("point", "Definition", 1.0), ("point", "Example", 1.0)]
    assert crit("Diagram 1,5, explanation 1,5", 3)[0] == [("diagram", "Diagram", 1.5), ("point", "Explanation", 1.5)]
    assert crit("सूत्र 1 अंक। उत्तर 1 अंक।", 2)[0] == [("step", "सूत्र", 1.0), ("step", "उत्तर", 1.0)]


def test_what_cannot_be_read_still_goes_to_the_model():
    for scheme in ("3 marks if fully correct else 1", "1 for definition 2 for diagram if labelled else 1"):
        criteria, _, unread = mp.read_scheme(scheme, 3)
        assert criteria is None and unread, scheme
    # A plain total, or only instructions: the whole part, nothing to ask.
    for scheme in ("1 mark", "Accept H2O or water", "½ + ½"):
        criteria, _, unread = mp.read_scheme(scheme, 1)
        assert criteria is None and not unread, scheme
