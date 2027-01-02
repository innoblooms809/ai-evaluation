"""
answer_points.py — cutting an answer into statements, comparing each with the model answer, and the
marks the right ones earn. Every answer here is invented. No model, no torch.
"""

from __future__ import annotations

import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import answer_points as ap  # noqa: E402
import marking_plan as mp  # noqa: E402

# ── 1. The pieces of an answer ────────────────────────────────────────────────

@pytest.mark.parametrize("text, pieces", [
    ("It is a gas. It has no colour.", ["It is a gas.", "It has no colour."]),
    ("i) It is a gas\nii) It has no colour", ["i) It is a gas", "ii) It has no colour"]),
    ("Uses: i) in cooking ii) in cars", ["Uses:", "i) in cooking", "ii) in cars"]),
    ("1. Iron rusts. 2. Gold does not.", ["1. Iron rusts.", "2. Gold does not."]),
    # Handwriting goes on in the next line.
    ("The heart pumps blood to all\nparts of the body.", ["The heart pumps blood to all parts of the body."]),
    # No cut inside "e.g.", a number or an initial.
    ("Some metals, e.g. Iron, rust. It takes 2.5 g.", ["Some metals, e.g. Iron, rust.", "It takes 2.5 g."]),
    ("Ans.\n\nIt melts at 0 °C.\n----", ["It melts at 0 °C."]),
    # Hindi sentences end with "।".
    ("पौधे भोजन बनाते हैं। वे ऑक्सीजन देते हैं।", ["पौधे भोजन बनाते हैं।", "वे ऑक्सीजन देते हैं।"]),
    ("पाणी गरम होते. त्याची वाफ होते.", ["पाणी गरम होते.", "त्याची वाफ होते."]),
    # A table row is one piece, a flow chart one for each arrow.
    ("Metal | Non-metal\nshiny | dull", ["Metal | Non-metal", "shiny | dull"]),
    ("The food goes:\n```mermaid\ngraph TD\nA[Sun] --> B[Grass]\nB -->|eaten by| C[\"Goat,\nsheep\"]\n```\nThat is all.",
     ["The food goes:", "Sun → Grass", "Grass → Goat, sheep", "That is all."]),
    ("A[Sun] --> B(Grass) --> C{Goat}", ["Sun → Grass", "Grass → Goat"]),
    # A line of nothing but names is a list of names; a connecting word alone says nothing.
    ("Iron, copper and gold", ["Iron", "copper", "gold"]),
    ("It is strong, light and cheap.\n6) Hence\nIt lasts long.", ["It is strong, light and cheap.", "It lasts long."]),
    # A list label that stands alone: no statement, or the label of the next line.
    ("It is strong.\nii\nIt is light.\niii", ["It is strong.", "It is light."]),
    ("It is strong.\n2\nIt is light.", ["It is strong.", "2) It is light."]),
    ("Number of legs:\n8", ["Number of legs:", "8"]),
])
def test_an_answer_is_cut_into_its_statements(text, pieces):
    assert ap.answer_pieces(text) == pieces


def test_the_names_in_a_sentence_are_separate_when_the_question_asks_for_names():
    text = "Iron and ear pins are two metal things."
    assert ap.answer_pieces(text) == [text]
    # Each with what the sentence says.
    assert ap.answer_pieces("Iron and ear pins are two metal things.", names_asked=True) == ["Iron", "ear pins are two metal things."]
    assert ap.answer_pieces("Two metals are iron and copper.", names_asked=True) == ["Two metals are iron", "copper"]
    # A sentence with a comma in it is no list of names.
    assert ap.answer_pieces("Iron rusts in wet air, gold never does that.", names_asked=True) == ["Iron rusts in wet air, gold never does that."]


def test_the_rest_of_the_sentence_is_left_out_when_it_only_says_the_question_again():
    question = "Write the names of any two useless organs."
    both = ["Appendix", "ear muscles"]
    assert ap.answer_pieces("Appendix and ear muscles are two useless organs.", names_asked=True, question=question) == both
    assert ap.answer_pieces("The two useless organs are Appendix and ear muscles", names_asked=True, question=question) == both
    assert ap.answer_pieces("Appendix and ear muscles are small", names_asked=True, question=question) == ["Appendix", "ear muscles are small"]


def test_a_sentence_with_two_answers_is_cut_when_the_question_asks_two_things():
    text = "A whale is a mammal and it has lungs."
    assert ap.answer_pieces(text) == [text]
    assert ap.answer_pieces(text, several_asked=True) == ["A whale is a mammal", "it has lungs."]
    assert ap.answer_pieces("class - bird  feature - feathers", several_asked=True) == ["class - bird", "feature - feathers"]


ANIMAL_Q = "Identify the class/phylum of the given animal and write one characteristic of it. Tiger"


@pytest.mark.parametrize("text, pieces", [
    ("Tiger -> Mammalia -> It has hair.", ["Tiger -> Mammalia", "It has hair."]),
    ("Mammalia : They have hair", ["Mammalia", "They have hair"]),
    ("Tiger is a cat of the class Mammalia", ["Tiger is a cat", "of the class Mammalia"]),
    # A heading, or a word of the question, stays with its answer.
    ("Feature : they have hair", ["Feature : they have hair"]),
    ("charecteristic - They have hair", ["charecteristic - They have hair"]),
    ("Zn + H2SO4 -> ZnSO4 + H2", ["Zn + H2SO4 -> ZnSO4 + H2"]),
])
def test_a_name_and_what_is_said_of_it_are_two_answers_when_one_of_each_is_asked_for(text, pieces):
    assert ap.answer_pieces(text, several_asked=True, question=ANIMAL_Q, one_each=True) == pieces
    assert ap.asks_one_of_each(plan(ANIMAL_Q, "Tiger - Mammalia. i) It has hair.", 1))
    # "any two uses": what is said of a use is no second use.
    assert not ap.asks_one_of_each(plan("What is zinc? Write any two uses of it.", "A metal. i) Batteries ii) Paint", 3))
    assert ap.answer_pieces("Paint : it has zinc in it", several_asked=True) == ["Paint : it has zinc in it"]


def test_examples_behind_their_heading_are_separate_names():
    for text in ("Ex - iron, grey tin", "e.g. iron and grey tin", "Examples : iron, grey tin", "ex.\niron\ngrey tin"):
        assert ap.answer_pieces(text, names_asked=True, several_asked=True) == ["iron", "grey tin"]


def test_a_long_answer_has_a_limited_number_of_pieces():
    text = "\n".join(f"{i}. Fact number {i} about rocks." for i in range(1, 30))
    pieces = ap.answer_pieces(text)
    assert len(pieces) == ap.MAX_PIECES and "Fact number 29" in pieces[-1]      # nothing is lost


# ── 2. What the model answer says ─────────────────────────────────────────────

RUST_Q = "Give reasons. Iron gates are painted."
RUST_KEY = ("i. Iron reacts with oxygen and water of the air and a brown layer called rust forms. "
            "ii. Rust makes the iron weak. iii. Paint keeps air and water away from the iron. "
            "iv. Hence, iron gates are painted.")


def test_the_points_of_a_model_answer():
    points = ap.key_points(RUST_KEY, RUST_Q)
    assert len(points) == 3 and points[1] == "Rust makes the iron weak"       # the last line only says the question again
    assert ap.key_points("Crops with a foreign gene. e.g. i) BT cotton ii) golden rice") == ["Crops with a foreign gene", "BT cotton", "golden rice"]
    assert ap.key_points("Metals | Non-metals | shiny | dull | ") == ["Metals", "Non-metals", "shiny", "dull"]


@pytest.mark.parametrize("piece, low, high, point", [
    ("Paint does let air and water reach the iron", 0.6, 1.0, 2),
    ("It gets weak because of the rust", 0.9, 1.0, 1),
    ("iron reacts with oxigen and watter to form rust", 0.6, 1.0, 0),          # the OCR's spelling
    ("Painted gates look beautiful", 0.0, 0.0, -1),
    ("Rust does not make the iron weak", 0.0, 0.3, None),                      # the opposite
])
def test_how_far_a_piece_says_a_point_of_the_model_answer(piece, low, high, point):
    score, which = ap.agreement(piece, ap.key_points(RUST_KEY, RUST_Q), RUST_Q)
    assert low <= score <= high, score
    assert point is None or which == point


ROWS = "Solids | Gases | They keep their shape. | They have no shape of their own. | 5 cm stay 5 cm | 5 cm can be 50 cm"
ROWS_Q = "State the difference between solids and gases."


def test_a_table_row_is_compared_with_a_row_side_by_side():
    points = ap.key_points(ROWS, ROWS_Q)
    right, _ = ap.agreement("i) Shape is kept | They have no shape", points, ROWS_Q)
    turned, _ = ap.agreement("i) They have no shape | Shape is kept", points, ROWS_Q)
    assert right >= 0.5 and turned == 0
    with_first_column, _ = ap.agreement("Shape | Shape is kept | They have no shape", points, ROWS_Q)
    assert with_first_column >= 0.5
    table = ap.key_points("Frog | Amphibian | Snake | Reptile")
    assert ap.agreement("Frog | Amphibian", table)[0] == 1 and ap.agreement("Frog | Reptile", table)[0] <= 0.5
    assert ap.agreement(" | ", table) == (0.0, -1)


def test_other_numbers_are_another_statement():
    points = ["38 molecules are made"]
    assert ap.agreement("2. They make 38 molecules", points)[0] == 1
    assert ap.agreement("They make 2 molecules", points)[0] == 0


def test_words_of_the_question_say_nothing():
    assert ap.repeats_question("Hence, iron gates are painted.", RUST_Q)
    assert ap.agreement("Hence, iron gates are painted.", ap.key_points(RUST_KEY, RUST_Q), RUST_Q)[0] == 0
    # … but the answer can be one of them when the question offers it.
    odd = "Find the odd one out: rose, lily, potato, jasmine."
    assert not ap.repeats_question("potato", odd)
    assert ap.agreement("potato", ap.key_points("Potato", odd), odd)[0] == 1
    assert ap.agreement("rose", ap.key_points("Potato", odd), odd)[0] == 0
    assert not ap.repeats_question("A whale is a mammal", "Is a whale a fish or a mammal?")


@pytest.mark.parametrize("a, b, same", [
    ("aerobic", "anaerobic", False), ("vertebrate", "invertebrate", False), ("organ", "organism", False), ("solid", "liquid", False),
    ("mammal", "mammalia", True), ("chlorophyll", "chlorophyl", True), ("appendix", "apendix", True), ("12", "13", False),
    # Forms of one word.
    ("leg", "legs", True), ("mammal", "mammals", True), ("gas", "gases", True), ("body", "bodies", True), ("fungus", "fungi", True), ("digest", "digestion", True),
    ("produce", "production", True), ("absorb", "absorption", True), ("expand", "expansion", True), ("oxidise", "oxidation", True), ("dig", "digging", True),
    # Other vowels, two letters the wrong way round; another word that is as near.
    ("mammary", "memmery", True), ("cnidaria", "cindaria", True), ("mammal", "mammary", False), ("fission", "fusion", False), ("cellulose", "cellulase", False),
    ("carbon", "carbonate", False), ("plant", "planet", False), ("solute", "solution", False), ("organ", "organic", False),
])
def test_near_spellings_are_the_same_word_but_opposites_are_not(a, b, same):
    assert ap._same_word(a, b) is same


@pytest.mark.parametrize("key, answer, turned", [
    ("Aerobic respiration takes place with oxygen and gives more energy.", "Anaerobic respiration takes place with oxygen and gives more energy.", True),
    ("Aerobic respiration takes place with oxygen and gives more energy.", "Aerobic respiration takes place without oxygen and gives more energy.", True),
    ("Aerobic respiration takes place with oxygen and gives more energy.", "Aerobic respiration takes place with oxygen and gives less energy.", True),
    ("Energy can not be created and can not be destroyed.", "Energy can be created and can be destroyed.", True),
    ("पौधे ऑक्सीजन देते हैं और हवा साफ करते हैं।", "पौधे ऑक्सीजन नहीं देते हैं और हवा साफ करते हैं।", True),
    ("Aerobic respiration takes place with oxygen and gives more energy.", "2) Aerobic respiraton takes place with the oxygen & gives more enrgy", False),
    ("Plants give oxygen in the day.", "The plants give oxygen in day", False),
])
def test_one_other_word_can_turn_an_answer_round(key, answer, turned):
    assert ap.turned_round(answer, key) is turned


def test_a_long_statement_says_a_point_when_a_part_of_it_does():
    question = "Why is wind power called eco-friendly?"
    points = ap.key_points("i) Wind never ends, it blows again and again. ii) It makes no smoke and no poison gas.", question)
    part = "makes no smoke or poison gas"
    fit, point = ap.agreement(f"The big wheel turns on the hill all day and it {part}, hence it is ecofriendly.", points, question)
    assert point == 1 and 0.6 <= fit < ap.agreement(f"It {part}", points, question)[0]
    # Not when the rest turns the model answer round.
    points = ap.key_points("i) Aerobic respiration needs oxygen. ii) It gives much energy and water.")
    assert ap.agreement("Aerobic respiration takes place without oxygen, it gives much energy and water", points)[0] == 0
    # "betn" and "ecofriendly" are words of the question as well.
    assert ap.repeats_question("Hence wind power is called ecofriendly", question)
    assert ap.repeats_question("It is the link betn iron and rust", "What is the link between iron and rust?")


def test_a_comparison_the_other_way_round_is_no_agreement():
    points = ["Steel is stronger than iron"]
    assert ap.agreement("Steel is much stronger than iron", points)[0] == 1
    assert ap.agreement("Iron is weaker than steel", points)[0] >= 0.6          # says the same
    for wrong in ("Iron is stronger than steel", "Steel is weaker than iron"):
        assert ap.agreement(wrong, points)[0] == 0


def test_a_comparison_is_turned_round_also_when_only_one_text_says_than_what():
    points = ["Steel is stronger than iron"]
    assert ap.agreement("Iron is stronger", points)[0] == 0 and ap.agreement("Steel is stronger", points)[0] == 1
    assert ap.agreement("The villagers had better boats than the traders", ["The traders had better boats"])[0] == 0
    assert ap._contradicts("Light is faster than sound so we see it first", "We hear the sound later") is False


@pytest.mark.parametrize("piece, point", [
    ("The pressure increases with depth", "The pressure decreases with depth"), ("The metal expanded", "Metals contract"), ("Make the road rough", "Make the road smooth"),
    ("It gives a large amount of energy", "It gives less energy"), ("Veins carry clean blood", "Arteries carry clean blood"), ("The dry cloth", "The wet cloth"),
])
def test_opposites_in_any_form_do_not_agree(piece, point):
    assert ap.agreement(piece, [point])[0] == 0 and ap.agreement(point, [piece])[0] == 0


@pytest.mark.parametrize("piece, point, turned", [
    ("humid air", "dry air", True), ("The river level falls", "The river level rises after the rain", True), ("It has a colour and a smell", "It has no colour and no smell", True),
    ("More heat is lost", "It loses less heat", True), ("Hunting of animals", "Stop hunting of animals", True), ("Iron rusts in dry air", "Iron rusts in wet air", True),
    ("dry air", "dry air", False), ("Iron does not rust in dry air", "Iron rusts in wet air", False), ("Do not hunt animals", "Stop hunting animals", False),
    ("Milk", "Fresh milk does not smell", False), ("The river level falls in summer", "The river level rises after the rain", False),
])
def test_a_point_turned_into_its_opposite(piece, point, turned):
    assert ap.turns_a_point(piece, ["The sun is hot", point]) is turned


def test_something_to_do_is_not_cut_like_a_list_of_names():
    assert ap.answer_pieces("keep the rivers and forests clean") == ["keep the rivers and forests clean"]
    assert ap.answer_pieces("respect our flag and anthem") == ["respect our flag and anthem"]
    assert ap.answer_pieces("save water, plant trees, reuse bags") == ["save water", "plant trees", "reuse bags"]
    assert ap.answer_pieces("ear muscles and wisdom teeth") == ["ear muscles", "wisdom teeth"]


def test_what_a_question_compares_ends_before_what_it_adds():
    sides = ap.Sides("Explain the difference between rain and snow with one example of a place.", "Rain is water; it is not cold. Snow is ice; it is cold.")
    assert sides.names == [["rain"], ["snow"]] and sides.mixed_up("Rain is ice but snow is water") and not sides.mixed_up("Rain is water but snow is ice")


def test_the_opposite_of_a_point_is_wrong_even_when_the_model_says_right():
    question, key = "Write two things that dry wet clothes faster.", "i) hot sun ii) strong wind iii) dry air"
    found = check(question, key, 2, ["strong wind", "humid air"], Model({"strong wind": 2.0, "humid air": 2.5}))
    assert [j.right for j in found] == [True, False]


def test_words_that_are_no_opposites_here():
    assert ap.agreement("Food is taken in by the small intestine", ["The small intestine takes in more food"])[0] >= 0.6
    assert not ap._contradicts("It gives a large amount of energy", "It gives more energy")
    assert ap.agreement("The pressure increased", ["The pressure increases"])[0] == 1


def test_two_words_that_the_other_text_writes_as_one():
    assert ap.agreement("The rain bow has seven colours", ["A rainbow has seven colours"])[0] == 1
    assert ap.agreement("A rainbow has seven colours", ["The rain bow has seven colours"])[0] == 1
    assert ap.repeats_question("Hence the star fish can grow a new arm", "A starfish can grow a new arm. Give reasons.")


def test_a_heading_on_the_next_line_is_no_wrapped_line():
    assert ap.answer_pieces("frog\nclass : Amphibia") == ["frog", "class : Amphibia"]
    assert ap.answer_pieces("the class\nof the frog") == ["the class of the frog"]


def test_a_heading_with_its_entries_gives_a_point_for_each():
    key = "Causes: cutting trees for wood and paper, forest fires, new roads. Effects: no home for animals, less rain, floods."
    assert ap.key_points(key) == ["cutting trees for wood and paper", "forest fires", "new roads", "no home for animals", "less rain", "floods"]
    whole = "Note: iron rusts in wet air, gold does not, because it is noble"
    assert ap.key_points(whole) == [whole]


METALS_Q = "Give two differences between metals and non-metals."
METALS_KEY = "Metals | Non-metals | They are good conductors of heat. | They are poor conductors of heat. | They are malleable. | They are brittle."


@pytest.mark.parametrize("piece, mixed_up", [
    ("Metals are brittle and non-metals are malleable.", True), ("Metals are bad conductors", True), ("Non metals are good conductors of heat", True),
    ("Metals are good conductors while non-metals are bad conductors", False), ("Non-metals are brittle and they are poor conductors", False),
    ("Metals are heavy", False), ("They are brittle", False),                # not in the model answer; nobody knows which
])
def test_what_belongs_to_the_other_side_of_a_difference(piece, mixed_up):
    assert ap.Sides(METALS_Q, METALS_KEY).mixed_up(piece) is mixed_up
    sentences = "Metals are good conductors of heat while non-metals are poor conductors. Metals are malleable but non-metals are brittle."
    assert ap.Sides(METALS_Q, sentences).mixed_up(piece) is mixed_up


ORGANS_Q = "Write the work of the roots, the stem and the leaves."


@pytest.mark.parametrize("key", [
    "Roots: take up water from the soil. Stem: carries water to all parts. Leaves: make food with sunlight.",
    "The roots take up water from the soil. The stem carries water to all parts. The leaves make food with sunlight."])
def test_one_thing_gets_what_belongs_to_another(key):
    sides = ap.Sides(ORGANS_Q, key, compares=False)
    for wrong in ("The roots make food with sunlight", "Stem takes up water from the soil", "Leaves carry water to all parts"):
        assert sides.mixed_up(wrong)
    for other in ("The roots take up water", "The leaves make food and the roots take up water", "The stem holds the plant", "They make food with sunlight"):
        assert not sides.mixed_up(other)


def test_things_that_the_question_does_not_list_together_are_not_kept_apart():
    sides = ap.Sides("Our skin burns when it is long in the sun.", "The sun sends strong rays. Skin has thin cells that the rays harm.", compares=False)
    assert sides.names == [] and not sides.mixed_up("The sun harms the thin cells")
    when = ap.Sides("Explain why ice floats when solid but not when molten.", "When solid the parts are far from each other. When molten the parts come near.", compares=False)
    assert when.mixed_up("When molten the parts are far from each other") and not when.mixed_up("When solid the parts are far")


def test_sentences_that_say_alike_things_of_two_are_kept_apart():
    """The question does not say that it compares: "Why does a wooden spoon stay cold …?\"."""
    key = "Glass is a hard material that breaks. Rubber is a soft material that bends."
    sides = ap.Sides("Why does a cup fall to pieces but not a ball?", key, compares=False)
    assert sides.mixed_up("Glass is a soft material and rubber is a hard material") and not sides.mixed_up("Glass is hard and rubber is soft")
    assert sides.said("Glass is hard and rubber is soft") == 2 and sides.said("Glass is hard") == 1
    # Near to both; only "the villagers" tells whose it is.
    key = "The mayor is chosen by the villagers of the town. The clerk is chosen by the council of the town."
    sides = ap.Sides("Who works in a town hall?", key, compares=False)
    assert sides.mixed_up("The clerk is chosen by the villagers") and not sides.mixed_up("The mayor is chosen by the villagers")
    assert ap.Sides("Why are iron gates painted?", "Iron rusts in wet air. Paint keeps air and water away from the iron.", compares=False).names == []


def test_the_columns_of_the_students_table_are_read_from_its_heading():
    sides = ap.Sides(METALS_Q, METALS_KEY)
    for heading, mixed_up in (("Metals | Non metals", True), ("Non-metals | Metals", False)):
        table = [heading, "brittle | malleable"]
        assert sides.mixed_up(table[1], sides.columns(table)) is mixed_up
    assert sides.columns(["brittle | malleable"]) == [] and not sides.mixed_up("brittle | malleable")


def test_a_difference_with_changed_sides_is_wrong_even_when_the_model_says_right():
    good, bad = "Metals are good conductors and non-metals are bad ones", "Metals are brittle and non-metals are malleable"
    found = check(METALS_Q, METALS_KEY, 2, [good, bad], Model({good: 1.0, bad: 1.0}))
    assert [j.right for j in found] == [True, False]


def test_a_confused_term_does_not_say_the_point():
    question, points = "What is aerobic respiration?", ["Aerobic respiration takes place in the presence of oxygen"]
    assert ap.agreement("Aerobic respiration needs the presence of oxygen", points, question)[0] > 0.6
    assert ap.agreement("Anaerobic respiration needs the presence of oxygen", points, question)[0] == 0
    # The term of the question itself is no mistake.
    assert ap.agreement("They do anaerobic respiration when oxygen is short", ["Aerobic respiration stops when oxygen is short"],
                        "Why do muscles perform anaerobic respiration?")[0] > 0.5


def test_a_difference_the_wrong_way_round():
    respiration = ap.key_points("Aerobic respiration takes place with oxygen. | Anaerobic respiration takes place without oxygen. | More energy. | Less energy.")
    assert ap.says_opposite("Aerobic respiration takes place without oxygen", respiration)
    assert not ap.says_opposite("Aerobic respiration takes place with oxygen", respiration)
    assert not ap.says_opposite("Anaerobic respiration takes place without oxygen", respiration)


def test_one_piece_names_as_many_entries_of_a_list_as_it_has_words_for():
    steps = ["Protecting the rare birds", "Cleaning the lake", "Project for the care of rare birds"]
    assert ap._items_in("protect rare birds", steps) == [0]                     # two entries say it, the student said it once
    assert ap._items_in("protect rare birds and clean the lake", steps) == [0, 1]


# ── 3. What the model says of each piece ──────────────────────────────────────

class Model:
    """Says of each statement how sure it is that it is right, and which marking line it answers."""

    def __init__(self, sure, lines=None):
        self.sure, self.lines, self.asked = sure, lines or {}, []

    def look(self, text, words, keep=False):
        self.asked.append((text, tuple(words), keep))
        last = text.split("\n")[-1]
        piece = next(p for p in self.sure if p in last)
        if "right" in words:
            sure = self.sure[piece]
            return {"right": (sure[last.rsplit(" ", 1)[1]] if isinstance(sure, dict) else sure), "wrong": 0.0}
        return {w: 0.0 if "C" + w == self.lines.get(piece, "C1") else -5.0 for w in words}


GM_Q = "What are genetically modified crops? Give two examples."
GM_KEY = "Crops that carry a foreign gene for a wanted character are called genetically modified crops. e.g. i) BT cotton ii) golden rice iii) BT brinjal"


def plan(question, key, marks, qtype="short_answer"):
    return mp.build_plan(marks, qtype, question, model_answer=key).text_criteria()


def check(question, key, marks, pieces, model):
    return ap.check_pieces(model.look, pieces, plan(question, key, marks), key, question)


def test_each_piece_is_judged_on_its_own():
    """In one reply for all pieces one "wrong" makes the next ones "wrong" too."""
    model = Model({"The gate is heavy": -3.0, "Rust eats the gate": 2.0})
    judged = check(RUST_Q, RUST_KEY, 2, ["1. The gate is heavy", "2. Rust eats the gate"], model)
    assert [(j.line, j.right) for j in judged] == [("C1", False), ("C1", True)]
    assert [text for text, _, _ in model.asked] == ["[1] 1. The gate is heavy → C1", "[2] 2. Rust eats the gate → C1"]
    assert ap.reply_with(judged) == "[1] 1. The gate is heavy → C1 wrong\n[2] 2. Rust eats the gate → C1 right\n"


def test_the_marking_line_is_asked_in_the_order_of_the_answer():
    pieces = ["Plants that got a new property in the lab", "They grow well", "Seeds that resist insects"]
    model = Model({p: 2.0 for p in pieces}, {"Seeds that resist insects": "C2"})
    judged = check(GM_Q, GM_KEY, 2, pieces, model)
    assert [j.line for j in judged] == ["C1", "C1", "C2"]
    orders = [text for text, words, keep in model.asked if keep]
    assert orders[-1] == ("[1] Plants that got a new property in the lab → C1 right\n[2] They grow well → C1 right\n"
                          "[3] Seeds that resist insects → C")


TWO_Q = "Which metals are used for wires? Why are wires covered with plastic?"
TWO_KEY = "i. Copper and aluminium are used for wires. ii. Plastic does not let the current pass. iii. It keeps people safe from a shock."


@pytest.mark.parametrize("unsure, total", [(0.5, 2.5), (4.0, 1.5)])
def test_a_reason_counts_wherever_it_stands_when_the_model_is_not_sure_of_its_line(unsure, total):
    pieces = ["Copper", "No current can pass there", "Nobody gets hurt"]

    class Unsure(Model):
        def look(self, text, words, keep=False):
            got = super().look(text, words, keep)
            return got if "right" in words or "Copper" in text.split("\n")[-1] else {"1": 0.0, "2": -unsure}

    criteria = plan(TWO_Q, TWO_KEY, 3)
    found = ap.check_pieces(Unsure({p: 2.0 for p in pieces}).look, pieces, criteria, TWO_KEY, TWO_Q)
    assert [j.line for j in found] == ["C1", "C1", "C1"]

    def worth(js):
        return sum(ap.line_marks(c, js, TWO_KEY, TWO_Q)[0] for c in criteria)

    assert worth(found) == 1.5 and worth(ap.settle_lines(found, worth)) == total


def test_a_third_example_is_no_definition():
    pieces = ["BT cotton", "golden rice", "Flavr Savr tomato"]
    model = Model({p: 2.0 for p in pieces}, {p: "C2" for p in pieces})
    found = check(GM_Q, GM_KEY, 2, pieces, model)
    assert [(j.line, j.instead) for j in found] == [("C2", ())] * 3


def test_a_clear_point_of_the_model_answer_has_its_line_from_there():
    model = Model({"BT cotton": 2.0, "golden rice": 2.0})
    judged = check(GM_Q, GM_KEY, 2, ["BT cotton", "golden rice"], model)
    assert [(j.line, j.right) for j in judged] == [("C2", True)] * 2
    assert all(text.endswith(" C2") for text, _, _ in model.asked)              # nothing else is asked


def test_what_the_model_answer_says_counts_with_the_certainty():
    """A piece in the words of the model answer is right although the model is not sure of it; one that
    says something else needs the model."""
    said, other = "Rust makes the iron weak", "The gate is of iron and old"
    judged = check(RUST_Q, RUST_KEY, 2, [said, other], Model({said: -0.9, other: -0.9}))
    assert [j.right for j in judged] == [True, False]
    # … but not when the model is sure that it is wrong.
    judged = check(RUST_Q, RUST_KEY, 2, [said], Model({said: -4.0}))
    assert not judged[0].right


def test_a_doubtful_piece_is_seen_in_the_light_of_the_others():
    unsure = "The gate lasts longer"

    def right(others):
        model = Model({unsure: -0.5, **others})
        return check(RUST_Q, RUST_KEY, 2, [*others, unsure], model)[-1].right

    assert right({"Rust eats the iron": 3.0, "Rain makes rust": 3.0})
    assert not right({"The gate is of wood": -3.0, "Paint is red": -3.0})
    # One that the model is sure of stays as it is.
    good, bad = check(RUST_Q, RUST_KEY, 2, ["Rust eats the iron", "The gate is of wood"], Model({"Rust eats the iron": 3.0, "The gate is of wood": -3.0}))
    assert good.right and not bad.right


def test_a_class_is_no_feature_even_when_the_model_is_not_sure_of_the_line():
    """½ mark for one fact each: a second fact of the same kind does not earn the other ½."""
    question, key = "What is the class of the cat? Write one feature of it.", "Class: Mammalia. Feature: It has whiskers."

    class Unsure(Model):
        def look(self, text, words, keep=False):
            return super().look(text, words, keep) if "right" in words else {"1": 0.0, "2": -0.5}

    criteria = plan(question, key, 1)
    assert [c.marks for c in criteria] == [0.5, 0.5]
    pieces = ["Phylum Chordata", "Order Carnivora"]
    found = ap.check_pieces(Unsure({p: 2.0 for p in pieces}).look, pieces, criteria, key, question)
    assert [(j.line, j.right, j.instead) for j in found] == [("C1", True, ())] * 2


def test_a_feature_counts_when_the_model_puts_it_on_the_line_for_the_class():
    """½ mark for the class and ½ for a feature: a second right statement is the feature, whatever line
    the model said, but a name is no feature and a statement is no class."""
    key = "Tiger - Mammalia. i) It has hair. ii) It feeds its young with milk."
    criteria = plan(ANIMAL_Q, key, 1)

    def total(*pieces, line):
        class Unsure(Model):
            def look(self, text, words, keep=False):
                return super().look(text, words, keep) if "right" in words else {"1": 0.0 if line == "C1" else -0.5, "2": 0.0 if line == "C2" else -0.5}
        found = ap.check_pieces(Unsure({p: 2.0 for p in pieces}).look, pieces, criteria, key, ANIMAL_Q)

        def worth(js):
            return sum(ap.line_marks(c, js, key, ANIMAL_Q)[0] for c in criteria)
        return worth(ap.settle_lines(found, worth))

    assert total("Mammalia", "Runs fast in the jungle at night", line="C1") == 1
    assert total("Mammalia", "Phylum of the tiger: Chordata", line="C1") == 0.5
    assert total("Mammalia", "Chordata", line="C1") == 0.5
    assert total("Runs fast in the jungle", "Lives alone in the jungle", line="C2") == 0.5


def test_a_long_piece_is_cut_short_in_the_reply_only():
    line = ap.reply_line(1, "word " * 200)
    assert len(line) < ap.SHOWN_CHARS + 20 and line.endswith("… →") and "\n" not in ap.reply_line(2, "a\nb")


# ── 4. From right pieces to marks ─────────────────────────────────────────────

def judged(*pieces, line="C1"):
    """(text, right) → pieces as check_pieces returns them for the question and model answer at hand."""
    return [ap.Judged(text, line, right, 1.0 if right else -3.0, 0.0, -1) for text, right in pieces]


def marks(question, key, total, rows, line=0):
    criterion = plan(question, key, total)[line]
    rows = [ap.Judged(j.text, j.line, j.right, j.score, *ap.agreement(j.text, ap.key_points(key, question), question)) for j in rows]
    return ap.line_marks(criterion, rows, key, question)[0]


def test_each_different_right_point_earns_a_mark():
    three = "Why do fish die in dirty rivers? Give any three reasons."
    key = "i) Less oxygen in the water ii) Poison from factories iii) Oil on the water iv) Plastic in the stomach"
    assert marks(three, key, 3, judged(("No oxygen is left", True), ("Factories let poison in", True), ("They sleep", False))) == 2
    # The same reason in other words counts once, and there is no fourth mark.
    assert marks(three, key, 3, judged(("Poison from factories", True), ("factories poison", True))) == 1
    assert marks(three, key, 3, judged(("Less oxygen", True), ("Poison of factories", True), ("Oil on water", True), ("Plastic in stomach", True))) == 3
    assert marks(three, key, 3, judged(("They sleep", False))) == 0


def test_an_explanation_earns_a_mark_for_each_point_as_far_as_the_model_answer_has_points():
    assert marks(RUST_Q, RUST_KEY, 2, judged(("Rust makes the iron weak", True))) == 1
    assert marks(RUST_Q, RUST_KEY, 2, judged(("Rust makes the iron weak", True), ("Paint keeps water away", True))) == 2
    # A model answer of one sentence is one point.
    assert marks("Define rust in chemistry.", "Rust is the brown layer that forms on iron in wet air.", 2, judged(("A brown layer on iron", True))) == 2
    assert marks("Define rust in chemistry.", "Rust is the brown layer that forms on iron in wet air.", 1, judged(("A brown layer on iron", True))) == 1


def test_one_statement_can_say_two_points():
    question, key = "Why does a ship float?", "i) A ship is hollow and has much air inside. ii) So it is lighter than the water it moves away."
    assert marks(question, key, 2, judged(("A ship has much air inside so it is lighter than the water under it", True))) == 2
    assert marks(question, key, 2, judged(("A ship has much air inside", True))) == 1


def test_a_statement_with_its_reason_is_two_points():
    question, key = "Why do we wear a hat in the sun?", "The hat keeps the rays away from the head. The head stays cool."
    assert marks(question, key, 2, judged(("The cloth stops the strong rays so our brain is not heated", True))) == 2
    assert marks(question, key, 2, judged(("The cloth stops the strong rays", True))) == 1
    # The question again is no reason.
    assert marks(question, key, 2, judged(("The cloth stops the strong rays so we wear a hat in the sun", True))) == 1


def test_a_difference_that_names_both_sides_is_whole():
    question, key = "Write two differences between a river and a lake.", "River | Lake | Its water flows. | Its water stands still. | It is long. | It is round."
    both = ("The water of a river flows and the water of a lake stands", True)
    assert marks(question, key, 2, judged(both)) == 1 and marks(question, key, 2, judged(("The water of a river flows", True))) == 0.5


def test_one_statement_about_two_things_counts_for_both():
    question, key = "Why does a cup break but not a ball?", "Glass is a hard material that breaks. Rubber is a soft material that bends."
    assert marks(question, key, 2, judged(("The glass falls to pieces but rubber goes back to its shape", True))) == 2
    assert marks(question, key, 2, judged(("The glass falls to pieces", True))) == 1


def test_each_entry_of_a_headed_list_counts():
    question, key = "Write two advantages of a bicycle.", "Advantages: cheap, needs no fuel, keeps us fit, easy to park."
    assert marks(question, key, 2, judged(("Advantages: it is cheap and easy to park", True))) == 2
    assert marks(question, key, 2, judged(("It is cheap", True))) == 1


def test_a_long_answer_needs_more_than_two_right_statements():
    question = "Describe the causes and effects of floods."
    key = "Causes: heavy rain, broken dams, blocked rivers, melting snow. Effects: loss of homes, spoiled crops, diseases, broken roads."
    two = judged(("It rains very heavily", True), ("People lose their homes", True))
    assert marks(question, key, 5, two) == 2
    # … also when the model answer itself is short.
    assert marks("Describe floods.", "Water covers the land. It comes from heavy rain.", 5, two) == 4


def test_what_was_missing_is_read_from_the_model_answer():
    pieces = ["A crop with a foreign gene for a wanted character", "BT cotton"]
    rows = check(GM_Q, GM_KEY, 2, pieces, Model({p: 2.0 for p in pieces}))
    assert ap.missing_points(rows, ["C2"], plan(GM_Q, GM_KEY, 2), GM_KEY, GM_Q) == ["golden rice", "BT brinjal"]
    assert ap.missing_points([], ["C1"], plan(GM_Q, GM_KEY, 2), GM_KEY, GM_Q) == [
        "Crops that carry a foreign gene for a wanted character are called genetically modified crops"]
