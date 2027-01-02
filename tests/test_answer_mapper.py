"""Every line of a sheet to the part it answers (answer_mapper.py). Invented paper and answers only."""
import itertools
import random
import re

import pytest

import answer_mapper as am
import paper_structure as ps
import pipeline6 as p


def q(text, key, kind="short_answer", **more):
    answer = {"correctOption": key} if isinstance(key, int) else {"text": key}
    return dict(text=text, type=kind, marks=1, answer=answer, **more)


def group(*parts, numbering="alpha", take=None, **more):
    return dict(type="group", text="", parts=list(parts), numbering=numbering, attemptAny=take, **more)


PAPER = {"questions": [
    group(group(q("The gas we need for burning is", 1, "mcq", options=["Helium", "Oxygen", "Neon", "Argon"]),
                q("The largest planet is", 0, "mcq", options=["Jupiter", "Mars", "Venus", "Earth"]),
                q("Sound cannot travel through", 2, "mcq", options=["Water", "Steel", "Vacuum", "Air"]), numbering="numeric"),
          q("Name the process by which plants make their food.", "Photosynthesis", "very_short_answer"),
          q("Name the instrument that measures temperature.", "Thermometer", "very_short_answer"), numbering="upper"),
    group(group(q("Why do we sweat in summer?", "Evaporation of sweat cools the body."),
                q("How do earthworms help farmers?", "They loosen the soil and make it fertile."),
                q("Why are roads banked on curves?", "Banking gives the centripetal force."), numbering="numeric", take=2),
          group(q("Compare renewable and exhaustible resources.", "Wind can be used again; coal gets finished."),
                q("Describe how a magnet is made by stroking.", "Rub a bar magnet along an iron strip in one direction."),
                q("Explain the water cycle.", "Water evaporates, forms clouds and falls as rain."), numbering="numeric"), numbering="upper"),
    group(group(q("What is a volcano?", "An opening in the crust through which lava comes out."),
                q("Name two volcanoes.", "Etna, Fujiyama"),
                q("Why is volcanic soil good for crops?", "Lava and ash add minerals to it."), numbering="alpha"),
          q("Write three uses of glass.", "Windows, bottles, lenses."),
          q("Explain how vaccines protect us.", "They train the body to make antibodies."), numbering="numeric"),
    dict(q("Explain the causes of floods.", "Heavy rain, broken dams, cutting of forests.", "long_answer"),
         **{"or": q("Explain the effects of earthquakes.", "Buildings fall, landslides, tsunamis.", "long_answer")}),
]}
SAID = {
    "Q.1.a.1": "(b) Oxygen", "Q.1.a.2": "(a) Jupiter", "Q.1.a.3": "(c) Vacuum",
    "Q.1.b": "Photosynthesis is the process", "Q.1.c": "Thermometer measures it",
    "Q.2.a.1": "We sweat because evaporation of the sweat gives cooling to body",
    "Q.2.a.2": "Earthworms dig the soil so it becomes loose and fertile for farmers",
    "Q.2.b.1": "Renewable like wind can be used again and again but coal is exhaustible and will finish",
    "Q.2.b.2": "We rub the magnet on the iron strip many times in same direction",
    "Q.2.b.3": "Sun heats the water, it evaporates and becomes clouds. Then rain falls.",
    "Q.3.1.a": "Volcano is a opening from which hot lava comes out of the crust",
    "Q.3.1.b": "Etna and Fujiyama", "Q.3.1.c": "Because ash gives minerals to the soil and crops grow better",
    "Q.3.2": "Glass is used for windows, for bottles and to make lenses",
    "Q.3.3": "Vaccines make our body produce antibodies so the disease does not attack us",
    "Q.4": "Floods come when it rains heavily and dams break. Forests are cut so water is not stopped.",
}
PRINT = "Q. No.\nDo not write your name or seat no. below this line\n"


def paper():
    return ps.parse_paper(PAPER)


def answers(text, use_key=True, roots=None):
    """{part: text} of a sheet."""
    roots = roots or paper()
    segments = am.map_answers(roots, text, use_key)
    ps.resolve_or_choices(roots, segments, ps.paper_weights(roots))
    return ps.texts_by_node(segments)


def words(text):
    return set(re.findall(r"[^\W_]{4,}", (text or "").lower()))


def assert_placed(got, want):
    for qid, text in want.items():
        assert words(text) <= words(got.get(qid)), (qid, got.get(qid))
        assert len(words(got[qid])) <= len(words(text)) + 2, (qid, got[qid])
    assert not [k for k, t in got.items() if k not in want and t.strip()]


# ── The same answers, labelled the way different students label them ───────────

def signs(qid):
    """"Q.2.b.3" → ["2", "B", "3"], as the paper prints it."""
    number, *parts = qid.split(".")[1:]
    return [number] + [t.upper() if i == 0 and number in "12" else t for i, t in enumerate(parts)]


def sheet(label, said=None, per_page=5):
    out, last = [], []
    for i, (qid, text) in enumerate((said or SAID).items()):
        path = signs(qid)
        if i % per_page == 0:
            out.append(f"--- Page {i // per_page + 1} ---")
        first = next((k for k, (a, b) in enumerate(zip(path, last)) if a != b), 0 if not last else min(len(path), len(last)) - 1)
        out.append(label(path, first) + text)
        last = path
    return "\n".join(out)


def headed(question, sign):
    return lambda path, first: " ".join(([question.format(path[0])] if first == 0 else [])
                                        + [sign.format(t) for t in path[max(1, first):]]) + " "


@pytest.mark.parametrize("label", [
    headed("Q.{}", "{})"), headed("Q.{}", "({})"), headed("Q. No. {}", "({})"), headed("Question No. {}\n", "{}."),
    headed("Ans. to Q. No. {}", "{})"), headed("Ans {}.", "{})"), headed("{})", "{})"), headed("Q.{}", "[{}]"),
    headed("Q-{}", "{}]"), headed("Q.{}", "{} -"), headed("Q.{}", "{} →"), headed("प्रश्न {}", "({})"),
    headed("Q.{}", "<{}>"), headed("Q {}]", "{}&gt;"), headed("Q.{}", "&lt;{}&gt;"),
    lambda path, first: ".".join(path) + " ", lambda path, first: "Q" + "-".join(path) + ") ",
    lambda path, first: "\n".join(([f"Q.{path[0]}"] if first == 0 else []) + [f"{t})" for t in path[max(1, first):]]) + "\n",
], ids=["Q.2 B) 3)", "Q.2 (B) (3)", "Q. No. 2", "Question No. 2", "Ans. to Q. No.", "Ans 2.", "2) B) 3)", "[B] [3]", "B] 3]",
        "B - 3 -", "B → 3 →", "प्रश्न 2", "<B> <3>", "B&gt; 3&gt;", "&lt;B&gt;", "2.B.3", "Q2-B-3)", "own lines"])
def test_every_way_of_writing_the_labels(label):
    assert_placed(answers(sheet(label)), SAID)


# ── Labels in angle brackets: the OCR writes them like HTML ───────────────────

def test_a_tag_before_the_label_in_angle_brackets():
    """"<ii>" comes as "<i> ii>", also inside a list the OCR wrote in HTML."""
    text = ("Q.2 A) 1)\n<i> i> Sweat comes out\n<i> ii> Its evaporation cools us\n2)\n<ul>\n<li>&lt;i&gt;i&gt; Earthworms dig</li>\n"
            "<li>&lt;i&gt;ii&gt; The soil becomes fertile</li>\n</ul>")
    got = answers(text)
    assert re.sub(r"\s+", " ", got["Q.2.a.1"]) == "i) Sweat comes out ii) Its evaporation cools us"
    assert re.sub(r"\s+", " ", got["Q.2.a.2"]) == "i) Earthworms dig ii) The soil becomes fertile"


@pytest.mark.parametrize("text", [
    "<b>Photosynthesis</b> is the process\n<i>Hydra</i> lives in water\n<b>Note</b>",          # closed: bold, italics
    "<b> makes the text bold\n<i> makes it slanted\n<u> draws a line under it",                 # tags in an answer about HTML
    "x> 5 is one condition",                                                                    # no second label goes on with it
    "A -> B\nB -> C", "x < 5 and y > 2", "if a <b> c then stop",
])
def test_no_label_is_made_of_tags_and_signs(text):
    assert ps._angle_labels(text) == text


def test_the_labels_of_the_choice_questions_read_one_too_high():
    """The OCR counted a stroke more in every Roman numeral: the options say where the answers belong, and the one
    in between that no option fits follows the count."""
    paper = ps.parse_paper({"questions": [group(group(
        q("The gas we need for burning is", 1, "mcq", options=["Helium", "Oxygen", "Neon", "Argon"]),
        q("The largest planet is", 0, "mcq", options=["Jupiter", "Mars", "Venus", "Earth"]),
        q("Sound cannot travel through", 2, "mcq", options=["Water", "Steel", "Vacuum", "Air"]),
        q("The capital of Norway is", 3, "mcq", options=["Bergen", "Tromso", "Narvik", "Oslo"]),
        q("A cube has this many faces", 1, "mcq", options=["Four", "Six", "Eight", "Twelve"]), numbering="numeric"),
        q("Name the instrument that measures temperature.", "Thermometer", "very_short_answer"), numbering="upper")]})
    got = answers("Q.1\n[A]\n<i>ii> (b) Oxygen\n<i>iii> (a) Jupiter\n<i>iiii> (c) Vacuum\n<i>v> (d) Osbo town\n<i>vi> (b) Six\n[B]\nThermometer",
                  roots=paper)
    assert [ps.read_option_choice(leaf, got.get(leaf.id, "")) for leaf in ps.leaves(paper)[:5]] == [1, 0, 2, 3, 1]


# ── The cover of the answer book ──────────────────────────────────────────────

COVER = ("Asha Patil\nHolocraft Sticker\nCentre No.:\nकेंद्र क्रमांक\nPaste the Barcode Sticker here\nSeat No.:\n(in Figure)\n(in Words)\n"
         "Candidate's\nSignature\nSupervisor's\nSignature\n1. Take the bar code sticker from the supervisor.\n"
         "2. Write nothing on the bar code.\nSubject/\nScience\nMain\n"
         "Answer Book\nNo. of supplements\n1\n+\n=\nSpecific remarks of Centre conductor regarding\nmal")


def test_the_cover_is_no_answer():
    """Also when the OCR breaks "Main Answer Book" over two lines, or stops before it."""
    for cover in (COVER, COVER[:COVER.index("Main\n")]):
        text = f"--- Page 1 ---\n{cover}\n" + sheet(headed("Q.{}", "{})")).replace("--- Page 1 ---", "--- Page 2 ---", 1)
        assert_placed(answers(text), SAID)
        assert "Sticker" not in ps.clean_answer_sheet(text) and "remarks" not in ps.clean_answer_sheet(text)


def test_answers_under_the_print_of_the_cover_are_kept():
    text = f"--- Page 1 ---\n{COVER}\nQ.1 A) 1) (b) Oxygen\n2) (a) Jupiter\n--- Page 2 ---\n3) (c) Vacuum"
    assert answers(text) == {"Q.1.a.1": "(b) Oxygen", "Q.1.a.2": "(a) Jupiter", "Q.1.a.3": "(c) Vacuum"}


def test_a_first_page_with_answers_is_no_cover():
    """A printed box with a few of the words of a cover, and "Q.1" above the last of them."""
    text = "--- Page 1 ---\nSeat No. 12\nQ.1 B) Photosynthesis\nCentre No. 4\nSupervisor's Signature\nBarcode\n--- Page 2 ---\nC) Thermometer"
    assert "Photosynthesis" in ps.clean_answer_sheet(text)
    assert words(answers(text)["Q.1.b"]) >= {"photosynthesis"}


# ── Labels misread, missing, on a lost page ───────────────────────────────────

def test_an_unreadable_question_number_does_not_lose_the_rest():
    text = sheet(headed("Q.{}", "{})")).replace("Q.2 A) 1)", "Q\nA) 1)").replace("Q.3 1) a)", "Q\n1) a)")
    assert_placed(answers(text), SAID)


def test_the_same_letter_twice_is_the_next_part():
    """"a)", "b)", "a)": the last one is (c), misread."""
    got = answers(sheet(headed("Q.{}", "{})")).replace("c) Because ash", "a) Because ash"))
    assert_placed(got, SAID)


def test_a_misread_heading_on_a_line_of_its_own():
    """"B)" read as "6)": the "1)", "2)", "3)" under it are the parts of (B)."""
    said = {k: SAID[k] for k in ("Q.2.b.1", "Q.2.b.2", "Q.2.b.3")}
    assert_placed(answers("Q.2\n6)\n" + "\n".join(f"{i})\n{text}" for i, text in enumerate(said.values(), 1))), said)


def test_a_label_that_was_not_read():
    """"B) 1) …", a line without a label, "3) …": that line is the answer to 2)."""
    said = {k: SAID[k] for k in ("Q.2.a.2", "Q.2.b.1", "Q.2.b.2", "Q.2.b.3")}
    one, two, three, four = said.values()
    assert_placed(answers(f"Q.2\nA)\n2) {one}\nB)\n1) {two}\n{three}\n3) {four}"), said)


def test_the_page_with_the_heading_is_lost():
    """The answers after a lost page belong to the next question, also when only "a)" and "2)" are left."""
    said = {k: v for k, v in SAID.items() if k not in ("Q.2.b.2", "Q.2.b.3")}
    text = sheet(headed("Q.{}", "{})"), said, per_page=20).replace("Q.3 1) a)", "--- Page 2 ---\n--- Page 3 ---\na)")
    assert_placed(answers(text), said)


def test_a_label_before_a_lost_page_is_not_called_left_blank():
    text = "--- Page 1 ---\nQ.3 1) a) Lava comes out of a volcano\nb)\n--- Page 2 ---\n{}\n--- Page 3 ---\nQ.4 Floods come when dams break"
    for lost, blank in (("", set()), ("c) Because ash gives minerals to the soil", {"Q.3.1.b"})):
        info = p.structured_answer_blocks(paper(), text.format(lost))[4]
        assert info["blank"] == blank


def test_a_question_answered_out_of_order():
    keys = [k for k in SAID if k.startswith("Q.3")] + [k for k in SAID if not k.startswith("Q.3")]
    assert_placed(answers(sheet(headed("Q.{}", "{})"), {k: SAID[k] for k in keys})), SAID)


# ── Counts that go on ─────────────────────────────────────────────────────────

@pytest.mark.parametrize("options", [("b", "a", "c"), ("(b) Oxygen", "(a) Jupiter", "(c) Vacuum"), ("Oxygen", "Jupiter", "Vacuum")])
@pytest.mark.parametrize("b, c", [("Photosynthesis", "Thermometer"), ("Respiration", "Barometer")], ids=["right", "wrong"])
def test_one_count_over_all_the_parts(options, b, c):
    """"A) 1) 2) 3)", then "4)" and "5)" for (B) and (C), whether their answers are right or wrong."""
    text = "Q.1 A)\n" + "\n".join(f"{i}) {said}" for i, said in enumerate((*options, b, c), 1))
    got = answers(text)
    assert [got[k] for k in ("Q.1.a.1", "Q.1.a.2", "Q.1.a.3", "Q.1.b", "Q.1.c")] == [*options, b, c]


def test_a_long_list_in_one_answer_is_no_count_over_the_parts():
    said = {"Q.3.1.a": SAID["Q.3.1.a"], "Q.3.2": "1) Windows of the house\n2) Bottles for water\n3) Lenses of spectacles\n4) Bowls\n5) Bangles",
            "Q.3.3": SAID["Q.3.3"], "Q.4": SAID["Q.4"]}
    assert_placed(answers(sheet(headed("Q.{}", "{})"), said)), said)


@pytest.mark.parametrize("b", ["i) Etna\nii) Fujiyama", "i) Vesuvius\nii) Krakatoa"], ids=["right", "wrong"])
def test_the_next_letter_after_a_list_is_the_next_part(b):
    """"c)" goes on with "b)", over the points i) and ii) of (b)."""
    got = answers(f"Q.3 1)\na) A mountain\nb) {b}\nc) It is dark in colour")
    assert got == {"Q.3.1.a": "A mountain", "Q.3.1.b": b, "Q.3.1.c": "It is dark in colour"}


def test_question_1_written_again_after_question_3_is_its_first_part():
    said = {k: SAID[k] for k in ("Q.1.b", "Q.1.c", "Q.2.a.1", "Q.3.1.a", "Q.3.1.b", "Q.3.2", "Q.4")}
    text = sheet(headed("Q.{}", "{})"), said).replace("Q.3 1) a)", "Q.3 (Any 2)\nQ.1 a)").replace("2) Glass", "Q.2 Glass")
    assert_placed(answers(text), said)


def test_the_two_columns_of_a_table():
    """Both columns number their points: "1) … 1) … 2) … 2) …" are not the parts 1 and 2."""
    said = {"Q.2.b.1": "Renewable resources\nExhaustible resources\n1) Used again and again\n1) Finished one day\n2) Wind and sun\n2) Petrol, coal",
            "Q.2.b.2": SAID["Q.2.b.2"], "Q.2.b.3": SAID["Q.2.b.3"]}
    assert_placed(answers(sheet(headed("Q.{}", "{})"), said)), said)


def test_headings_on_lines_of_their_own():
    got = answers("Q.3\n1.\na) Something hot comes out\nb) Two of them\n2.\nIn many places\n3.\nThey help us")
    assert got == {"Q.3.1.a": "Something hot comes out", "Q.3.1.b": "Two of them", "Q.3.2": "In many places", "Q.3.3": "They help us"}


def simple_paper(*groups):
    """Questions 1–4 without parts, then questions with parts."""
    return ps.parse_paper({"questions": [dict(node, number=i) for i, node in enumerate((
        q("Which vitamin helps blood to clot?", "K", "very_short_answer"), q("How many chromosomes has a human cell?", "46", "very_short_answer"),
        q("The unit of force is", 0, "mcq", options=["newton", "joule", "watt", "volt"]), q("Name the gas we breathe in.", "Oxygen", "very_short_answer"),
        *groups), 1)]})


@pytest.mark.parametrize("text", ["1)\nK\n2)\n46\n3)\na\n4) nitrogen", "Q1 K\nQ2 46\nQ3 a\nQ4 nitrogen", "1. K\n2. 46\n3. a\n4. nitrogen"])
def test_a_paper_with_question_numbers_only(text):
    assert answers(text, roots=simple_paper()) == {"Q.1": "K", "Q.2": "46", "Q.3": "a", "Q.4": "nitrogen"}


def test_plain_numbers_beside_labels_with_the_question_in_them():
    """Who writes "5.a" does not write "Q." for a question: "1)", "2)" are questions, not points."""
    roots = simple_paper(group(q("Find the mean of the marks.", "25"), q("Find the median class.", "20-30")),
                         group(q("Find the height of the tower.", "17 m"), q("Find the length of the wire.", "34 m")))
    got = answers("1)\nD\n2)\n23\n3)\n(b)\n4)\nnitrogen\n5.a = 1250/50\n5.b 20 - 30\n6.a h = 17\n6.b l = 34", roots=roots)
    assert {k: got.get(k) for k in ("Q.1", "Q.2", "Q.3", "Q.4")} == {"Q.1": "D", "Q.2": "23", "Q.3": "(b)", "Q.4": "nitrogen"}


def test_the_options_chosen_are_no_count():
    """"Ans 6. (c)" after "Ans 2. (b)": the letters are options, and 6 stays 6."""
    colours = ps.parse_paper({"questions": [dict(q(f"The {w} colour is", 1, "mcq", options=["red", "blue", "green", "white"]), number=i)
                                            for i, w in enumerate(("first", "second", "third", "fourth", "fifth", "sixth"), 1)]})
    got = answers("Ans 1. (a)\nAns 2. (b)\nAns 6. (c)\nAns 4. (d)", roots=colours)
    assert got == {"Q.1": "(a)", "Q.2": "(b)", "Q.6": "(c)", "Q.4": "(d)"}


@pytest.mark.parametrize("line, labels", [
    ("1 a. text", [("num", 1), ("letter", 1)]), ("b i) Wisdom teeth", [("letter", 2), ("roman", 1)]), ("A → ?", [("letter", 1)]),
    ("P - arm of a chromosome", []), ("q-arm", []), ("Q. No. 2 (B) 3) text", [("num", 2), ("letter", 2), ("num", 3)]),
])
def test_the_labels_a_line_starts_with(line, labels):
    assert [(label.kind, label.value) for label in am.read_labels(line)[0]] == labels


# ── The student's own lists and one-letter answers ────────────────────────────

@pytest.mark.parametrize("points", ["1) {}\n2) {}\n3) {}", "i) {}\nii) {}\niii) {}", "① {}\n② {}\n③ {}", "a) {}\nb) {}\nc) {}"])
def test_points_inside_an_answer_stay_together(points):
    said = dict(SAID, **{"Q.3.2": points.format("It is used in windows", "Bottles are made from it", "Lenses of spectacles")})
    assert_placed(answers(sheet(headed("Q.{}", "{})"), said)), said)


def test_a_list_under_a_question_with_an_or_is_one_answer():
    said = dict(SAID, **{"Q.4": "The causes are\n(i) Heavy rain for many days\n(ii) Dams break\n(iii) Forests are cut"})
    assert_placed(answers(sheet(headed("Q.{}", "{})"), said)), said)


def test_only_the_letter_of_the_option():
    said = dict(SAID, **{"Q.1.a.1": "b", "Q.1.a.2": "a", "Q.1.a.3": "c"})
    got = answers(sheet(headed("Q.{}", "{})"), said))
    assert [got[k].strip("()] ") for k in ("Q.1.a.1", "Q.1.a.2", "Q.1.a.3")] == ["b", "a", "c"]


@pytest.mark.parametrize("answer", ["K", "42", "No.", "2. No."])
def test_a_short_answer_is_not_taken_for_a_label_or_print(answer):
    roots = ps.parse_paper({"questions": [dict(q("Symbol of potassium", "K"), number=1), dict(q("Is it a metal?", "Yes"), number=2),
                                          dict(q("Its uses", "Fertilisers"), number=3)]})
    text = f"Q.1 Potassium metal\nQ.2\n{answer}\nQ.3 In fertilisers" if answer != "2. No." else "1. Potassium\n2. No.\n3. In fertilisers"
    assert answer.split()[-1] in answers(text, roots=roots)["Q.2"]


# ── Fairness: where an answer goes never depends on whether it is right ───────

def test_a_wrong_answer_stays_under_its_label():
    """Under "b)" the student wrote what the model answer of (c) says: it is a wrong answer to (b)."""
    said = dict(SAID, **{"Q.3.1.b": "Lava and ash add minerals", "Q.3.1.c": "I do not know this one"})
    assert_placed(answers(sheet(headed("Q.{}", "{})"), said)), said)


LAWS = {"zeroth": "Two objects in balance with a third are in balance with each other",
        "first": "Without a push a body stays at rest or keeps moving in a straight line",
        "second": "Force equals mass times acceleration and points along the change of momentum",
        "third": "Every action has an equal reaction on the other partner"}


@pytest.mark.parametrize("numbering", ["numeric", "alpha"])
@pytest.mark.parametrize("label", [headed("Q.{}", "{})"), headed("{})", "{})"),
                                   lambda path, first: "\n".join(([f"Q.{path[0]}"] if first == 0 else []) + [f"{path[1]})"]) + "\n"],
                         ids=["Q.1 a)", "1) a)", "own lines"])
def test_two_answers_swapped_by_the_student_stay_swapped(label, numbering):
    """The model answer of (b) under "a)" and the reverse, word for word, in one piece or in points: two wrong
    answers. Putting them right would give marks the student did not earn."""
    parts = [q(f"State the {name} law.", key) for name, key in LAWS.items()]
    paper = {"questions": [group(*parts, numbering=numbering), group(*(q(f"Draw the {c} one.", c) for c in ("red", "blue")), numbering="numeric")]}
    ids = [leaf.id for leaf in ps.leaves(ps.parse_paper(paper))][:4]
    for i, j in itertools.combinations(range(4), 2):
        for points in (False, True):
            said = list(LAWS.values())
            said[i], said[j] = said[j], said[i]
            if points:
                said = [re.sub(r"^((?:\S+ ){5})", r"i) \1\nii) ", text) for text in said]
            got = answers(sheet(label, dict(zip(ids, said))), roots=ps.parse_paper(paper))
            assert [words(got.get(k)) for k in ids] == [words(text) for text in said], (i, j, points)


PLANETS = {"Venus": "Thick clouds keep heat inside, acid rain falls, it spins backwards and shines brightly before sunrise",
           "Mercury": "It has no air, a very short year, many deep craters and great heat by day with cold nights",
           "Jupiter": "Mostly gas with a giant red storm, strong magnetic field, dozens of moons and stripes made by fast winds",
           "Saturn": "Wide rings of ice and rock circle around, so light it would float on water, hexagon cloud above the pole",
           "Neptune": "Farthest from sunlight, methane gives blue colour, supersonic winds blow, discovered by calculation"}


@pytest.mark.parametrize("label", [headed("Q.{}", "{})"), headed("{})", "{})")], ids=["Q.1 2) a)", "1) 2) a)"])
def test_a_letter_in_its_place_is_not_taken_for_a_misread_one(label):
    """"e)" can be a misread "c)", but not after "d)": the answer to (c) under it stays a wrong answer to (e)."""
    paper = {"questions": [group(q("Name a metal.", "Iron"), group(*(q(f"Describe {n}.", key) for n, key in PLANETS.items())), numbering="numeric"),
                           q("Draw a cell.", "cell")]}
    said = dict(zip(["Q.1.1"] + [f"Q.1.2.{c}" for c in "abcde"], ["Iron"] + list(PLANETS.values())))
    said["Q.1.2.c"], said["Q.1.2.e"] = said["Q.1.2.e"], said["Q.1.2.c"]
    got = answers(sheet(label, said), roots=ps.parse_paper(paper))
    assert {k: words(got.get(k)) for k in said} == {k: words(text) for k, text in said.items()}


def test_another_numbering_in_each_question():
    """The student writes "1)" for the parts of question 1 and "i)" for those of question 2: there "i)" is the
    name of a part, and where "B)" was read as "6)" the model answers may tell which."""
    got = answers("Q.1 A) 1) (b) Oxygen\n2) (a) Jupiter\n3) (c) Vacuum\nB) Photosynthesis is the process\nC) Thermometer measures it\n"
                  "Q.2 A) i) Evaporation of sweat cools the body\nii) They loosen the soil and make it fertile\n"
                  "6) i) Wind can be used again, coal gets finished\nii) Rub a bar magnet along an iron strip in one direction")
    assert "loosen the soil" in got["Q.2.a.2"] and "coal gets finished" in got["Q.2.b.1"] and "bar magnet" in got["Q.2.b.2"]


@pytest.mark.parametrize("sign", ["8)", "6)"])
def test_a_misread_letter_after_a_label_left_at_the_end_of_a_page(sign):
    """"3)" with nothing after it, and on the next page "B)" read as "8)": that is no part of 3."""
    got = answers("Q.2\nA)\n1)\nWe sweat because evaporation gives cooling\n2)\nEarthworms make the soil loose\n3)\n--- Page 2 ---\n"
                  f"{sign}\ni) Wind can be used again\nii) coal gets finished\n2)\nWe rub the magnet on the iron strip in same direction\n"
                  "3)\nSun heats the water, it evaporates and becomes clouds")
    assert "coal gets finished" in got["Q.2.b.1"] and not got.get("Q.2.a.3") and "iron strip" in got["Q.2.b.2"]


@pytest.mark.parametrize("start", ["Q.2 B) 2)", "2)"])
def test_the_rest_of_an_answer_whose_label_was_on_the_lost_page(start):
    """The first line after a lost page has no label. It need not go on with the answer before that page."""
    got = answers(f"--- Page 1 ---\nQ.2 A) 1) Sweat cools the body\n--- Page 2 ---\n--- Page 3 ---\n"
                  f"Wind can be used again; coal gets finished\n{start} We rub the bar magnet along an iron strip")
    assert got == {"Q.2.a.1": "Sweat cools the body", "Q.2.b.1": "Wind can be used again; coal gets finished",
                   "Q.2.b.2": "We rub the bar magnet along an iron strip"}


@pytest.mark.parametrize("sign", ["5)", "10)", "(k)"])
def test_a_label_the_paper_does_not_have(sign):
    """No part of this paper is called "5" or "k": the label was misread, and the words say where the answer belongs."""
    got = answers(f"Q.2 A) 1) Evaporation of sweat cools the body\n{sign} Rub a bar magnet along an iron strip in one direction\n"
                  "3) Water evaporates, forms clouds and falls as rain")
    assert set(got) == {"Q.2.a.1", "Q.2.b.2", "Q.2.b.3"} and "bar magnet" in got["Q.2.b.2"]


def test_points_with_the_same_letters_as_the_parts_of_another_question():
    """"a." to "d." under "3." are the points of answer 3, though questions 1 (1) and 2 (1) have parts with these letters."""
    paper = {"questions": [group(group(q("What is a volcano?", "An opening in the crust"), q("Name two volcanoes.", "Etna, Fujiyama")),
                                 q("Write uses of glass.", "Windows, bottles, lenses"), q("Draw and label a flower.", "Petal, sepal, stamen, pistil"),
                                 numbering="numeric"),
                           group(group(q("What is a comet made of?", "Ice and dust"), q("Which planet is red?", "Mars"),
                                       q("What is a galaxy?", "A system of stars"), q("Why does the moon shine?", "It reflects sunlight")),
                                 q("Name a star.", "Sirius"), numbering="numeric")]}
    points = "a. Petal\nb. Sepal\nc. Stamen\nd. Pistil"
    got = answers(f"Q.1\n3.\n{points}\nQ.2 1. b. Mars", roots=ps.parse_paper(paper))
    assert got == {"Q.1.3": points, "Q.2.1.b": "Mars"}


@pytest.mark.parametrize("start", ["Q.1 1) ", "Q.1\n1) ", "1) 1) ", "Q.1) 1. "])
@pytest.mark.parametrize("said", ["Iron", "Copper is a metal"])
def test_a_one_word_answer_to_part_1_of_question_1(start, said):
    """The label reader takes the "1)" for the question's number written twice, and "Iron" for an answer to all of question 1."""
    paper = {"questions": [group(q("Name a metal.", "Iron"), group(q("Describe Mercury.", PLANETS["Mercury"]), q("Describe Venus.", PLANETS["Venus"])),
                                 numbering="numeric"), q("Draw a cell.", "cell")]}
    got = answers(f"{start}{said}\n2) a) It has no air\nb) Thick clouds keep heat", roots=ps.parse_paper(paper))
    assert got == {"Q.1.1": said, "Q.1.2.a": "It has no air", "Q.1.2.b": "Thick clouds keep heat"}


def test_without_the_model_answers(monkeypatch):
    text = "Q.3 1) a) It is a mountain\nEtna and Fujiyama"
    assert "Etna" in answers(text)["Q.3.1.a"]                              # no label, too little to leave (a)
    seen = []
    monkeypatch.setattr(am, "_key_text", lambda node: seen.append(node) or "")
    answers(text, use_key=False)
    assert not seen
    assert_placed(answers(sheet(headed("Q.{}", "{})")), use_key=False), SAID)


# ── Nothing the student wrote is lost, nothing printed is marked ──────────────

def test_no_word_is_lost_whatever_happens_to_the_labels():
    lines = sheet(headed("Q.{}", "{})")).split("\n")
    for seed in range(25):
        rng = random.Random(seed)
        damaged = [re.sub(r"^\S+ ", rng.choice(["", "4) ", "e) ", "Q ", "Q.7 ", "[2] ", "iv) "]), ln) if rng.random() < 0.5 and "Page" not in ln
                   else ln for ln in lines]
        got = " ".join(s.text for s in am.map_answers(paper(), "\n".join(damaged)))
        assert words("\n".join(ln for ln in damaged if "Page" not in ln)) - words(got) <= words("Question"), seed


def test_print_is_removed_and_the_students_writing_is_kept():
    text = "--- Page 1 ---\n" + PRINT + "Q.1 A)\n1\n→ ?\nb]\n2\n→ ?\n[a] Jupiter\n" + PRINT + "3\n→ ?\nc]"
    got = answers(text)
    assert got == {"Q.1.a.1": "b]", "Q.1.a.2": "[a] Jupiter", "Q.1.a.3": "c]"}


BOX = ("<table><tr><td>Student's Name</td><td>Asha Patil</td></tr><tr><td>Roll No.</td><td>12</td><td>Division</td><td>Tulip</td></tr>\n"
       "<tr><td>Question Number</td><td>1</td><td>2</td><td>3</td><td>4</td><td>Total</td></tr>\n"
       "<tr><td>Obtained Marks</td><td>7</td><td></td><td>3</td><td></td><td></td></tr></table>\n")


def test_the_box_at_the_top_of_a_page_is_no_answer():
    """"1 2 3 4" under "Question Number" are no labels, and the student's name is in no answer."""
    assert_placed(answers(sheet(headed("Q.{}", "{})")).replace("--- Page 1 ---\n", "--- Page 1 ---\n" + BOX)), SAID)


def test_a_table_of_the_students_is_no_box():
    table = "<table><tr><td>Class</td><td>Name</td></tr><tr><td>Mammal</td><td>Horse</td></tr></table>"
    assert {"class", "name", "mammal", "horse"} <= words(answers(f"--- Page 1 ---\nQ.3 2) {table}")["Q.3.2"])


def test_a_printed_arrow_and_any_two_are_no_answer():
    got = answers("Q.2 A) (Any 2)\n1)\n____ ?\nWe sweat to cool the body\n2)\n→ ?\nThey make the soil loose\n(Any two)\nB)\n1)\n?\nWind is renewable")
    assert got == {"Q.2.a.1": "We sweat to cool the body", "Q.2.a.2": "They make the soil loose", "Q.2.b.1": "Wind is renewable"}


def test_a_tag_the_ocr_did_not_finish_is_no_answer():
    assert answers('Q.3 3) Vaccines make antibodies\n<td data-bbox="12 30') == {"Q.3.3": "Vaccines make antibodies"}


def test_the_arrows_of_the_student_are_kept():
    said = r"Vaccine $\rightarrow$ antibodies → no disease"
    assert answers(f"Q.3 3) {said}") == {"Q.3.3": said}


# ── What the pipeline gets ────────────────────────────────────────────────────

def blocks(text):
    found, _, _, _, info = p.structured_answer_blocks(paper(), text)
    return {b.detected_q_id: b.raw_text for b in found if b.detected_q_id}, info["placed"]


def test_the_switch_goes_back_to_the_label_reader(monkeypatch):
    text = sheet(headed("Q. No. {}", "({})"))
    assert_placed(blocks(text)[0], SAID)
    monkeypatch.setattr(p, "ANSWER_MAPPER", "labels")
    monkeypatch.setattr(am, "map_answers", lambda *a, **k: pytest.fail("the new mapper was used"))
    assert not blocks(text)[0]                                              # it does not know "Q. No. 2"


def test_the_teacher_is_told_when_only_the_model_answer_decided():
    """"Q.2" without a part, then "2)", and no word of any question in the answers: only the model answers say where they belong."""
    got, placed = blocks("Q.2 They loosen the soil and make it fertile\n2) Windows, bottles, lenses")
    assert "loosen" in got["Q.2.a.2"] and placed["Q.2.a.2"]["recovered_heading"]
    assert "lenses" in got["Q.3.2"] and placed["Q.3.2"]["recovered_heading"]
    assert not any(place.get("recovered_heading") for place in blocks(sheet(headed("Q.{}", "{})")))[1].values())


def test_the_note_says_which_label_was_overruled():
    """Also when the placement is not sure: "labelled 3 (1) (b), marked as 3 (1) (c)" says more than "check this placement"."""
    got, placed = blocks("Q.3 1) b) Ash makes volcanic soil good for crops")
    assert "Ash" in got["Q.3.1.c"] and placed["Q.3.1.c"]["moved_from"] == "Q.3.1.b" and "recovered_heading" not in placed["Q.3.1.c"]


def test_the_teacher_is_told_when_a_label_was_overruled():
    got, placed = blocks(sheet(headed("Q.{}", "{})")).replace("c) Because ash", "a) Because ash"))
    assert "minerals" in got["Q.3.1.c"] and placed["Q.3.1.c"]["moved_from"] == "Q.3.1.a"
    assert "moved_from" not in placed["Q.3.2"] or not placed["Q.3.2"]["moved_from"]
