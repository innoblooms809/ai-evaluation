"""The many ways students write a question number (student_labels.py). Invented lines only."""
import pytest

import paper_structure as ps
import student_labels as sl


def part(text, kind="short_answer"):
    return {"text": text, "type": kind, "marks": 1}


def group(*parts, numbering="alpha"):
    return {"type": "group", "text": "", "parts": list(parts), "numbering": numbering}


@pytest.fixture(scope="module")
def roots():
    """Q.1 (A)–(C); Q.2 (A) 1–3, (B) 1–3; Q.3 (1) (a)–(c), (2), (3); Q.4 (i)–(iii); Q.5."""
    three = [part("one"), part("two"), part("three")]
    return ps.parse_paper({"questions": [
        group(*three, numbering="upper"),
        group(group(*three, numbering="numeric"), group(*three, numbering="numeric"), numbering="upper"),
        group(group(*three), part("two"), part("three"), numbering="numeric"),
        group(*three, numbering="roman"), part("five")]})


@pytest.mark.parametrize("written, plain", [
    ("Q. No. 2 (B) 3) text", "Q. 2 (B) 3) text"),
    ("Q.No.3) text", "Q. 3) text"),
    ("Question No. 4 text", "Q. 4 text"),
    ("Que. No: 5 text", "Q. 5 text"),
    ("Qs. 3 text", "Q. 3 text"),
    ("Ans. No. 2 text", "Ans. 2 text"),
    ("Ans. to the Q. No. 3 (1) text", "Q. 3 (1) text"),
    ("Answer of question 5 text", "question 5 text"),
    ("प्रश्न क्र. 2 text", "Q. 2 text"),
    ("[B] [3] text", "B) 3) text"),
    ("Q.2 [B] [3] text", "Q.2 B) 3) text"),
    ("B] 3] text", "B) 3) text"),
    ("2.B.3 text", "Q.2 (B) (3) text"),
    ("2-B-3) text", "Q.2 (B) (3) text"),
    ("Q2B3 text", "Q.2 (B) (3) text"),
    ("Q3.1.a) text", "Q.3 (1) (a) text"),
    ("Q.4.ii text", "Q.4 (ii) text"),
    ("B3) text", "(B) (3) text"),
    ("Q.1 (अ) text", "Q.1 (A) text"),
])
def test_one_label_many_ways(roots, written, plain):
    assert sl.plain_labels(roots, [written]) == [plain]


@pytest.mark.parametrize("line", [
    "B3 is a vitamin", "B12 is a vitamin", "2.5 L of water", "3.1 cm", "2-3 days", "i.e. the water", "e.g. a cow",
    "2.a = 4", "H2O is water", "Ans. 2.5 m", "2B leaves", "[A] + [B] → [C]", "[x] is the greatest integer",
    "a - b", "F - Force", "5 - 3 = 2", "1. No.", "[[PAGE:3]]", "[[DRAWING:2:1]]", "Question the answer", "Q7ii text",
    "इ. स. 1947 मध्ये", "Q.2 (B) (3) text", "9.D.7 text",
])
def test_ordinary_text_is_left_alone(roots, line):
    assert sl.plain_labels(roots, [line]) == [line]


def test_a_doubtful_way_of_writing_needs_the_next_part_too(roots):
    assert sl.plain_labels(roots, ["3.1 text", "3.2 text"]) == ["Q.3 (1) text", "Q.3 (2) text"]
    assert sl.plain_labels(roots, ["3.1 text", "5.4 more"]) == ["3.1 text", "5.4 more"]
    # 1.b, 2.c are the options chosen in questions 1 and 2, not parts (b) and (c).
    assert sl.plain_labels(roots, ["1.b", "2.c", "3.a"]) == ["1.b", "2.c", "3.a"]


def test_a_dash_is_a_label_only_on_a_sheet_that_uses_it(roots):
    assert sl.plain_labels(roots, ["1 - red", "2 - blue", "3 - green"]) == ["1) red", "2) blue", "3) green"]
    assert sl.plain_labels(roots, ["B - 3 - red", "4 - blue", "5 - green"]) == ["B) 3) red", "4) blue", "5) green"]
    assert sl.plain_labels(roots, ["m - mass", "a - acceleration", "F - force"]) == ["m - mass", "a - acceleration", "F - force"]
    # working stays working, also there: only the next number is a label
    lines = ["1 - red", "2 - blue", "3 - green", "4 - x = 2", "9 - 3 = 6"]
    assert sl.plain_labels(roots, lines) == ["1) red", "2) blue", "3) green", "4) x = 2", "9 - 3 = 6"]


def test_a_dash_before_an_answer_on_the_next_line(roots):
    assert sl.plain_labels(roots, ["1 -", "red", "2 -", "blue", "3 -", "green"]) == ["1)", "red", "2)", "blue", "3)", "green"]


def test_a_bracket_read_as_1(roots):
    """"4]", "51", "6]": 51 is "5]", on a sheet that writes its numbers so and a paper without a question 51."""
    assert sl.plain_labels(roots, ["3] text", "4] text", "51", "text"]) == ["3) text", "4) text", "5)", "text"]
    assert sl.plain_labels(roots, ["3) text", "4) text", "51", "text"]) == ["3) text", "4) text", "51", "text"]
    # the answer to the label above it
    assert sl.plain_labels(roots, ["3] text", "4]", "51", "5] text"]) == ["3) text", "4)", "51", "5) text"]


def test_marathi_and_hindi_letters(roots):
    assert sl.plain_labels(roots, ["(अ) x", "(ब) x", "(क) x"]) == ["(A) x", "(B) x", "(C) x"]
    assert sl.plain_labels(roots, ["(क) x", "(ख) x", "(ग) x"]) == ["(A) x", "(B) x", "(C) x"]
    assert sl.plain_labels(roots, ["अ) x", "ब) x", "स) x"]) == ["A) x", "B) x", "C) x"]


def test_a_compact_label_belongs_to_the_question_above_it(roots):
    """Under "Q.3" the label "1-a)" is 3 (1)(a), not 1 (A)."""
    assert sl.plain_labels(roots, ["Q.3", "1-a) text"]) == ["Q.3", "(1) (a) text"]
    assert sl.plain_labels(roots, ["1-a) x", "1-b) x"]) == ["Q.1 (A) x", "Q.1 (B) x"]


def test_under_a_printed_question_number_box_any_label_may_stand(roots):
    assert sl.plain_labels(roots, ["Q. No. 3 text"], booklet=True) == ["Q. No. 3 text"]
