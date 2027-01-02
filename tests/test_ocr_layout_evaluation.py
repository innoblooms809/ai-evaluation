# -*- coding: utf-8 -*-
"""The OCR server's page layout (schema "viaexam.ocr/v1") in the evaluation.

With the OCR's whole response (studentOcr / student_ocr), the evaluator:
  - builds the student's text from the OCR's blocks: a drawing is a [[DRAWING:page:n]] line, never the
    OCR model's description of it; page headers and footers are left out
  - marks a diagram from the drawings written with that answer, cut from the page by their boxes; with
    no drawing there it does not ask the model and sends the part to a teacher
  - shows physics and chemistry answers to the marking model in one plain notation, not LaTeX
  - sends to a teacher the marks taken off an answer whose working does not add up as read, or whose
    numbers the OCR guessed (Physics Final, Dec 2026, Q19(b): "21/3 − 3 = 4 Ω" read as "2/0.5 − 3 = 4 Ω")
Without a layout the markdown is read as before.

Every case is synthetic: made-up answers and drawings, no student's sheet.
Run:  python -m pytest tests/test_ocr_layout_evaluation.py -q
"""

import copy
import json
import os
import sys

import pytest
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import ocr_document as od  # noqa: E402
import pipeline6 as p  # noqa: E402
import science_text as st  # noqa: E402
from tests import test_science_evaluation as sci  # noqa: E402

DESCRIPTION = "A neatly labelled ray diagram showing the objective, the eyepiece and the image at infinity"


def text_block(text, box=(60, 100, 940, 160), unsure=()):
    return {"kind": "text", "label": "Text", "bbox": list(box), "text": text,
            "unsure": [{"text": u, "p": 0.3} for u in unsure]}


def drawing_block(box=(150, 300, 650, 600), description=DESCRIPTION):
    return {"kind": "drawing", "label": "Diagram", "bbox": list(box), "text": "", "description": description}


def ocr_response(*pages, truncated=(), unread=()):
    return {"schema_version": "viaexam.ocr/v1", "status": "success", "total_pages": len(pages),
            "combined_markdown": "(the markdown, not used when the layout is there)",
            "pages": [{"page": i + 1, "markdown": "", "blank": False, "truncated": i + 1 in truncated, "unread": i + 1 in unread,
                       "width": 1000, "height": 1400, "blocks": blocks} for i, blocks in enumerate(pages)]}


PAPER = {"schema": "viaexam.paper/v1", "questions": [
    {"number": 1, "type": "long_answer", "marks": 2,
     "text": "Draw a labelled ray diagram of an astronomical telescope in normal adjustment.",
     "answer": {"text": "Objective and eyepiece on a common principal axis; the final image is formed at infinity.",
                "markingScheme": "Diagram 1 mark, explanation 1 mark"}},
    {"number": 2, "type": "numerical", "marks": 2,
     "text": "A cell of emf 21 V and internal resistance 3 Ω drives a current of 3 A. Calculate the external resistance.",
     "answer": {"text": "R = E/I − r = 21/3 − 3 = 4 Ω"}},
    {"number": 3, "type": "short_answer", "marks": 2,
     "text": "State two properties of electromagnetic waves.",
     "answer": {"text": "They are transverse waves; the electric and magnetic fields are perpendicular and in phase."}},
]}


# ═══════════════════════════════════════════════════════════════════════════════
#  The document (ocr_document)
# ═══════════════════════════════════════════════════════════════════════════════

def test_the_reading_text_has_drawing_lines_and_no_descriptions():
    doc = od.parse(ocr_response(
        [{"kind": "header", "label": "Page-Header", "bbox": [0, 0, 1000, 40], "text": "Physics Final · Page 1"},
         text_block("Q1) The objective forms the image at the focus of the eyepiece."),
         drawing_block(),
         {"kind": "math", "label": "Equation-Block", "bbox": [60, 620, 940, 660], "text": "$$m = f_o/f_e$$"},
         {"kind": "footer", "label": "Page-Footer", "bbox": [0, 960, 1000, 1000], "text": "1"}],
        [],
        [drawing_block((100, 100, 400, 300), "a second drawing"), text_block("Q2) R = 4 Ω")]))
    text = od.reading_text(doc)
    assert text == ("--- Page 1 ---\n\nQ1) The objective forms the image at the focus of the eyepiece.\n\n"
                    "[[DRAWING:1:1]]\n\n$$m = f_o/f_e$$\n\n--- Page 2 ---\n\n--- Page 3 ---\n\n[[DRAWING:3:1]]\n\nQ2) R = 4 Ω")
    assert DESCRIPTION not in text and "Physics Final" not in text
    assert [d.key for d in doc.drawings] == [(1, 1), (3, 1)] and doc.drawing(3, 1).description == "a second drawing"
    assert od.drawings_in("x [[DRAWING:3:1]] y [[DRAWING:1:1]] [[DRAWING:3:1]]") == [(3, 1), (1, 1)]
    assert od.readable("see [[DRAWING:3:1]]") == "see [drawing on page 3, not read as text]"


def test_a_response_without_layout_is_not_a_document():
    assert od.parse({"pages": [{"page": 1, "markdown": "Q1) text"}], "combined_markdown": "Q1) text"}) is None
    assert od.parse({"pages": "nope"}) is None and od.parse("not json") is None and od.parse(None) is None
    assert od.parse(dict(ocr_response([text_block("Q1) a")]), schema_version="other/v9")) is None
    assert od.parse(json.dumps(ocr_response([text_block("Q1) a")]))) is not None


def test_a_guessed_number_is_found_in_its_answer_only():
    doc = od.parse(ocr_response([
        text_block("Q19) b) i) R = E/I − r = $2/0.5 - 3 = 4\\,\\Omega$", unsure=["2/0.5"]),
        text_block("ii) V = E − Ir = 2 − (0.5 × 3) = 12 V", box=(60, 200, 940, 260), unsure=["12"]),
        text_block("Q20) The focal length is 12 cm.", box=(60, 300, 940, 360))]))
    # The mapper strips the labels ("Q19) b) i)") from the answer: the number is still found.
    found = od.unsure_in(doc, "R = E/I − r = 2/0.5 − 3 = 4 Ω", numbers_only=True, pages=[1])
    assert [u.text for u in found] == ["2/0.5"]
    assert [u.text for u in od.unsure_in(doc, "V = E − Ir = 2 − (0.5 × 3) = 12 V")] == ["12"]
    assert od.unsure_in(doc, "The focal length is 12 cm.", pages=[1]) == []          # another "12"


def test_a_drawing_is_cut_with_its_surroundings():
    assert od.crop_box([150, 300, 650, 600], 1000, 1400) == (110, 364, 690, 896)
    x0, y0, x1, y1 = od.crop_box([500, 500, 510, 505], 1000, 1000)          # a speck: widened to a quarter
    assert x1 - x0 >= 249 and y1 - y0 >= 249
    assert od.crop_box([0, 0, 50, 50], 1000, 1000)[:2] == (0, 0)            # kept on the page
    assert od.crop_box([950, 950, 1000, 1000], 1000, 1000)[2:] == (1000, 1000)


# ═══════════════════════════════════════════════════════════════════════════════
#  Working that does not add up (science_text)
# ═══════════════════════════════════════════════════════════════════════════════

@pytest.mark.parametrize("working, slip", [
    ("R = E/I − r = 2/0.5 − 3 = 4 Ω", "2/0.5 - 3 = 4 Ω"),                 # the OCR's Q19(b)(i)
    ("V = E − Ir = 2 − (0.5 × 3) = 12 V", "2 - (0.5 × 3) = 12 V"),        # the OCR's Q19(b)(ii)
    (r"$\lambda = \frac{6.63 \times 10^{-34}}{\sqrt{2 \times 1.675 \times 10^{-27} \times 2.4 \times 10^{-17}}}"
     r" = 7.39 \times 10^{-10}$ m", "7.39 × 10^-10 m"),                   # Q17: the result is 2.34 × 10^-12
    ("R = E/I − r = 21/3 − 3 = 4 Ω", None),
    ("V = E − Ir = 21 − (3×3) = 12 V", None),
    (r"Here $K = 150 \times 1.6 \times 10^{-19} = 2.4 \times 10^{-17} \text{ J}$", None),
    ("1/C = 1/3 + 1/6 = 1/2, so C = 2 μF (D)", None),                     # a new equation after "so"
    ("C = 2 × 10^-6 F = 2 μF", None),                                     # unit prefixes
    ("I = 2 × 3 = 6 mA", None),                                           # worked in mA
    ("ratio = 1:2 = 0.5", None), ("K = 1,000 × 2 = 2000 J", None),
    ("g = 9.8 ≈ 10 m/s^2", None),                                         # "≈" rounds
    ("x = 2.4 × 10-17 = 2.4 × 10^-17", None),                             # the OCR lost the ^
    ("A = π × 7 × 7 = 154 cm^2", None), ("f = 1/(2π√(LC)) = 50 Hz", None),  # letters are not judged
    # A product written without its sign, in brackets: Q17's form.
    (r"$$\lambda = 6.6 \times 10^{-34} / \sqrt{[2(1.7 \times 10^{-27})(2.4 \times 10^{-17})]} \approx 7.3 \times 10^{-10}$$ m",
     "≈ 7.3 × 10^-10 m"),
    (r"$$\lambda = 6.6 \times 10^{-34} / \sqrt{[2(1.7 \times 10^{-27})(2.4 \times 10^{-17})]} \approx 2.3 \times 10^{-12}$$ m",
     None),
    ("ω = 2π × 50 = 314 rad/s", None), ("x = 2(3 + 4) = 14", None),
    ("y = 2 3 = 6", None),                                                # two numbers side by side: not judged
])
def test_steps_that_do_not_add_up_are_found(working, slip):
    slips = st.working_slips(working)
    if slip is None:
        assert slips == []
    else:
        assert len(slips) == 1 and slips[0].endswith(slip)


# ═══════════════════════════════════════════════════════════════════════════════
#  End to end, with a fake model (no GPU)
# ═══════════════════════════════════════════════════════════════════════════════

SEEN = []      # (prompt, sizes of the images shown) of every model call — the crops are gone after the run
REPLY_FOR = {}  # a fragment of a question's text → the marking reply for it (parts are marked in parallel)


def recording_generate(prompt, image_paths=None, max_new_tokens=1024):
    sizes = []
    for path in image_paths or []:
        with Image.open(path) as img:
            sizes.append(img.size)
    SEEN.append((prompt, sizes))
    if "<STUDENT_ANSWER>" in prompt:
        for fragment, reply in REPLY_FOR.items():
            if fragment in prompt:
                return reply
    return sci.fake_generate(prompt, image_paths, max_new_tokens)


@pytest.fixture(autouse=True)
def fake_model(monkeypatch):
    SEEN.clear()
    REPLY_FOR.clear()
    sci.CALLS.clear()
    sci.TEXT_REPLIES.clear()
    sci.VISUAL_REPLIES.clear()
    monkeypatch.setattr(p, "get_vl_model", lambda: (None, None))
    monkeypatch.setattr(p, "generate_with_vl", recording_generate)
    monkeypatch.setattr(p, "MARK_BY", "whole")      # this fake gives marks, not verdicts (test_marking_by_pieces.py)
    monkeypatch.setattr(p, "INTERNAL_API_TOKEN", "")
    p._KEY_EXTRACTION_CACHE.clear()


def page_image(tmp_path, name="p1", boxes=((150, 300, 650, 600),)):
    """A 1000×1400 page with an ink box where each drawing is."""
    img = Image.new("RGB", (1000, 1400), "white")
    for x0, y0, x1, y1 in boxes:
        ImageDraw.Draw(img).rectangle([x0, y0 * 1.4, x1, y1 * 1.4], outline="black", width=6)
    path = tmp_path / f"{name}.png"
    img.save(path)
    return str(path)


def run(ocr, pages, paper=PAPER):
    r = p.run_pipeline6("", "", "", student_id="s1", exam_id="e1", paper=copy.deepcopy(paper),
                        student_page_images=pages, student_ocr=ocr)
    return r, {q.questionId: q for q in r.questions}


def diagram_calls():
    return [(prompt, images) for prompt, images in SEEN if '"visual_score"' in prompt]


def text_prompts(question_text):
    return [prompt for prompt, _ in SEEN if "<STUDENT_ANSWER>" in prompt and question_text in prompt]


SHEET = ocr_response(
    [text_block("Q1) The objective and the eyepiece are on one axis and the final image is at infinity."),
     drawing_block(),
     text_block("Q2) R = E/I − r = $2/0.5 - 3 = 4\\,\\Omega$", box=(60, 640, 940, 700), unsure=["2/0.5"]),
     text_block("Q3) They are transverse and need no medium.", box=(60, 720, 940, 780))])


def test_a_diagram_is_marked_from_its_drawing_cut_out(tmp_path):
    sci.VISUAL_REPLIES.append('{"diagram_found": true, "visual_score": 1, "diagram_feedback": "Correct."}')
    _, q = run(SHEET, [page_image(tmp_path)])
    ((prompt, sizes),) = diagram_calls()
    assert "the student's drawing written with this answer, cut from page 1" in prompt
    assert "were cut from the answer sheet where a drawing is written with this answer" in prompt
    assert sizes == [(580, 532)]                                         # the drawing, not the 1000×1400 page
    assert q["Q.1"].marks.visual_obtained == 1 and q["Q.1"].diagram.studentPages == [1]
    assert "[drawing on page 1, marked from the image]" in q["Q.1"].studentAnswer


def test_the_ocr_description_of_a_drawing_never_reaches_a_marking_model(tmp_path):
    run(SHEET, [page_image(tmp_path)])
    assert SEEN and not any(DESCRIPTION in prompt for prompt, _ in SEEN)


def test_no_drawing_with_the_answer_means_no_model_call_and_a_teacher(tmp_path):
    sheet = ocr_response(
        [text_block("Q1) The objective and the eyepiece are on one axis and the final image is at infinity."),
         text_block("Q2) R = 21/3 − 3 = 4 Ω", box=(60, 640, 940, 700))])
    _, q = run(sheet, [page_image(tmp_path, boxes=())])
    assert diagram_calls() == []
    assert q["Q.1"].marks.visual_obtained == 0
    assert any("Diagram not seen" in r and "The OCR found no drawing written with this answer (page 1)" in r
               for r in q["Q.1"].reviewReasons)


def test_a_drawing_above_the_label_is_still_found_on_the_answers_page(tmp_path):
    """Drawn before its label, the drawing's line ends the previous (text-only) answer; it is still
    this diagram part's, because no other diagram part has it."""
    paper = copy.deepcopy(PAPER)
    paper["questions"] = [paper["questions"][2], dict(paper["questions"][0], number=4)]
    sheet = ocr_response([text_block("Q3) They are transverse and need no medium."), drawing_block(),
                          text_block("Q4) The final image is at infinity.", box=(60, 640, 940, 700))])
    sci.VISUAL_REPLIES.append('{"diagram_found": true, "visual_score": 1, "diagram_feedback": "Correct."}')
    _, q = run(sheet, [page_image(tmp_path)], paper=paper)
    ((_, sizes),) = diagram_calls()
    assert sizes == [(580, 532)] and q["Q.4"].marks.visual_obtained == 1


def test_marks_taken_off_working_that_does_not_add_up_go_to_a_teacher(tmp_path):
    REPLY_FOR["Calculate the external resistance"] = '{"score": 0, "reasoning": "2/0.5 - 3 is 1", "feedback": "Wrong."}'
    _, q = run(SHEET, [page_image(tmp_path)])
    reasons = q["Q.2"].reviewReasons
    assert q["Q.2"].marks.obtained == 0
    assert any("does not add up as read (2/0.5 - 3 = 4 Ω)" in r for r in reasons)
    assert any("The OCR was unsure of 2/0.5" in r for r in reasons)


def test_full_marks_need_no_teacher_for_an_unsure_number(tmp_path):
    _, q = run(SHEET, [page_image(tmp_path)])                           # the fake model gives full marks
    assert q["Q.2"].marks.obtained == 2
    assert not any("unsure" in r or "add up" in r for r in q["Q.2"].reviewReasons)


def test_physics_answers_reach_the_model_in_plain_notation(tmp_path):
    run(SHEET, [page_image(tmp_path)])
    (prompt,) = text_prompts("Calculate the external resistance")
    answer = prompt.split("<STUDENT_ANSWER>\n")[1].split("\n</STUDENT_ANSWER>")[0]
    assert "2/0.5 - 3 = 4 Ω" in answer and "\\Omega" not in answer and "$" not in answer


def test_a_drawing_in_a_text_answer_that_lost_marks_goes_to_a_teacher(tmp_path):
    sheet = ocr_response([text_block("Q3) They are transverse."), drawing_block((100, 200, 500, 400))])
    REPLY_FOR["electromagnetic waves"] = '{"score": 1, "reasoning": "one property", "feedback": "Give two."}'
    _, q = run(sheet, [page_image(tmp_path)], paper={"schema": "viaexam.paper/v1", "questions": [PAPER["questions"][2]]})
    assert "[drawing on page 1, not read as text]" in q["Q.3"].studentAnswer
    assert any("has a drawing (page 1) that is not marked as text" in r for r in q["Q.3"].reviewReasons)


def test_a_page_the_ocr_could_not_finish_is_named(tmp_path):
    sheet = ocr_response([text_block("Q1) The final image is at infinity."), drawing_block()],
                         [text_block("Q2) R = 21/3 − 3 = 4 Ω")], truncated=(2,))
    _, q = run(sheet, [page_image(tmp_path), page_image(tmp_path, "p2", boxes=())])
    assert any("could not read page 2 to the end: the end of this answer may be missing" in r
               for r in q["Q.2"].reviewReasons)
    assert any("could not read page 2 to the end: this answer may be in the part it missed" in r
               for r in q["Q.3"].reviewReasons)
    assert not any("could not read page" in r for r in q["Q.1"].reviewReasons)


def test_a_page_the_ocr_could_not_read_is_looked_at_again_and_named(tmp_path, monkeypatch):
    """The OCR server marks a page with writing it could not read: the label alone came from this one. An answer
    that may be on it is looked for on the picture, and is not simply called unanswered."""
    sheet = ocr_response([text_block("Q1) The final image is at infinity.")], [text_block("Q2)")], unread=(2,))
    seen, mapping = {}, p.hybrid_answer_mapping
    monkeypatch.setattr(p, "hybrid_answer_mapping", lambda *a, **more: seen.update(more) or mapping(*a, **more))
    _, q = run(sheet, [page_image(tmp_path), page_image(tmp_path, "p2", boxes=())])
    assert seen["damaged_pages"] == {2}
    assert any("could not read page 2 to the end: this answer may be in the part it missed" in r for r in q["Q.3"].reviewReasons)
    assert not any("could not read page" in r for r in q["Q.1"].reviewReasons)


def test_without_a_layout_the_markdown_is_read_as_before(tmp_path):
    old = {"pages": [{"page": 1, "markdown": "Q2) R = 21/3 − 3 = 4 Ω"}], "combined_markdown": "--- Page 1 ---\n\nQ2) R = 21/3 − 3 = 4 Ω"}
    _, q = run(old, [page_image(tmp_path)])
    assert "R = 21/3 − 3 = 4 Ω" in q["Q.2"].studentAnswer and q["Q.2"].marks.obtained == 2


def test_photos_are_turned_upright_like_the_ocr_reads_them(tmp_path, monkeypatch):
    import io
    monkeypatch.setattr(p, "TEMP_IMAGE_DIR", tmp_path)
    img = Image.new("RGB", (300, 200), "white")
    exif = img.getexif()
    exif[0x0112] = 6                                                    # taken sideways
    buf = io.BytesIO()
    img.save(buf, format="JPEG", exif=exif.tobytes())
    (path,) = p.extract_page_images_from_image(buf.getvalue(), "s", "sheet.jpg")
    with Image.open(path) as saved:
        assert saved.size == (200, 300)


def test_v1_evaluate_takes_the_ocr_response(tmp_path):
    client = TestClient(p.app)
    sheet = ocr_response([text_block("Q2) R = E/I − r = 21/3 − 3 = 4 Ω"), drawing_block()])
    r = client.post("/v1/evaluate", json={"paper": copy.deepcopy(PAPER), "studentOcr": sheet, "studentId": "s1"})
    assert r.status_code == 200, r.text
    q = {item["questionId"]: item for item in r.json()["questions"]}
    assert "R = E/I − r = 21/3 − 3 = 4 Ω" in q["Q.2"]["studentAnswer"]
    assert client.post("/v1/evaluate", json={"paper": copy.deepcopy(PAPER), "studentOcr": {"x": 1}}).status_code == 422
    assert client.get("/v1/capabilities").json()["ocr_layout"] == "viaexam.ocr/v1"
