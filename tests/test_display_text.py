# -*- coding: utf-8 -*-
"""What the teacher reads: every text of a result as written on paper, never LaTeX.

The OCR writes formulas in LaTeX, and the UI showed them as they came:
"$V = E - Ir = 2 - (0.5 \\times 3) = 12 \\text{ V}$". The evaluator now returns
"V = E − Ir = 2 − (0.5 × 3) = 12 V" (science_text.display_text) in every text field people read.
studentAnswerOcr keeps the answer as the OCR read it. The question shown is always the question
paper's own text (the parent's instruction, then the part), never the model answer.

Every case is synthetic. Run:  python -m pytest tests/test_display_text.py -q
"""

import copy
import json
import os
import re
import sys

import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pipeline6 as p  # noqa: E402
import science_text as st  # noqa: E402
from tests import test_science_evaluation as sci  # noqa: E402

LATEX_LEFT = re.compile(r"\$|\\[A-Za-z]+|\^\{|_\{|\*\*|</?[a-z]+>")


# ═══════════════════════════════════════════════════════════════════════════════
#  The conversion
# ═══════════════════════════════════════════════════════════════════════════════

@pytest.mark.parametrize("ocr, shown", [
    # Physics, as the OCR writes it.
    (r"Terminal voltage $V = E - Ir = 2 - (0.5 \times 3) = 12 \text{ V}$",
     "Terminal voltage V = E − Ir = 2 − (0.5 × 3) = 12 V"),
    (r"$K = 150 \times 1.6 \times 10^{-19} = 2.4 \times 10^{-17} \text{ J}$",
     "K = 150 × 1.6 × 10⁻¹⁹ = 2.4 × 10⁻¹⁷ J"),
    (r"$\lambda = h/\sqrt{2mK}$ and $$\lambda = 6.63 \times 10^{-34} / \sqrt{[2(1.675 \times 10^{-27})]} \approx 7 \text{ m}$$",
     "λ = h/√(2mK) and λ = 6.63 × 10⁻³⁴ / √[2(1.675 × 10⁻²⁷)] ≈ 7 m"),
    (r"$I = \frac{E}{R + r}$, $E = \frac{1}{2}CV^2$, $\frac{hc}{\lambda}$, $\frac{\sqrt{2}}{\text{m}}$",
     "I = E/(R + r), E = (1/2)CV², hc/λ, √2/m"),
    (r"$R = 4\,\Omega$; $V_B - V_C = E_2 - I r_2 = -3.5 \text{ V}$; $\theta = 90^\circ$; $e^{-E/kT}$",
     "R = 4 Ω; V_B − V_C = E₂ − I r₂ = −3.5 V; θ = 90°; e^(-E/kT)"),
    (r"$\Delta m c^2$, $C = 2 \mu F$, $X_L = 2\pi fL$, $\lambda = h$, $\sqrt[3]{8}$",
     "Δm c², C = 2 μF, X_L = 2πfL, λ = h, ∛8"),
    # Chemistry and nuclear reactions.
    (r"$\text{H}_2\text{SO}_4$, $\text{Fe}^{3+}$, $\text{SO}_4^{2-}$ and $\ce{2H2 + O2 -> 2H2O}$",
     "H₂SO₄, Fe³⁺, SO₄²⁻ and 2H₂ + O₂ → 2H₂O"),
    (r"$^{235}\text{U} + n \rightarrow ^{141}\text{Ba} + ^{92}\text{Kr} + 3^1\text{n}$",
     "²³⁵U + n → ¹⁴¹Ba + ⁹²Kr + 3¹n"),
    # A typed model answer's powers.
    ("K = 2.4 × 10^−17 J, p = 2.84 × 10^-22 kg m s^−1, ^235U, Fe^3+ and Cl^- ions",
     "K = 2.4 × 10⁻¹⁷ J, p = 2.84 × 10⁻²² kg m s⁻¹, ²³⁵U, Fe³⁺ and Cl⁻ ions"),
    ("x^2+y^2 = 10^3+5", "x²+y² = 10³+5"),
    # Markdown and HTML from the OCR.
    ("# Q19\n**Diffusion:** holes move<br>10<sup>-19</sup> C, H<sub>2</sub>O\n~~19a) A and C~~",
     "Q19\nDiffusion: holes move\n10⁻¹⁹ C, H₂O\n[crossed out: 19a) A and C]"),
    ("![Diagram](a1b2_img.webp) the ray diagram", "[drawing] the ray diagram"),
    # Writing that is not a formula stays as it is.
    ("the p-n junction, medium-mass nuclei - see above", "the p-n junction, medium-mass nuclei - see above"),
    ("Price $5 only", "Price $5 only"),
    ("प्रकाश संश्लेषण में 6CO₂ बनता है", "प्रकाश संश्लेषण में 6CO₂ बनता है"),
    ("[drawing on page 6, marked from the image]", "[drawing on page 6, marked from the image]"),
])
def test_formulas_read_as_written_on_paper(ocr, shown):
    assert st.display_text(ocr) == shown
    assert st.display_text(shown) == shown                 # shown text is left alone


@pytest.mark.parametrize("broken", [r"$\frac{1}{$", r"\sqrt{", "$$ x", r"$a^{$", "{{{", r"\frac{a}{b}"])
def test_text_that_cannot_be_read_never_breaks_the_result(broken):
    assert isinstance(st.display_text(broken), str)


def test_empty_and_odd_values():
    assert st.display_text("") == "" and st.display_text(None) == ""
    assert st.display_text(12) == "12"


# ═══════════════════════════════════════════════════════════════════════════════
#  In the result
# ═══════════════════════════════════════════════════════════════════════════════

STEM = "A cell of emf $12 \\text{ V}$ and internal resistance 1 Ω is connected to a 5 Ω resistor. Find:"
PAPER = {"schema": "viaexam.paper/v1", "questions": [
    {"number": 1, "type": "group", "marks": 2, "numbering": "roman", "text": STEM, "parts": [
        {"type": "numerical", "marks": 1, "text": "the current in the circuit.",
         "answer": {"text": "I = E/(R + r) = 12/(5 + 1) = 2 A (2 C s^−1)"}},
        {"type": "numerical", "marks": 1, "text": "the terminal voltage of the cell.",
         "answer": {"text": "V = E − Ir = 12 − 2 × 1 = 10 V"}},
    ]},
]}
SHEET = ("Q1) i) $I = \\frac{E}{R + r} = \\frac{12}{5 + 1} = 2 \\text{ A}$\n\n"
         "ii) Terminal voltage $V = E - Ir = 12 - (2 \\times 1) = 10 \\text{ V}$\n")
REPLY = json.dumps({"score": 1, "reasoning": r"Uses $V = E - Ir$ correctly.",
                    "feedback": r"Right: $V = E - Ir$ gives $10 \text{ V}$.",
                    "strengths": [r"applies $V = E - Ir$"], "missing_concepts": []})


def generate(prompt, image_paths=None, max_new_tokens=1024):
    if "<STUDENT_ANSWER>" in prompt:
        return REPLY
    return sci.fake_generate(prompt, image_paths, max_new_tokens)


@pytest.fixture(autouse=True)
def fake_model(monkeypatch):
    sci.CALLS.clear()
    sci.TEXT_REPLIES.clear()
    sci.VISUAL_REPLIES.clear()
    monkeypatch.setattr(p, "get_vl_model", lambda: (None, None))
    monkeypatch.setattr(p, "generate_with_vl", generate)
    monkeypatch.setattr(p, "MARK_BY", "whole")      # this fake gives marks, not verdicts (test_marking_by_pieces.py)
    monkeypatch.setattr(p, "INTERNAL_API_TOKEN", "")
    p._KEY_EXTRACTION_CACHE.clear()


def _texts(item):
    """Every text of a result item that people read."""
    e = item.evaluation
    out = [item.questionText, item.studentAnswer, item.expectedAnswer, e.feedback, e.reasoning.analysis,
           e.reasoning.comparison.student, e.reasoning.comparison.expected, *item.reviewReasons, *e.strengths,
           *e.improvements, *e.reasoning.conceptsIdentified, *e.reasoning.missingConcepts]
    for c in item.criteria:
        out += [c.label, c.reason, *c.found, *c.missing]
    return out


def test_the_result_shows_plain_text_and_keeps_what_the_ocr_read():
    r = p.run_pipeline6("", "", SHEET, student_id="s1", exam_id="e1", paper=copy.deepcopy(PAPER))
    q = {item.questionId: item for item in r.questions}
    ii = q["Q.1.ii"]
    assert ii.studentAnswer == "Terminal voltage V = E − Ir = 12 − (2 × 1) = 10 V"
    assert ii.studentAnswerOcr == "Terminal voltage $V = E - Ir = 12 - (2 \\times 1) = 10 \\text{ V}$"
    assert q["Q.1.i"].studentAnswer == "I = E/(R + r) = 12/(5 + 1) = 2 A"
    assert q["Q.1.i"].expectedAnswer == "I = E/(R + r) = 12/(5 + 1) = 2 A (2 C s⁻¹)"
    assert ii.evaluation.feedback == "Right: V = E − Ir gives 10 V."
    assert ii.evaluation.strengths == ["applies V = E − Ir"]
    for item in q.values():
        for text in _texts(item):
            assert not LATEX_LEFT.search(text), (item.questionId, text)


def test_the_question_is_the_question_papers_never_the_model_answer():
    r = p.run_pipeline6("", "", SHEET, student_id="s1", exam_id="e1", paper=copy.deepcopy(PAPER))
    q = {item.questionId: item for item in r.questions}
    stem = "A cell of emf 12 V and internal resistance 1 Ω is connected to a 5 Ω resistor. Find:"
    assert q["Q.1.i"].questionText == f"{stem} the current in the circuit."
    assert q["Q.1.ii"].questionText == f"{stem} the terminal voltage of the cell."
    assert "E − Ir" not in q["Q.1.ii"].questionText and "12/(5 + 1)" not in q["Q.1.i"].questionText


def test_the_api_returns_the_same():
    client = TestClient(p.app)
    r = client.post("/v1/evaluate", json={"paper": copy.deepcopy(PAPER), "studentAnswerText": SHEET, "studentId": "s1"})
    assert r.status_code == 200, r.text
    q = {item["questionId"]: item for item in r.json()["questions"]}
    assert q["Q.1.ii"]["studentAnswer"] == "Terminal voltage V = E − Ir = 12 − (2 × 1) = 10 V"
    assert "\\times" in q["Q.1.ii"]["studentAnswerOcr"]
    assert q["Q.1.ii"]["evaluation"]["reasoning"]["comparison"]["student"].startswith("Terminal voltage V = E − Ir")
    assert "studentAnswerOcr" in client.get("/v1/capabilities").json()["text_format"]
