# -*- coding: utf-8 -*-
"""Physics and chemistry answers, and the evaluation defects found on the Physics Final (Class 12,
Dec 2026), so that none of them comes back.

Every case is synthetic — made-up numbers and answers in the label styles, notation and model
replies that broke that evaluation; no student's writing is in this file.

  1. "Q) 25.)" / "Q.) 29.)" are question numbers (in every reader of question numbers)
  2. "19) a) …  b) i) … ii) …": the two alternatives are told apart when a side has parts
  3. an MCQ choice that cannot be read gets 0 and "Needs Review", never the model's guess
  4. a model reply with LaTeX in its JSON is read, not scraped; a reply that is not JSON is
     retried, then sent to review
  5. no diagram marks unless the model says it found the drawing
  6. a calculation's final value is checked in code; marks that contradict it, or a zero with
     most key terms written, go to the teacher
  8. "OR: neither alternative was answered", not "the student answered the other alternative"
  and one notation for formulas (science_text) wherever answers are compared.

Run:  python -m pytest tests/test_science_evaluation.py -q
"""

import copy
import json
import os
import re
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import marking_plan as mp  # noqa: E402
import model_json as mj  # noqa: E402
import paper_structure as ps  # noqa: E402
import pipeline6 as p  # noqa: E402
import science_text as st  # noqa: E402


# ═══════════════════════════════════════════════════════════════════════════════
#  One notation (science_text)
# ═══════════════════════════════════════════════════════════════════════════════

@pytest.mark.parametrize("written, plain", [
    (r"$7.39 \times 10^{-10} \text{ m}$", "7.39 × 10^-10 m"),          # the OCR's LaTeX
    ("7.39 × 10⁻¹⁰ m", "7.39 × 10^-10 m"),                              # Unicode superscripts
    ("7.39 x 10^-10 m", "7.39 × 10^-10 m"),                             # typed
    (r"\text{H}_2\text{O}", "H2O"), ("H₂O", "H2O"), ("H_2O", "H2O"),     # one formula, three ways
    ("I = 0·2 A", "I = 0.2 A"),                                         # the CBSE decimal point
    ("CuSO4·5H2O", "CuSO4·5H2O"),                                       # … but not water of crystallisation
    (r"\ce{N2 + 3H2 <=> 2NH3}", "N2 + 3H2 ⇌ 2NH3"),
    ("2H2 + O2 -> 2H2O", "2H2 + O2 → 2H2O"),
    (r"\lambda = \frac{h}{p}", "λ = (h)/(p)"),
    (r"C = 2 \mu F", "C = 2 μF"),
])
def test_formulas_are_written_one_way(written, plain):
    assert st.plain_science(written) == plain


def test_values_and_units_are_read_with_their_prefixes():
    (r,) = st.quantities("R = 8.314 J mol^-1 K^-1")
    assert r.value == 8.314 and r.unit == "J mol^-1 K^-1"
    assert not any(q.has_unit for q in st.quantities("2H2O"))          # a formula, not 2 henry
    (c,) = st.quantities("C = 2 μF (D)")                                # "(D)" is the option chosen
    assert c.unit == "μF" and abs(c.si - 2e-6) < 1e-15
    assert st.same_value(st.quantities("0.1 M")[0], st.quantities("0.1 mol L^-1")[0])
    assert st.same_value(st.quantities("2.34 pm")[0], st.quantities("2.34 × 10^-12 m")[0])
    assert st.option_value("0·2 A").value == 0.2 and st.option_value("1 : 2").value == 0.5
    assert st.option_value("1/√2") is None and st.option_value("remains the same") is None


@pytest.mark.parametrize("student, key, verdict", [
    ("λ = h/p = 4.56 × 10^-9 m", "λ = h/p = 1.23 × 10^-11 m", "differ"),       # a wrong final value
    ("V = E - Ir = 10 - 2 = 8 V", "V = 8 V", "match"),
    ("λ = 1.23 × 10^-11 m (h = 6.6 × 10^-34 J s)", "1.23 × 10^-11 m", "match"),  # data written after it
    ("λ = 4.56×10^-9 m. Given h = 6.6×10^-34 Js", "1.23 × 10^-11 m", "differ"),
    ("λ = 12.3 pm", "1.23 × 10^-11 m", "match"),                                 # unit prefix
    ("I = 0.33 A", "I = 1/3 A = 0.333 A", "match"),                              # rounding
    ("V = 8", "8 V", "match"),                                                   # unit missing: the value is right
    ("ratio = 0.5", "Ratio = 1:2", "match"),
    ("n1 : n2 = 2:1", "Ratio = 1:2", "differ"),
    ("ΔG = -212.3 kJ mol^-1", "ΔG = -nFE = -212300 J mol^-1", "match"),
    ("0.1 mol L^-1", "0.1 M", "match"),
    ("R = 4 Ω", "R = E/I - r (1 mark) = 10/2 - 1 = 4 Ω (1M)", "match"),          # marking notes are not values
    ("μ = sin i / sin r = 1.33", "μ = 1.5", "differ"),
    ("E = kq/r^2", "E = kq/r^2", ""),                                            # no value to compare
    ("t = 5 s", "v = 10 m/s", ""),                                               # another quantity
])
def test_final_value_is_checked_against_the_model_answer(student, key, verdict):
    assert st.compare_final(student, key).verdict == verdict


def test_the_check_reads_as_one_line_for_the_prompt():
    check = st.compare_final("λ = 4.56 × 10^-9 m", "λ = 1.23 × 10^-11 m")
    assert check.describe() == ("model answer's final value 1.23 × 10^-11 m; student's final value "
                                "4.56 × 10^-9 m — they DIFFER")


def test_an_answer_value_is_not_a_question_number():
    assert st.looks_like_value(" V") and st.looks_like_value(".34 × 10^-12 m") and st.looks_like_value(" kΩ")
    assert not st.looks_like_value(" A cell is a source of emf")   # "Ans 5 A cell is …": question 5
    assert ps.number_is_a_value("Ans", " V") and ps.number_is_a_value("q", " = 2 μC")
    assert ps.number_is_a_value("Q", "/Q2 = 2/3") and not ps.number_is_a_value("Q", " - Photosynthesis is")


def test_key_terms_are_found_in_any_notation():
    assert mp.keyword_found("H₂O", r"the product is \text{H}_2\text{O}")
    assert mp.keyword_found("0·2 A", "so I = 0.2 A")


# ═══════════════════════════════════════════════════════════════════════════════
#  Model replies (model_json)
# ═══════════════════════════════════════════════════════════════════════════════

def test_latex_in_a_json_reply_is_read():
    # Q21 / Q23 / Q26(a): the physics LaTeX broke json.loads and "score: N" was scraped instead.
    raw = r'{"score": 2, "reasoning": "Mass defect \Delta m = 0.0304 u; R = 4 \Omega; v = \sqrt{2gh}"}'
    data, conf = mj.parse_model_json(raw)
    assert data["score"] == 2 and conf == 1.0
    assert r"\Delta m" in data["reasoning"] and r"4 \Omega" in data["reasoning"]


def test_latex_that_looks_like_a_json_escape_stays_text():
    # "\times" / "\frac" / "\theta" are TAB / form feed / TAB + "heta" to a plain JSON reader.
    data, _ = mj.parse_model_json(r'{"score": 1, "reasoning": "6.6 \times 10^{-34}, \frac{h}{p}, \theta = 30"}')
    assert data["reasoning"] == r"6.6 \times 10^{-34}, \frac{h}{p}, \theta = 30"


def test_replies_with_fences_prose_and_slips_are_repaired():
    assert mj.parse_model_json('Here is my grading:\n```json\n{"score": 1.5,}\n```')[0] == {"score": 1.5}
    assert mj.parse_model_json("{'diagram_found': False, 'visual_score': 0}")[0] == {"diagram_found": False,
                                                                                     "visual_score": 0}
    assert mj.parse_model_json('{"is_match": True, "confidence": 0.8}')[0]["is_match"] is True


def test_loose_text_is_not_a_reply():
    assert mj.parse_model_json("Score: 2 out of 3. The answer is good.") == (None, 0.0)
    assert mj.parse_model_json("") == (None, 0.0)


def test_yes_no_and_number_fields():
    assert mj.as_bool("true") is True and mj.as_bool("no") is False and mj.as_bool(None) is None
    assert mj.as_bool("maybe") is None
    assert mj.as_float("1.5 marks") == 1.5 and mj.as_float(True) is None and mj.as_float("n/a") is None


# ═══════════════════════════════════════════════════════════════════════════════
#  The paper (synthetic)
# ═══════════════════════════════════════════════════════════════════════════════

def _mcq(n, text, options, correct):
    return {"number": n, "type": "mcq", "marks": 1, "text": text, "options": options, "answer": {"correctOption": correct}}


SCIENCE = {"schema": "viaexam.paper/v1", "questions": [
    _mcq(1, "Two 4 μF capacitors joined in series have a capacitance of", ["8 μF", "4 μF", "2 μF", "1 μF"], 2),
    _mcq(2, "The SI unit of magnetic flux is", ["tesla", "weber", "henry", "farad"], 1),
    {"number": 3, "type": "numerical", "marks": 2,
     "text": "Calculate the de Broglie wavelength of a particle of momentum 3.3 × 10^-24 kg m s^-1.",
     "answer": {"text": "λ = h/p = 6.6 × 10^-34 / 3.3 × 10^-24 = 2.0 × 10^-10 m"}},
    {"number": 4, "type": "short_answer", "marks": 2,
     "text": "Find the current drawn from a 12 V battery by a 4 Ω resistor.",
     "answer": {"text": "I = V/R = 12/4 = 3 A"},
     "or": {"type": "group", "numbering": "roman", "marks": 2,
            "text": "A cell of emf 10 V and internal resistance 1 Ω drives a current of 2 A.",
            "parts": [
                {"type": "short_answer", "marks": 1, "text": "Find the external resistance.",
                 "answer": {"text": "R = E/I - r = 10/2 - 1 = 4 Ω"}},
                {"type": "short_answer", "marks": 1, "text": "Find the terminal voltage of the cell.",
                 "answer": {"text": "V = E - Ir = 10 - 2 × 1 = 8 V"}}]}},
    {"number": 5, "type": "short_answer", "marks": 3, "text": "State Gauss's law in electrostatics.",
     "answer": {"text": "The total electric flux through a closed surface is 1/ε0 times the charge enclosed by it."},
     "or": {"type": "short_answer", "marks": 3, "text": "State Coulomb's law of electrostatics.",
            "answer": {"text": "The force between two point charges is proportional to the product of the charges "
                               "and inversely proportional to the square of the distance between them."}}},
    {"number": 6, "type": "case_study", "numbering": "roman", "text": "Read the passage and answer the questions.",
     "passage": {"text": "A 2 μF capacitor is joined to a 10 V battery through two resistors."},
     "parts": [
         {"type": "mcq", "marks": 1, "text": "The charge on the capacitor is",
          "options": ["5 μC", "10 μC", "20 μC", "40 μC"], "answer": {"correctOption": 2}},
         {"type": "mcq", "marks": 1, "text": "The current through the resistors is",
          "options": ["0·1 A", "0·2 A", "0·4 A", "0·8 A"], "answer": {"correctOption": 1}},
         {"type": "group", "attemptAny": 1, "numbering": "alpha", "marks": 1, "parts": [
             {"type": "mcq", "marks": 1, "text": "The energy stored is",
              "options": ["50 μJ", "100 μJ", "200 μJ", "400 μJ"], "answer": {"correctOption": 1}},
             {"type": "mcq", "marks": 1, "text": "The time constant of the circuit is",
              "options": ["2 μs", "20 μs", "200 μs", "2 ms"], "answer": {"correctOption": 1}}]}]},
    {"number": 7, "type": "short_answer", "marks": 2,
     "text": "Write the chemical formula of the compound formed when hydrogen burns in oxygen.",
     "answer": {"text": "H₂O"}},
    {"number": 8, "type": "long_answer", "marks": 3, "text": "Explain how a p-n junction diode is forward biased.",
     "answer": {"text": "In forward bias the p-side is connected to the positive terminal of the battery and the "
                        "n-side to the negative terminal. The depletion layer becomes thinner, the barrier "
                        "potential decreases and majority carriers cross the junction, so a large current flows."}},
]}


def texts_of(sheet, paper=SCIENCE):
    roots = ps.parse_paper(copy.deepcopy(paper))
    segs = ps.segment_answers(roots, sheet)
    choices = ps.resolve_or_choices(roots, segs)
    return ps.texts_by_node(segs), choices, segs


def leaf(node_id, paper=SCIENCE):
    return ps.node_index(ps.parse_paper(copy.deepcopy(paper)))[node_id]


# ── 1. Labels ─────────────────────────────────────────────────────────────────

def test_q_bracket_number_dot_bracket_labels():
    sheet = ("Q) 3.) λ = h/p = 6.6 × 10^-34 / 3.3 × 10^-24 = 2.0 × 10^-10 m\n"
             "Q.) 7.) 2H2 + O2 → 2H2O\n"
             "Q) 8.) p-side to the positive terminal, n-side to the negative terminal")
    texts, _, segs = texts_of(sheet)
    assert texts["Q.3"].startswith("λ = h/p") and texts["Q.7"].startswith("2H2 + O2")
    assert texts["Q.8"].startswith("p-side")
    assert all(s.how == "label" for s in segs if s.node_id)
    # The plain-text paper reader has the same rule.
    assert p._question_header_match("Q) 25.) the answer") == ("Q.25", "the answer")
    assert p._question_header_match("Q.) 29.) i) A")[0] == "Q.29"


def test_working_that_starts_like_a_label_stays_in_its_answer():
    sheet = ("3) λ = h/p\nAns. 2.0 × 10^-10 m\n"
             "4) I = V/R\nAns: 3 A\n"
             "8) In forward bias q1 = p-side charge\nq1 = 2 μC and Q1/Q2 = 2/3 are not question numbers")
    texts, _, _ = texts_of(sheet)
    assert "Ans. 2.0 × 10^-10 m" in texts["Q.3"]       # not question 2
    assert "Ans: 3 A" in texts["Q.4"]                  # not question 3
    assert "Q1/Q2 = 2/3" in texts["Q.8"] and "Q.1" not in texts and "Q.2" not in texts
    for line in ("Ans: 12 V", "Ans. 2.34 × 10^-12 m", "Q1/Q2 = 2/3", "q1 = 2 μC"):
        assert p._question_header_match(line) is None, line
    assert p._question_header_match("Ans 5 A cell is a source of emf")[0] == "Q.5"


# ── 2. OR alternatives a) / b) when a side has parts ──────────────────────────

def test_or_alternatives_a_and_b_when_the_or_side_has_parts():
    sheet = ("4) a) I = V/R = 12/4 = 3 A\n"
             "b) i) R = E/I - r = 10/2 - 1 = 4 Ω\n"
             "ii) V = E - Ir = 10 - 2 = 8 V")
    texts, choices, _ = texts_of(sheet)
    assert texts["Q.4"].startswith("I = V/R")
    assert texts["Q.4.or.i"].startswith("R = E/I") and texts["Q.4.or.ii"].startswith("V = E - Ir")
    assert choices["Q.4"] == "both"                  # both attempted: the better one counts


def test_or_with_neither_side_answered_is_none():
    _, choices, _ = texts_of("3) λ = 2.0 × 10^-10 m")
    assert choices["Q.4"] == "none" and choices["Q.5"] == "none"


# ── 3. Objective answers: the student's own choice, or review ─────────────────

def test_mcq_choice_after_the_working():
    q = leaf("Q.1")
    working = "Series: 1/C = 1/4 + 1/4 = 1/2, so the equivalent capacitance comes out as C = 2 μF (C)."
    assert len(working) > 80 and ps.grade_objective(q, working).score == 1
    assert ps.grade_objective(q, "1/C = 1/2 so C = 2 μF. Hence the correct option is (c)").score == 1


def test_mcq_choice_by_its_value():
    q = leaf("Q.6.ii")                                 # options "0·1 A", "0·2 A", …
    assert ps.read_option_choice(q, "I = V/R = 2/10 = 0.2 A") == 1
    assert ps.grade_objective(q, "I = 0·2 A").score == 1


def test_an_unreadable_choice_gets_no_marks_and_a_review():
    for answer in ("Answer (", "(b) or (c)"):
        g = ps.grade_objective(leaf("Q.6.iii.a"), answer)
        assert g.score == 0 and g.confidence < 0.5 and "Could not read which option" in g.reasoning


# ═══════════════════════════════════════════════════════════════════════════════
#  End to end, with a fake model (no GPU)
# ═══════════════════════════════════════════════════════════════════════════════

CALLS = []
TEXT_REPLIES = []      # raw replies for the next written-answer calls, in order ("{marks}" = the part's marks)
VISUAL_REPLIES = []    # raw replies for the next diagram calls


def fake_generate(prompt, image_paths=None, max_new_tokens=1024):
    CALLS.append(prompt)
    if "MODEL ANSWER SHEET" in prompt or '"answers"' in prompt:
        return json.dumps({"answers": []})
    if '"is_match"' in prompt:
        return json.dumps({"is_match": True, "confidence": 0.9, "reasoning": "ok"})
    if '"found"' in prompt:
        return json.dumps({"found": False, "answer_text": "", "confidence": 0.0, "reasoning": "-"})
    if "Turn it into marking criteria" in prompt:
        return json.dumps({"criteria": []})
    if '"visual_score"' in prompt:
        if VISUAL_REPLIES:
            return VISUAL_REPLIES.pop(0)
        return json.dumps({"diagram_found": True, "visual_score": 1, "diagram_feedback": "Drawn and labelled."})
    if '"text_marks"' in prompt:
        return json.dumps({"text_marks": 1, "visual_marks": 0, "has_diagram": False})
    marks = float(re.search(r"Text Marks: ([\d.]+)", prompt).group(1))
    if TEXT_REPLIES:
        return TEXT_REPLIES.pop(0).replace("{marks}", f"{marks:g}")
    return json.dumps({"score": marks, "reasoning": "fake", "feedback": "Correct.", "strengths": [], "missing_concepts": []})


@pytest.fixture(autouse=True)
def fake_model(monkeypatch):
    CALLS.clear()
    TEXT_REPLIES.clear()
    VISUAL_REPLIES.clear()
    monkeypatch.setattr(p, "get_vl_model", lambda: (None, None))
    monkeypatch.setattr(p, "generate_with_vl", fake_generate)
    monkeypatch.setattr(p, "MARK_BY", "whole")      # this fake gives marks, not verdicts (test_marking_by_pieces.py)
    p._KEY_EXTRACTION_CACHE.clear()


def run(sheet, paper=SCIENCE, **kw):
    r = p.run_pipeline6("", "", sheet, student_id="s1", exam_id="e1", paper=copy.deepcopy(paper), **kw)
    return r, {q.questionId: q for q in r.questions}


def prompts_for(question_text):
    return [c for c in CALLS if "<STUDENT_ANSWER>" in c and question_text in c]


def searched():
    return [re.search(r"Question \((Q[^)]*)\)", c).group(1) for c in CALLS if '"found"' in c]


# ── 4. Model replies ──────────────────────────────────────────────────────────

def test_a_reply_with_latex_is_marked_from_its_json():
    TEXT_REPLIES.append(r'{"score": 1.5, "reasoning": "Uses \lambda = \frac{h}{p}; 6.6 \times 10^{-34} J s",'
                        r' "feedback": "Method right, \Delta in the unit.", "strengths": [], "missing_concepts": []}')
    _, q = run("3) By the de Broglie relation the wavelength is Planck's constant over momentum, about 2 × 10^-10 m")
    assert q["Q.3"].marks.obtained == 1.5 and q["Q.3"].method == "model"
    # The LaTeX survives the JSON repair whole, and is shown as on paper (\Delta → Δ).
    assert q["Q.3"].evaluation.feedback == "Method right, Δ in the unit."
    assert not any("grading failed" in x for x in q["Q.3"].reviewReasons)


def test_an_unreadable_reply_is_retried_then_sent_to_review():
    TEXT_REPLIES.extend(["Score: 2 out of 2. Well done."] * (1 + p.MAX_LLM_RETRIES))
    _, q = run("3) λ = h/p = 2.0 × 10^-10 m")
    assert q["Q.3"].status == "Needs Review" and q["Q.3"].marks.obtained == 0
    assert any("AI grading failed" in x for x in q["Q.3"].reviewReasons)
    attempts = prompts_for("de Broglie")
    assert len(attempts) == 1 + p.MAX_LLM_RETRIES
    assert "YOUR PREVIOUS REPLY COULD NOT BE READ" in attempts[-1]   # greedy decoding would repeat itself


def test_the_retry_after_an_unreadable_reply_is_used():
    TEXT_REPLIES.extend(["Score: 2", '{"score": 1, "reasoning": "half", "feedback": "Final unit missing."}'])
    _, q = run("3) λ = h/p = 2.0 × 10^-10")
    assert q["Q.3"].marks.obtained == 1 and q["Q.3"].status == "Partial"


def test_a_reply_without_marks_is_not_a_zero():
    TEXT_REPLIES.extend(['{"reasoning": "good", "feedback": "good"}'] * (1 + p.MAX_LLM_RETRIES))
    _, q = run("8) p-side to the positive terminal and n-side to the negative terminal")
    assert q["Q.8"].status == "Needs Review"


# ── 5. Diagrams ───────────────────────────────────────────────────────────────

OPTICS = {"schema": "viaexam.paper/v1", "questions": [
    {"number": 1, "type": "long_answer", "marks": 2,
     "text": "Draw a labelled ray diagram of an astronomical telescope in normal adjustment.",
     "answer": {"text": "Objective and eyepiece on a common principal axis; the final image is formed at infinity.",
                "markingScheme": "Diagram 1 mark, explanation 1 mark"}}]}


def _page(tmp_path, name):
    from PIL import Image
    path = tmp_path / f"{name}.png"
    Image.new("RGB", (40, 30), (255, 255, 255)).save(path)
    return str(path)


@pytest.mark.parametrize("reply, marks", [
    ('{"visual_score": 1, "diagram_feedback": "Correct."}', 0.0),                         # field left out
    ('{"diagram_found": false, "visual_score": 1}', 0.0),
    ('{"diagram_found": "false", "visual_score": 1}', 0.0),
    ('{"diagram_found": true, "visual_score": 1, "diagram_feedback": "Correct."}', 1.0),
])
def test_diagram_marks_only_for_a_drawing_the_model_found(tmp_path, reply, marks):
    VISUAL_REPLIES.append(reply)
    _, q = run("1. The objective and the eyepiece are on one axis and the final image is at infinity.",
               paper=OPTICS, student_page_images=[_page(tmp_path, "p1")])
    assert q["Q.1"].marks.visual_obtained == marks
    if not marks:
        assert any("Diagram not seen" in x for x in q["Q.1"].reviewReasons)


def test_the_diagram_prompt_does_not_prefill_found(tmp_path):
    run("1. The objective and the eyepiece are on one axis.", paper=OPTICS, student_page_images=[_page(tmp_path, "p1")])
    (prompt,) = [c for c in CALLS if '"visual_score"' in c]
    assert '"diagram_found": true' not in prompt and '"diagram_found": <true or false>' in prompt


# ── 6. Final values and key terms ─────────────────────────────────────────────

def test_full_marks_with_a_wrong_final_value_lose_the_final_mark():
    _, q = run("3) λ = h/p = 6.6 × 10^-34 / 3.3 × 10^-24 = 2.0 × 10^-12 m")    # wrong power of ten
    (prompt,) = prompts_for("de Broglie")
    assert "FINAL ANSWER CHECK" in prompt and "they DIFFER" in prompt and "Do NOT give full marks" in prompt
    # The (fake) model gave 2/2 anyway: the final-answer mark comes off in code …
    assert q["Q.3"].marks.obtained == 1
    assert "final-answer mark was not given" in q["Q.3"].evaluation.feedback
    # … and the teacher is asked to check the value on the sheet (the OCR may have misread it).
    assert any("final value differs" in x and "taken off" in x for x in q["Q.3"].reviewReasons)


def test_the_right_final_value_is_given_to_the_model():
    TEXT_REPLIES.append('{"score": 0, "reasoning": "no working", "feedback": "Show the steps."}')
    _, q = run("3) p = 3.3 × 10^-24, so λ = 2.0 × 10^-10 m")
    (prompt,) = prompts_for("de Broglie")
    assert "they MATCH" in prompt and "final-answer mark is earned" in prompt
    assert any("final value is the model answer's" in x for x in q["Q.3"].reviewReasons)


def test_physics_prompts_explain_the_notation():
    run("3) λ = h/p = 2.0 × 10^-10 m")
    assert "SCIENCE ANSWERS" in prompts_for("de Broglie")[0]
    assert "never with backslashes" in prompts_for("de Broglie")[0]


def test_a_zero_with_most_key_terms_goes_to_review():
    TEXT_REPLIES.append('{"score": 0, "reasoning": "not relevant", "feedback": "Not relevant."}')
    _, q = run("8) Forward bias: battery positive terminal joined to p side, negative terminal joined to n side. "
               "Depletion layer gets thinner, barrier potential falls, majority carriers move across the junction.")
    assert q["Q.8"].marks.obtained == 0
    assert any("key terms" in x for x in q["Q.8"].reviewReasons)


def test_a_chemical_formula_matches_in_any_notation():
    # The key says "H₂O": the student's "H2O" and the OCR's LaTeX are the same formula.
    for sheet in ("7) H2O", r"7) $\text{H}_2\text{O}$", "7) water, H_2O"):
        _, q = run(sheet)
        assert q["Q.7"].method == "exact_match" and q["Q.7"].marks.obtained == 2, sheet


# ── 3 and 8 end to end ────────────────────────────────────────────────────────

def test_an_unreadable_mcq_is_not_sent_to_the_model():
    _, q = run("6) i) Answer (\nii) I = 0·2 A")
    assert q["Q.6.i"].status == "Needs Review" and q["Q.6.i"].marks.obtained == 0
    assert q["Q.6.i"].method == "rule_mcq" and q["Q.6.ii"].marks.obtained == 1
    assert q["Q.6.i"].gradingConfidence < 0.5 and q["Q.6.ii"].gradingConfidence == 1.0
    assert not prompts_for("The charge on the capacitor is")


def test_choice_questions_are_not_searched():
    run("3) λ = 2.0 × 10^-10 m\n6) ii) (b)")
    asked = searched()
    assert not any(qid.startswith(("Q.1", "Q.2", "Q.6")) for qid in asked)


def test_or_with_neither_side_answered_says_so():
    _, q = run("3) λ = 2.0 × 10^-10 m")
    assert q["Q.5"].status == "Unanswered"
    assert q["Q.5.or"].counted is False
    assert "neither alternative was answered" in (q["Q.5.or"].notCountedReason + q["Q.5.or"].evaluation.feedback)
    assert "answered the other alternative" not in q["Q.5.or"].notCountedReason
