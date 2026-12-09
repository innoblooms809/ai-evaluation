"""Answers are placed by the QUESTION PAPER (its numbers, part labels and words), never by the model
answer — the label patterns and OCR slips seen on real Hindi and Maths sheets.

Run:  python -m pytest tests/test_mapping_by_paper.py -q
"""

import copy
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import paper_structure as ps  # noqa: E402


def texts_of(paper, sheet, **kw):
    roots = ps.parse_paper(copy.deepcopy(paper))
    segs = ps.segment_answers(roots, sheet, **kw)
    choices = ps.resolve_or_choices(roots, segs)
    return ps.texts_by_node(segs), choices, segs


# ── Hindi ─────────────────────────────────────────────────────────────────────

HINDI = {"questions": [
    {"number": 5, "type": "group", "text": "पद-परिचय लिखिए", "numbering": "roman", "attemptAny": 2, "parts": [
        {"type": "very_short_answer", "text": "सुरभि विद्यालय से अभी-अभी आई है ।", "marks": 1},
        {"type": "very_short_answer", "text": "बच्चे खुशी से खेल रहे हैं ।", "marks": 1},
    ]},
    {"number": 6, "type": "group", "text": "अलंकार पहचानकर लिखिए", "numbering": "roman", "attemptAny": 2, "parts": [
        {"type": "very_short_answer", "text": "वन शारदी चंद्रिका-चादर ओढ़े ।", "marks": 1},
        {"type": "very_short_answer", "text": "मुख्य गायक के चट्टान जैसे भारी स्वर का साथ ।", "marks": 1},
    ]},
    {"number": 8, "type": "group", "text": "किन्हीं दो प्रश्नों के उत्तर लिखिए", "numbering": "roman", "attemptAny": 2, "parts": [
        {"type": "short_answer", "text": "सूरदास के पद में 'गुर चाँटी ज्यों पागी' कहने से गोपियों की किस मनोदशा की अभिव्यक्ति होती है ?", "marks": 2},
        {"type": "short_answer", "text": "'राम-लक्ष्मण-परशुराम संवाद' के आधार पर लिखिए लक्ष्मण और श्री राम के वचनों में मुख्य अंतर क्या था ?", "marks": 2},
        {"type": "short_answer", "text": "'संगतकार' कविता में 'नौसिखिया' से क्या अभिप्राय है ?", "marks": 2},
    ]},
    {"number": 14, "type": "long_answer", "marks": 5,
     "text": "आप सार्वजनिक स्थानों पर कुछ लोगों को धूम्रपान करते देखते हैं । उनकी इस आदत से बच्चों पर बुरा असर पड़ता है । समाचार-पत्र के संपादक को पत्र लिखिए ।",
     "or": {"type": "long_answer", "marks": 5,
            "text": "आपके छोटे भाई ने आवासीय विद्यालय में प्रवेश लिया है । उसको मित्रों के चुनाव में सावधानी बरतने की सलाह देते हुए पत्र लिखिए ।"}},
]}


def test_ocr_misspelled_question_word_still_starts_the_question():
    # "प्रश्न" read as "परश्न" / "परश्चन": question 6's answers used to fall under question 5.
    sheet = "5) i) व्यक्तिवाचक संज्ञा\nii) भाववाचक संज्ञा\nपरश्न 6.\ni) मानवीकरण अलंकार।\nii) उपमा अलंकार।\nपरश्चन 8:\niii) नया सीखने वाला"
    texts, _, _ = texts_of(HINDI, sheet)
    assert texts["Q.5.i"] == "व्यक्तिवाचक संज्ञा"
    assert texts["Q.5.ii"] == "भाववाचक संज्ञा"
    assert texts["Q.6.i"] == "मानवीकरण अलंकार।"
    assert texts["Q.6.ii"] == "उपमा अलंकार।"
    assert texts["Q.8.iii"] == "नया सीखने वाला"


def test_section_heading_is_not_an_answer():
    texts, _, _ = texts_of(HINDI, "5) i) व्यक्तिवाचक संज्ञा\nii)\nखंड - ख (व्यावहारिक व्याकरण)\n6) i) उपमा")
    assert "Q.5.ii" not in texts
    assert texts["Q.6.i"] == "उपमा"


def test_wrong_part_label_is_corrected_by_the_question_paper():
    # The student wrote "i)" for the answer to (ii): its words are question (ii)'s.
    sheet = ("प्रश्न 8\ni) लक्ष्मण के वचन व्यंग्यपूर्ण और कठोर थे, इसके विपरीत श्री राम के वचन विनम्र और मधुर थे। "
             "राम शांत रहे पर लक्ष्मण ने परशुराम को चिढ़ाया।\niii) नौसिखिया का अर्थ है नया सीखने वाला।")
    texts, _, segs = texts_of(HINDI, sheet)
    assert "Q.8.i" not in texts
    assert texts["Q.8.ii"].startswith("लक्ष्मण के वचन")
    moved = [s for s in segs if s.node_id == "Q.8.ii"][0]
    assert moved.moved_from == "Q.8.i" and moved.how == "content"


def test_or_side_follows_the_content_when_the_label_says_i():
    # Hindi sheets label the second alternative "i)" too: the letter is about choosing friends (the OR).
    sheet = "प्रश्न 14.\ni) छोटे भाई को मित्रों के चुनाव में सावधानी रखने के लिए पत्र\nप्रिय छोटे भाई, अच्छे मित्र चुनना।"
    texts, choices, _ = texts_of(HINDI, sheet)
    assert choices["Q.14"] == "or"
    assert texts["Q.14.or"].startswith("छोटे भाई को मित्रों")


def test_hindi_words_are_compared_with_their_vowel_signs():
    toks = ps.content_tokens("लक्ष्मण के वचन, शिक्षक दिवस पर बधाई संदेश")
    assert "लकषमण" in toks and "शकषक" in toks and "सदश" in toks   # read whole, compared without matras
    assert ps.content_tokens("प्रश्न") == ps.content_tokens("परश्न") == []   # a stop word either way


# ── Uploaded key ──────────────────────────────────────────────────────────────

KEY_PAPER = {"questions": [
    {"number": 1, "type": "comprehension", "text": "गद्यांश पढ़कर उत्तर लिखिए", "passage": {"text": "..."},
     "numbering": "roman", "parts": [
         {"type": "mcq", "marks": 1, "options": ["कथन (I) और (II) सही हैं।", "केवल (II)", "कथन (I), (III) और (IV) सही हैं।", "केवल (IV)"],
          "text": "सही विकल्प चुनिए : (I) परिश्रम (II) अनुशासन (III) सहयोग (IV) निष्काम कर्म"},
         {"type": "short_answer", "marks": 2, "text": "चींटी 'निष्काम कर्म' की भावना का प्रतीक है, कैसे ?"},
     ]},
    {"number": 12, "type": "long_answer", "marks": 4, "text": "रक्तदान शिविर के प्रचार के लिए विज्ञापन लिखिए ।",
     "or": {"type": "long_answer", "marks": 4, "text": "शिक्षक दिवस पर अपने अध्यापक को बधाई संदेश लिखिए ।"}},
]}


def test_key_with_statement_numbers_and_option_labels():
    key = ("प्रश्न 1. अपठित गद्यांश\n(i) सही विकल्प — (C) कथन (I), (III) और (IV) सही हैं।\n"
           "(ii) चींटियाँ बिना फल की इच्छा किए मेहनत करती हैं।\n"
           "प्रश्न 12. विज्ञापन / बधाई संदेश\nविकल्प (i): रक्तदान शिविर का विज्ञापन — आइए, रक्तदान करें।\n"
           "विकल्प (ii): शिक्षक दिवस पर बधाई संदेश — आदरणीय गुरुजी, शुभकामनाएँ।")
    roots = ps.parse_paper(copy.deepcopy(KEY_PAPER))
    ps.apply_key_text(roots, key)
    idx = ps.node_index(roots)
    # "(IV)" is one of the question's statements, not part (iv): the key stays whole.
    assert idx["Q.1.i"].answer.text.endswith("(IV) सही हैं।")
    assert idx["Q.1.i"].answer.correct_option == 2
    assert idx["Q.1.ii"].answer.text.startswith("चींटियाँ")
    # The two alternatives of an OR question, labelled "विकल्प (i)" / "विकल्प (ii)".
    assert "रक्तदान" in idx["Q.12"].answer.text and "बधाई" not in idx["Q.12"].answer.text
    assert idx["Q.12.or"].answer.text.startswith("शिक्षक दिवस")


# ── Maths ─────────────────────────────────────────────────────────────────────

def _mcq(n):
    return {"number": n, "type": "mcq", "text": f"Question {n}", "options": ["w", "x", "y", "z"], "marks": 1,
            "answer": {"correctOption": 2}}


MATHS = {"questions": [_mcq(n) for n in range(1, 11)] + [
    {"number": 11, "type": "short_answer", "marks": 2, "text": r"Show that f(x) = \dfrac{\cos x}{\pi/2 - x} is continuous at x = \pi/2.",
     "or": {"type": "short_answer", "marks": 2, "text": "Find whether f(x) = x - 1 for x < 2 and 2x - 3 for x >= 2 is differentiable at x = 2."}},
    {"number": 12, "type": "short_answer", "marks": 3, "text": "Let A = R - {3}. Show that f(x) = (x-2)/(x-3) is one-one and onto.",
     "or": {"type": "short_answer", "marks": 3, "text": "Show that the relation R = {(x, y) : x - y divisible by n} is an equivalence relation."}},
    {"number": 13, "type": "short_answer", "marks": 3,
     "text": r"If A = \begin{bmatrix} 3 & 2 & 0 \\ 1 & 4 & 0 \\ 0 & 0 & 5 \end{bmatrix}, then compute A^{2} - 7A + 10I."},
    {"number": 14, "type": "short_answer", "marks": 3, "text": r"If xy = e^{x - y}, then find \dfrac{dy}{dx}."},
    {"number": 15, "type": "case_study", "text": "Read the case study.", "passage": {"text": "A box ..."}, "numbering": "roman", "parts": [
        {"type": "short_answer", "marks": 1, "text": "Write the equations representing the dimensions as AX = B."},
        {"type": "short_answer", "marks": 1, "text": "Find if A^{-1} exists."},
        {"type": "group", "attemptAny": 1, "numbering": "alpha", "parts": [
            {"type": "short_answer", "marks": 2, "text": "Find A^{-1}."},
            {"type": "short_answer", "marks": 2, "text": "Find A^{2} + 7I."},
        ]},
    ]},
]}


def test_mcq_run_with_dot_bracket_and_out_of_order_numbers():
    # "1.) D" left ") D" (not readable as an option); "9.) C" after "10.)" was read as a list item.
    sheet = "1.) D\n2.) B\n10.) C\n3.) A\n9.) C"
    texts, _, _ = texts_of(MATHS, sheet)
    assert [texts[f"Q.{n}"] for n in (1, 2, 3, 9, 10)] == ["D", "B", "A", "C", "C"]
    roots = ps.parse_paper(copy.deepcopy(MATHS))
    assert ps.grade_objective(ps.node_index(roots)["Q.9"], texts["Q.9"]).score == 1   # marked by rule


def test_or_sides_labelled_a_and_b():
    sheet = ("Q11(a). Put h = pi/2 - x, then cos x = sin h\nQ11(b) LHL = 1, RHL = 1, so f is continuous\n"
             "12 a) f(x1) = f(x2) gives x1 = x2, so f is one-one\n(b) Reflexive: x - x = 0 is divisible by n")
    texts, choices, _ = texts_of(MATHS, sheet)
    assert texts["Q.11"].startswith("Put h") and texts["Q.11.or"].startswith("LHL")
    assert texts["Q.12"].startswith("f(x1)") and texts["Q.12.or"].startswith("Reflexive")
    assert choices["Q.11"] == "both" and choices["Q.12"] == "both"


def test_label_written_inside_a_formula():
    sheet = "15) The conditions give l + b - h = 3\n$$\\text{ ii) } |A| = 8 \\neq 0$$\niii) cofactors: A^{-1} = (1/8) adj A"
    texts, _, _ = texts_of(MATHS, sheet)
    assert texts["Q.15.i"].startswith("The conditions give")   # text under "15)" before "(ii)" is part (i)
    assert texts["Q.15.ii"].startswith("|A| = 8")
    assert texts["Q.15.iii.a"].startswith("cofactors")           # the "attempt any one" part it answers


def test_lost_question_number_is_found_by_the_question_text():
    # The OCR read "13." as "Ex.": question 13's answer ran on inside question 12's.
    sheet = ("12 a) Let f(x1) = f(x2). Then (x1-2)/(x1-3) = (x2-2)/(x2-3)\nwhich gives x1 = x2, so f is one-one\n"
             "Onto: y = (x-2)/(x-3) gives x = (3y-2)/(y-1)\nHence f is onto.\n"
             "Ex. A^2 = [[11, 14, 0], [7, 18, 0], [0, 0, 25]]\n7A = [[21, 14, 0], [7, 28, 0], [0, 0, 35]]\n"
             "So A^2 - 7A + 10I = 0\n14. xy = e^(x-y), take logs: ln x + ln y = x - y")
    texts, _, segs = texts_of(MATHS, sheet)
    assert texts["Q.12"].endswith("Hence f is onto.")
    assert texts["Q.13"].startswith("Ex. A^2")
    assert [s for s in segs if s.node_id == "Q.13"][0].how == "content"
    assert texts["Q.14"].startswith("xy = e^(x-y)")


def test_the_model_answer_is_not_used_to_place_answers():
    # Same sheet, the model answers swapped between questions: the placement does not change.
    paper = copy.deepcopy(MATHS)
    for q, key in ((12, "A^2 - 7A + 10I = 0 by direct multiplication"), (13, "f is one-one and onto")):
        paper["questions"][q - 1]["answer"] = {"text": key}
    sheet = "12 a) f is one-one and onto since x = (3y-2)/(y-1)\n13. A^2 - 7A + 10I = 0"
    texts, _, _ = texts_of(paper, sheet)
    assert texts["Q.12"].startswith("f is one-one")
    assert texts["Q.13"].startswith("A^2 - 7A")
