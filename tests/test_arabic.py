"""Arabic papers: what students write on an Arabic paper is read and marked like the rest.

An Arabic paper ("language": "ar") prints options and parts (أ) (ب) (ج), second-level parts
(1) (2), questions س1, True/False as صح / خطأ and OR as أو. Students copy those labels and often
write Arabic-Indic digits (١ ٢ ٣). These tests check every reader in paper_structure.py and a
full pipeline run with a fake model (no GPU).

Run:  python -m pytest tests/test_arabic.py -q
"""

import copy
import json
import os
import re
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import paper_structure as ps  # noqa: E402
import pipeline6 as p  # noqa: E402

AR_PAPER = {
    "schema": "viaexam.paper/v1",
    "language": "ar",
    "questions": [
        {"number": 1, "type": "mcq", "text": "أي العضيات تُعد مصنع الطاقة في الخلية؟",
         "options": ["النواة", "الميتوكوندريا", "الرايبوسوم", "جهاز جولجي"], "marks": 1,
         "answer": {"correctOption": 1}},
        {"number": 2, "type": "true_false", "text": "تصنع النباتات غذاءها بعملية البناء الضوئي.", "marks": 1,
         "answer": {"trueFalse": True}},
        {"number": 3, "type": "fill_in_the_blank", "text": "الصبغة الخضراء في الأوراق هي ______.", "marks": 1,
         "answer": {"text": "الكلوروفيل"}},
        {"number": 4, "type": "match", "text": "صِل كل حيوان بموطنه:",
         "match": {"left": ["الأسد", "السمكة", "النسر"], "right": ["الماء", "السماء", "الغابة"]}, "marks": 3,
         "answer": {"matchKey": [2, 0, 1]}},
        {"number": 5, "type": "group", "text": "أجب عن اثنين مما يلي:", "numbering": "alpha", "attemptAny": 2,
         "parts": [
             {"type": "short_answer", "text": "عرّف الخلية.", "marks": 2,
              "answer": {"text": "الخلية هي الوحدة الأساسية للتركيب والوظيفة في الكائن الحي."}},
             {"type": "group", "text": "سمِّ العضية", "numbering": "roman", "parts": [
                 {"type": "very_short_answer", "text": "التي تصنع البروتين.", "marks": 1, "answer": {"text": "الرايبوسوم"}},
                 {"type": "very_short_answer", "text": "التي تخزن الماء.", "marks": 1, "answer": {"text": "الفجوة"}},
             ]},
             {"type": "short_answer", "text": "ما الخاصية الأسموزية؟", "marks": 2,
              "answer": {"text": "انتقال الماء عبر غشاء شبه منفذ."}},
         ]},
        {"number": 6, "type": "long_answer", "text": "اشرح دورة الماء في الطبيعة.", "marks": 5,
         "answer": {"text": "يتبخر الماء ثم يتكاثف في السحب ثم يهطل مطرًا ويتجمع في الأنهار والبحار."},
         "or": {"type": "long_answer", "text": "اشرح دورة الكربون.", "marks": 5,
                "answer": {"text": "تنتقل ذرات الكربون بين الغلاف الجوي والنباتات والحيوانات عبر البناء الضوئي والتنفس."}}},
        {"number": 7, "type": "assertion_reason", "assertion": "تشرق الشمس من الشرق.",
         "reason": "تدور الأرض من الغرب إلى الشرق.", "marks": 1, "answer": {"correctOption": 0}},
    ],
}

# A student's sheet as the OCR returns it: Arabic-Indic digits, Arabic labels, an ordinal heading.
AR_STUDENT = """س١: (ب)
س٢: صح
س٣: الكلوروفيل
س٤: ١ - ج ، ٢ - أ ، ٣ - ب
السؤال الخامس
(أ) الخلية وحدة التركيب الأساسية في الكائن الحي ووظيفته
(ب)
(١) الرايبوسوم
(٢) الفجوة
س٦ أو
تنتقل ذرات الكربون بين الغلاف الجوي والنباتات والحيوانات عبر البناء الضوئي والتنفس
س٧: أ
"""


def roots():
    return ps.parse_paper(copy.deepcopy(AR_PAPER))


# ── Paper ──────────────────────────────────────────────────────────────────────

def test_arabic_paper_keeps_latin_ids_and_prints_arabic_labels():
    r = roots()
    idx = ps.node_index(r)
    assert [n.id for n in ps.leaves(r)] == ["Q.1", "Q.2", "Q.3", "Q.4", "Q.5.a", "Q.5.b.i", "Q.5.b.ii", "Q.5.c",
                                             "Q.6", "Q.6.or", "Q.7"]
    assert all(n.lang == "ar" for n in ps.leaves(r))
    assert idx["Q.5.b.ii"].path_label == "5 (ب) (2)"
    assert idx["Q.6.or"].path_label == "6 أو"
    assert ps.option_label(idx["Q.1"], 1) == "(ب)"
    assert "(ب) الميتوكوندريا" in ps.question_text(idx["Q.1"])
    assert ps.model_answer_text(idx["Q.1"]) == "الإجابة الصحيحة: (ب) الميتوكوندريا"
    assert ps.model_answer_text(idx["Q.2"]) == "صح"
    assert "(صح أم خطأ)" in ps.question_text(idx["Q.2"])
    assert ps.question_text(idx["Q.7"]).count("الادعاء (أ)") >= 1


def test_language_values():
    assert ps.paper_language("ar") == ps.paper_language("ar-SA") == ps.paper_language("Arabic") == "ar"
    assert ps.paper_language(None) == ps.paper_language("en") == ps.paper_language("hi") == "en"
    english = ps.parse_paper({"questions": [{"type": "group", "parts": [{"text": "x", "marks": 1}]}]})
    assert english[0].children[0].label == "(a)" and english[0].lang == "en"


# ── Readers ────────────────────────────────────────────────────────────────────

def test_digits_and_labels():
    assert ps.clean_ocr_markdown("س٣: ١٢٣ و ۴۵") == "س3: 123 و 45"
    assert ps.latinize_labels("(ب) الرايبوسوم") == "(b) الرايبوسوم"
    assert ps.latinize_labels(")ج( الماء") == "(c) الماء"           # brackets as an RTL OCR may order them
    assert ps.latinize_labels("د- النسر") == "d) النسر"
    assert ps.latinize_labels("5ب") == "5b"
    assert ps.latinize_labels("5 و 6") == "5 و 6"                    # "and", not part (و)
    assert ps.latinize_labels("بالماء (البحر)") == "بالماء (البحر)"   # words are left alone
    assert ps.latinize_labels("plain english (b)") == "plain english (b)"


def test_option_choice():
    q1 = ps.node_index(roots())["Q.1"]
    for written, want in [("ب", 1), ("(ب)", 1), ("ب- الميتوكوندريا", 1), ("الإجابة: (ج)", 2), ("د", 3),
                          ("(أ) النواة", 0), ("الميتوكوندريا", 1), ("ميتوكوندريا", 1), ("(b)", 1)]:
        assert ps.read_option_choice(q1, written) == want, written
    assert ps.read_option_choice(q1, "(أ) أو (ب)") is None            # two options picked
    assert ps.read_option_choice(q1, "و") is None                      # only four options
    q7 = ps.node_index(roots())["Q.7"]
    assert ps.read_option_choice(q7, "أ") == 0
    assert ps.read_option_choice(q7, "ج") == 2
    assert ps.read_option_choice(q1, "ج: (د)") == 3                     # "ج:" is "answer:"


def test_true_false():
    for written, want in [("صح", True), ("صحيح", True), ("العبارة صحيحة", True), ("صواب", True),
                          ("خطأ", False), ("خطا", False), ("خاطئة", False), ("غلط", False),
                          ("غير صحيحة", False), ("ليست صحيحة لأن …", False), ("✓", True), ("(✗)", False),
                          ("True", True), ("सही", True), ("الماء", None)]:
        assert ps.read_true_false(written) is want, written


def test_match_pairs():
    q4 = ps.node_index(roots())["Q.4"]
    assert ps.read_match_pairs(q4, "١ - ج ، ٢ - أ ، ٣ - ب") == {0: 2, 1: 0, 2: 1}
    assert ps.read_match_pairs(q4, "1 ← (ج)، 2 ← (أ)، 3 ← (ب)") == {0: 2, 1: 0, 2: 1}
    assert ps.read_match_pairs(q4, "الأسد - الغابة، السمكة - الماء، النسر - السماء") == {0: 2, 1: 0, 2: 1}


def test_answer_label_is_a_whole_word():
    assert ps._strip_answer_label("الإجابة: الماء") == "الماء"
    assert ps._strip_answer_label("ج: الماء") == "الماء"
    assert ps._strip_answer_label("جذر النبات") == "جذر النبات"      # ج is the word's own letter
    assert ps._strip_answer_label("answering machine") == "answering machine"


def test_blanks_spelling_variants():
    q3 = ps.node_index(roots())["Q.3"]
    for written in ["الكلوروفيل", "الكلوروفيلُ", "الكلوروفيل."]:
        g = ps.grade_objective(q3, written)
        assert g is not None and g.score == 1, written
    assert ps._blank_matches("مدرسة", "مدرسه")                        # ة / ه
    assert ps._blank_matches("إنسان", "انسان")                         # hamza on the alef


# ── The student's sheet ───────────────────────────────────────────────────────

def test_segments_arabic_sheet():
    r = roots()
    segs = ps.segment_answers(r, AR_STUDENT)
    got = ps.texts_by_node(segs)
    assert got["Q.1"] == "(ب)"                      # the student's own text, not "(b)"
    assert got["Q.2"] == "صح"
    assert got["Q.4"].startswith("1 - ج")
    assert got["Q.5.a"].startswith("الخلية وحدة")
    assert got["Q.5.b.i"] == "الرايبوسوم"           # (١) under a part the paper numbers (1) (2)
    assert got["Q.5.b.ii"] == "الفجوة"
    assert got["Q.6.or"].startswith("تنتقل ذرات الكربون")
    assert got["Q.7"] == "أ"
    assert ps.resolve_or_choices(r, segs)["Q.6"] == "or"


def test_part_letter_with_dash_is_not_a_question_number():
    # "ج- 5 سم" is part (ج) answered "5 cm", not "answer to question 5".
    paper = {"language": "ar", "questions": [
        {"number": 1, "type": "group", "text": "احسب:", "parts": [
            {"type": "short_answer", "text": "أ", "marks": 1}, {"type": "short_answer", "text": "ب", "marks": 1},
            {"type": "short_answer", "text": "ج", "marks": 1}]},
        {"number": 5, "type": "short_answer", "text": "عرّف الكثافة.", "marks": 2},
    ]}
    r = ps.parse_paper(paper)
    got = ps.texts_by_node(ps.segment_answers(r, "س1\nأ) 3 سم\nب) 4 سم\nج- 5 سم\nس5: الكتلة لكل وحدة حجم"))
    assert got["Q.1.c"] == "5 سم"
    assert got["Q.5"] == "الكتلة لكل وحدة حجم"


def test_uploaded_arabic_key():
    data = copy.deepcopy(AR_PAPER)
    for q in data["questions"]:
        q.pop("answer", None)
    r = ps.parse_paper(data)
    key = "ج١: (ب)\nج٢: خطأ\nج٤: ١-ج، ٢-أ، ٣-ب\nج٧: الإجابة الصحيحة: (د)"
    applied = ps.apply_key_text(r, key)
    idx = ps.node_index(r)
    assert idx["Q.1"].answer.correct_option == 1
    assert idx["Q.2"].answer.true_false is False
    assert idx["Q.4"].answer.match_key == [2, 0, 1]
    assert idx["Q.7"].answer.correct_option == 3
    assert set(applied) >= {"Q.1", "Q.2", "Q.4", "Q.7"}


def test_rule_feedback_in_arabic():
    idx = ps.node_index(roots())
    g = ps.grade_objective(idx["Q.1"], "ج")
    assert g.score == 0 and g.feedback == "إجابة غير صحيحة. الإجابة الصحيحة هي (ب)."
    g = ps.grade_objective(idx["Q.2"], "خطأ")
    assert g.score == 0 and g.feedback == "إجابة غير صحيحة. العبارة صح."
    g = ps.grade_objective(idx["Q.4"], "١ - ج ، ٢ - أ ، ٣ - ب")
    assert g.score == 3 and g.feedback == "جميع الأزواج صحيحة."
    # An English paper still says it in English.
    en = ps.parse_paper({"questions": [{"type": "mcq", "options": ["x", "y"], "marks": 1, "answer": {"correctOption": 0}}]})
    assert ps.grade_objective(en[0], "(b)").feedback == "Incorrect option. The correct answer is (a)."


# ── Full pipeline run, fake model ─────────────────────────────────────────────

PROMPTS = []


def _ar_words(text):
    return set(re.findall(r"[ء-ي]{3,}", ps.fold_arabic(text or "")))


def fake_generate(prompt, image_paths=None, max_new_tokens=1024):
    PROMPTS.append(prompt)
    if "MODEL ANSWER SHEET" in prompt or '"answers"' in prompt:
        return json.dumps({"answers": []})
    if '"is_match"' in prompt:
        return json.dumps({"is_match": True, "confidence": 0.9, "reasoning": "ok"})
    if '"found"' in prompt:
        return json.dumps({"found": False, "answer_text": "", "confidence": 0.0, "reasoning": "-"})
    if '"visual_score"' in prompt:
        return json.dumps({"visual_score": 0, "diagram_feedback": "", "labels_correct": [], "labels_missing": []})
    if '"text_marks"' in prompt:
        return json.dumps({"text_marks": 1, "visual_marks": 0, "has_diagram": False})
    marks = float(re.search(r"Text Marks: ([\d.]+)", prompt).group(1))
    student = re.search(r"<STUDENT_ANSWER>\n(.*)\n</STUDENT_ANSWER>", prompt, re.DOTALL).group(1)
    m = re.search(r"MODEL ANSWER:\n(.*?)\n\nRUBRIC:", prompt, re.DOTALL)
    model = m.group(1) if m else ""
    overlap = len(_ar_words(student) & _ar_words(model)) / max(len(_ar_words(model)), 1)
    return json.dumps({"score": marks if overlap >= 0.3 else 0.0, "reasoning": "fake", "feedback": "ملاحظة",
                       "strengths": [], "missing_concepts": []})


@pytest.fixture
def fake_model(monkeypatch):
    PROMPTS.clear()
    monkeypatch.setattr(p, "get_vl_model", lambda: (None, None))
    monkeypatch.setattr(p, "generate_with_vl", fake_generate)
    monkeypatch.setattr(p, "MARK_BY", "whole")      # this fake gives marks, not verdicts (test_marking_by_pieces.py)
    p._KEY_EXTRACTION_CACHE.clear()


def test_pipeline_marks_an_arabic_sheet(fake_model):
    r = p.run_pipeline6("", "", AR_STUDENT, student_id="s1", exam_id="e1", paper=copy.deepcopy(AR_PAPER))
    q = {x.questionId: x for x in r.questions}
    assert q["Q.1"].method == "rule_mcq" and q["Q.1"].marks.obtained == 1
    assert q["Q.1"].evaluation.feedback == "إجابة صحيحة."
    assert q["Q.2"].method == "rule_true_false" and q["Q.2"].marks.obtained == 1
    assert q["Q.3"].method == "rule_blank" and q["Q.3"].marks.obtained == 1
    assert q["Q.4"].method == "rule_match" and q["Q.4"].marks.obtained == 3
    assert q["Q.7"].method == "rule_assertion_reason" and q["Q.7"].marks.obtained == 1
    assert q["Q.5.a"].marks.obtained == 2 and q["Q.5.a"].method == "model"   # a paraphrase: the model marks it
    assert q["Q.5.b.i"].marks.obtained == 1 and q["Q.5.b.ii"].marks.obtained == 1
    assert q["Q.5.b.ii"].label == "5 (ب) (2)"
    assert q["Q.5.c"].counted is False                       # attempt any 2
    assert r.orChoices["Q.6"] == "or" and q["Q.6.or"].marks.obtained == 5 and q["Q.6"].counted is False
    assert r.summary.obtainedMarks == r.summary.totalMarks == 1 + 1 + 1 + 3 + 4 + 5 + 1
    # Model-marked parts are told to write their feedback in Arabic.
    marking = [c for c in PROMPTS if "<STUDENT_ANSWER>" in c]
    assert marking and all("LANGUAGE: The paper is in Arabic" in c for c in marking)


def test_english_paper_prompt_has_no_language_rule(fake_model):
    from tests.test_paper_structure import PAPER, STUDENT
    p.run_pipeline6("", "", STUDENT, student_id="s1", exam_id="e1", paper=copy.deepcopy(PAPER))
    assert not any("LANGUAGE:" in c for c in PROMPTS)


# ── All 28 letters ──────────────────────────────────────────────────────────────

ABJAD = ["أ", "ب", "ج", "د", "هـ", "و", "ز", "ح", "ط", "ي", "ك", "ل", "م", "ن",
         "س", "ع", "ف", "ص", "ق", "ر", "ش", "ت", "ث", "خ", "ذ", "ض", "ظ", "غ"]


def test_all_28_letters_are_printed():
    # The same list, in the same order, as the paper builder prints (paperLocale.ts).
    assert ps.ARABIC_LABEL_LETTERS == ABJAD and len(set(ABJAD)) == 28
    for i, letter in enumerate(ABJAD):
        assert ps.part_token(i, "alpha", "ar")[1] == f"({letter})"
    assert ps.part_token(8, "alpha", "ar") == ("i", "(ط)")      # the id stays Latin
    assert ps.part_token(2, "roman", "ar") == ("iii", "(3)")


def test_ninth_and_later_letters_are_read():
    # Ten parts; (ح) has sub-parts printed (1) (2). "(ط)" after them is part 9, not (ح)(i).
    parts = [{"type": "short_answer", "text": f"جزء {i + 1}", "marks": 1} for i in range(10)]
    parts[7] = {"type": "group", "text": "جزء 8", "numbering": "roman",
                "parts": [{"type": "short_answer", "text": "x", "marks": 1}, {"type": "short_answer", "text": "y", "marks": 1}]}
    r = ps.parse_paper({"language": "ar", "questions": [{"number": 1, "type": "group", "text": "أجب", "parts": parts}]})
    sheet = "س1\n(ح)\n(١) الأول\n(٢) الثاني\n(ط) التاسع\nي- العاشر"
    got = ps.texts_by_node(ps.segment_answers(r, sheet))
    assert got["Q.1.h.i"] == "الأول" and got["Q.1.h.ii"] == "الثاني"
    assert got["Q.1.i"] == "التاسع"
    assert got["Q.1.j"] == "العاشر"


def test_options_beyond_the_eighth():
    q = ps.parse_paper({"language": "ar", "questions": [
        {"number": 1, "type": "mcq", "text": "اختر", "options": [f"خيار {i + 1}" for i in range(12)], "marks": 1,
         "answer": {"correctOption": 10}}]})[0]
    assert ps.read_option_choice(q, "(ي)") == 9
    assert ps.read_option_choice(q, "ك") == 10
    assert ps.read_option_choice(q, "ل- خيار 12") == 11
    assert ps.option_label(q, 10) == "(ك)"
    g = ps.grade_objective(q, "ك")
    assert g.score == 1 and g.feedback == "إجابة صحيحة."
