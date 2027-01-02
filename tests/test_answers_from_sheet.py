"""The student's answer is what is on the sheet, found by the question paper — never the model answer.

End-to-end through pipeline6 with a fake model that misbehaves the way the real one did on the
GDMIS Hindi / Maths sheets: asked to find a student's answer it returns the model answer, the
question, or the prompt's own placeholder. None of that may be marked.

Run:  python -m pytest tests/test_answers_from_sheet.py -q
"""

import copy
import json
import os
import re
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pipeline6 as p  # noqa: E402

CALLS = []
SEARCH_REPLY = {}     # question id → what the fake "search" returns as the student's answer


def fake_generate(prompt, image_paths=None, max_new_tokens=1024):
    CALLS.append(prompt)
    if '"found"' in prompt:                                    # Stage 2b search
        qid = re.search(r"Question \((Q[^)]*)\)", prompt).group(1)
        text = SEARCH_REPLY.get(qid, "")
        return json.dumps({"found": bool(text), "answer_text": text, "confidence": 0.9 if text else 0.0, "reasoning": "-"})
    if '"is_match"' in prompt:
        return json.dumps({"is_match": True, "confidence": 0.9, "reasoning": "ok"})
    if '"answers"' in prompt:
        return json.dumps({"answers": []})
    if '"text_marks"' in prompt:
        return json.dumps({"text_marks": 1, "visual_marks": 0, "has_diagram": False})
    marks = float(re.search(r"Text Marks: ([\d.]+)", prompt).group(1))
    student = re.search(r"<STUDENT_ANSWER>\n(.*)\n</STUDENT_ANSWER>", prompt, re.DOTALL).group(1)
    words = set(re.findall(r"[a-z]{4,}", student.lower()))
    score = marks if len(words) >= 3 else 0.0
    feedback = "Incorrect: the key point is missing." if "WRONGFEEDBACK" in student else "fine"
    return json.dumps({"score": score, "reasoning": "fake", "feedback": feedback, "strengths": [], "missing_concepts": []})


@pytest.fixture(autouse=True)
def fake_model(monkeypatch):
    CALLS.clear()
    SEARCH_REPLY.clear()
    monkeypatch.setattr(p, "get_vl_model", lambda: (None, None))
    monkeypatch.setattr(p, "generate_with_vl", fake_generate)
    monkeypatch.setattr(p, "MARK_BY", "whole")      # this fake gives marks, not verdicts (test_marking_by_pieces.py)
    p._KEY_EXTRACTION_CACHE.clear()


PAPER = {"schema": "viaexam.paper/v1", "questions": [
    {"number": 1, "type": "mcq", "text": "Pick one", "options": ["w", "x", "y", "z"], "marks": 1, "answer": {"correctOption": 2}},
    {"number": 2, "type": "mcq", "text": "Pick another", "options": ["w", "x", "y", "z"], "marks": 1, "answer": {"correctOption": 1}},
    {"number": 3, "type": "short_answer", "marks": 3, "text": "Explain how the water cycle works.",
     "answer": {"text": "Water evaporates from the sea, condenses into clouds and falls back as rain."}},
    {"number": 4, "type": "group", "text": "Answer any two.", "numbering": "roman", "attemptAny": 2, "parts": [
        {"type": "short_answer", "marks": 2, "text": "Why do leaves look green in sunlight?",
         "answer": {"text": "Leaves contain chlorophyll which reflects green light."}},
        {"type": "short_answer", "marks": 2, "text": "Which gas do plants take in for photosynthesis?",
         "answer": {"text": "Plants take in carbon dioxide."}},
        {"type": "short_answer", "marks": 2, "text": "Name the process by which plants lose water vapour through leaves.",
         "answer": {"text": "Transpiration."}},
    ]},
    {"number": 5, "type": "short_answer", "marks": 2, "text": "What is the capital of France?",
     "answer": {"text": "Paris is the capital of France."}},
]}


def run(sheet, paper=PAPER):
    r = p.run_pipeline6("", "", sheet, student_id="s1", exam_id="e1", paper=copy.deepcopy(paper))
    return r, {q.questionId: q for q in r.questions}


def searched():
    return [re.search(r"Question \((Q[^)]*)\)", c).group(1) for c in CALLS if '"found"' in c]


def test_the_model_answer_returned_by_the_search_is_not_marked():
    # Q3 has no number on the sheet; asked to find it, the model "finds" the model answer.
    SEARCH_REPLY["Q.3"] = "Water evaporates from the sea, condenses into clouds and falls back as rain."
    r, q = run("1.) C\n2.) B\n4. (i) Leaves have chlorophyll that reflects green light\n(ii) carbon dioxide gas\n5. Paris")
    assert "Q.3" in searched()
    assert q["Q.3"].studentAnswer == "" and q["Q.3"].marks.obtained == 0
    assert q["Q.3"].method != "near_verbatim"


def test_the_question_or_the_prompt_example_returned_by_the_search_is_not_marked():
    SEARCH_REPLY["Q.3"] = "the exact extracted student answer text"
    SEARCH_REPLY["Q.5"] = "What is the capital of France?"
    r, q = run("1.) C\n2.) B\n4. (i) chlorophyll reflects green light\n(ii) carbon dioxide")
    assert q["Q.3"].studentAnswer == "" and q["Q.5"].studentAnswer == ""
    assert q["Q.3"].marks.obtained == 0 and q["Q.5"].marks.obtained == 0


def test_a_search_reply_is_replaced_by_the_students_own_words():
    sheet = ("1.) C\n2.) B\nThe sun heats water in the sea so it evaporats, then it forms cloud and comes down as rain.\n"
             "4. (i) chlorophyll reflects green light\n(ii) carbon dioxide\n5. Paris")
    # The model "corrects" the student's spelling; the student's own words are what get marked.
    SEARCH_REPLY["Q.3"] = "The sun heats water in the sea so it evaporates, then it forms clouds and comes down as rain."
    r, q = run(sheet)
    assert q["Q.3"].studentAnswer.startswith("The sun heats water in the sea so it evaporats")
    assert q["Q.3"].answerSource == "search"
    assert any("AI search" in x for x in q["Q.3"].reviewReasons)


def test_parts_left_blank_and_attempt_any_extras_are_not_searched():
    sheet = "1.) C\n2.) B\n3. Water evaporates and makes clouds that rain.\n4. (i) chlorophyll reflects green light\n(ii) carbon dioxide\n5.)"
    r, q = run(sheet)
    asked = searched()
    assert "Q.4.iii" not in asked          # "attempt any two": (i) and (ii) are answered
    assert "Q.5" not in asked              # "5.)" written, nothing after it
    assert q["Q.5"].status == "Unanswered" and q["Q.4.iii"].counted is False


def test_mcq_after_a_dot_bracket_is_marked_by_rule_and_a_misread_letter_is_flagged():
    r, q = run("1.) C\n2.) E\n3. Water evaporates and makes clouds that rain.")
    assert q["Q.1"].method == "rule_mcq" and q["Q.1"].marks.obtained == 1
    assert q["Q.2"].method == "rule_mcq" and q["Q.2"].marks.obtained == 0
    assert q["Q.2"].needsReview and any("not one of this question's options" in x for x in q["Q.2"].reviewReasons)


def test_a_corrected_label_is_explained_to_the_teacher():
    # "(i)" written for the answer to (ii): marked as (ii), and the teacher is told why.
    r, q = run("1.) C\n4. (i) Plants take in carbon dioxide gas from the air for photosynthesis in their leaves.")
    assert q["Q.4.ii"].studentAnswer.startswith("Plants take in carbon dioxide")
    assert q["Q.4.ii"].answerSource == "content"
    assert any("labelled this answer 4 (i)" in x for x in q["Q.4.ii"].reviewReasons)
    assert q["Q.4.i"].studentAnswer == ""


def test_feedback_that_contradicts_the_marks_is_flagged():
    r, q = run("1.) C\n3. Water evaporates rises cools condenses falls WRONGFEEDBACK")
    assert q["Q.3"].marks.obtained == 3
    assert any("feedback says the answer is wrong" in x for x in q["Q.3"].reviewReasons)


def test_hindi_answers_are_marked_by_meaning_and_get_hindi_feedback():
    paper = {"questions": [{"number": 1, "type": "short_answer", "marks": 2,
                            "text": "चींटी 'निष्काम कर्म' की भावना का प्रतीक है, कैसे ?",
                            "answer": {"text": "चींटियाँ बिना फल की इच्छा किए लगातार मेहनत करती हैं।"}}]}
    run("प्रश्न 1. चीतियों बना किसी फल की इच्छा करि लगाता मँहमत करती हैं।", paper)
    prompt = next(c for c in CALLS if "<STUDENT_ANSWER>" in c)
    assert "HINDI ANSWER READ BY OCR" in prompt and "simple Hindi" in prompt


def test_the_search_is_shown_the_question_but_never_the_model_answer():
    run("1.) C\n2.) B\n4. (i) chlorophyll\n(ii) carbon dioxide\n5. Paris")
    for c in CALLS:
        if '"found"' in c or '"is_match"' in c:
            assert "Water evaporates from the sea" not in c and "Model Answer" not in c
