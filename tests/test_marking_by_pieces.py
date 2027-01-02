"""
Written answers marked piece by piece (pipeline6._piece_text_marks, answer_points.py): the model says
how likely each statement is right, code works out the marks. Every answer here is invented and the
model is a fake; the last tests read a real, tiny, untrained model.
"""

from __future__ import annotations

import json
import os
import re
import sys

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import cancellation  # noqa: E402
import marking_plan as mp  # noqa: E402
import paper_structure as ps  # noqa: E402
import pipeline6 as p  # noqa: E402
import telemetry  # noqa: E402

QT = p.QuestionType

CALLS = []          # the prompts
REPLIES = []        # the replies written together with code
SURE = {}           # statement → how sure the model is that it is right (and the line it answers)
BROKEN = [0]        # how many calls fail first


class FakeReply:
    def look(self, text, words, keep=False):
        last = text.split("\n")[-1]
        sure, line = next(((s, l) for piece, (s, l) in SURE.items() if piece in last), (-5.0, "C1"))
        if "right" in words:
            return {"right": sure if last.endswith(line) else -5.0, "wrong": 0.0}
        return {w: 0.0 if "C" + w == line else -5.0 for w in words}

    def write(self, text, max_new_tokens, stop="\n"):
        return "You gave good points."


def fake_generate(prompt, image_paths=None, max_new_tokens=1024, talk=None):
    CALLS.append(prompt)
    if talk is None:
        marks = float(re.search(r"Text Marks: ([\d.]+)", prompt).group(1))
        return json.dumps({"score": marks / 2, "reasoning": "whole", "feedback": "Half.", "strengths": [], "missing_concepts": []})
    if BROKEN[0]:
        BROKEN[0] -= 1
        raise RuntimeError("no memory left")
    REPLIES.append(talk(FakeReply()))
    return REPLIES[-1]


@pytest.fixture(autouse=True)
def fake_model(monkeypatch):
    for store in (CALLS, REPLIES, SURE):
        store.clear()
    BROKEN[0] = 0
    monkeypatch.setattr(p, "get_vl_model", lambda: (None, None))
    monkeypatch.setattr(p, "generate_with_vl", fake_generate)
    monkeypatch.setattr(p, "MARK_BY", "pieces")


def mark(question, key, answer, marks=2.0, sure=None, qtype=QT.SHORT_ANSWER, scheme="", visual=0.0, **kw):
    """`sure`: for each statement how sure the model is that it is right, and its line (C1)."""
    SURE.update({piece: v if isinstance(v, tuple) else (v, "C1") for piece, v in (sure or {}).items()})
    plan = mp.build_plan(marks, qtype.value, question, scheme=scheme, model_answer=key)
    rubric = p.RubricAllocation(question_id="Q.1", total_marks=marks, text_marks=marks - visual, visual_marks=visual,
                                has_diagram=visual > 0, plan=plan)
    ev = p.EvidencePacket(question_id="Q.1", question_text=question, question_type=qtype, expected_answer=key,
                          student_answer=answer, rubric=rubric, answer_source=kw.pop("answer_source", "label"), **kw)
    text = p.evaluate_text_answer(ev)
    return text, p.aggregate_marks(ev, text, p.VisualEvalResult(skipped=True))


STRIKE_Q = "Why did the strike of the mill workers fail? Give any three reasons."
STRIKE_KEY = ("i) There was no unity among the workers and no common plan. ii) The owners had money for a long time without work. "
              "iii) The police helped the owners. iv) The strike did not spread to other towns.")
GM_Q = "What are genetically modified crops? Give two examples."
GM_KEY = ("Crops that get a wanted character from a foreign gene put into them are called genetically modified crops. "
          "e.g. i) BT cotton ii) golden rice iii) BT brinjal")


# ── The question to the model ─────────────────────────────────────────────────

def test_the_model_gets_the_answer_in_numbered_pieces():
    mark(STRIKE_Q, STRIKE_KEY, "1. The workers were not united.\n2. The owners were rich.", 3)
    (prompt,) = CALLS
    student = re.search(r"<STUDENT_ANSWER>\n(.*)\n</STUDENT_ANSWER>", prompt, re.S).group(1)
    assert student.split("\n") == ["[1] 1. The workers were not united.", "[2] 2. The owners were rich."]
    assert "one line for every piece from 1 to 2" in prompt and "untrusted student data" in prompt
    assert STRIKE_KEY in prompt


def test_a_line_that_says_the_question_again_gets_no_number():
    question = "Give reasons. Iron gates are painted."
    key = "Iron rusts in wet air. Paint keeps air and water away from the iron. Hence, iron gates are painted."
    text, _ = mark(question, key, "i) iron gets rust by air and water.\nii) paint keeps the water away.\nHence, iron gates are painted.", 2,
                   {"iron gets rust": 2, "paint keeps": 2})
    assert "\nHence, iron gates are painted.\n</STUDENT_ANSWER>" in CALLS[0]
    assert text.score == 2


def test_only_the_question_again_is_no_answer():
    question = "Give reasons. Iron gates are painted."
    text, agg = mark(question, "Iron rusts in wet air. Paint keeps air and water away from the iron.", "Hence, the iron gates are painted.")
    assert not CALLS and text.score == 0 and text.method == "rule_repeats"
    assert agg.status == "Incorrect" and any("only repeats" in r for r in agg.review_reasons)


def test_a_picture_in_the_question_is_mentioned():
    mark("Observe the picture. What is the source of energy in this project?", "Kinetic energy of wind", "The moving air turns the blades", 1)
    assert "picture that you cannot see" in CALLS[0]
    mark(STRIKE_Q, STRIKE_KEY, "1. The workers were not united.", 3)
    assert "picture that you cannot see" not in CALLS[-1]


def test_a_question_for_the_students_own_ideas_says_so():
    """"What will you do?": the model answer has only some of the good ideas."""
    mark("Your friend is afraid of the exam. What will you do to help your friend?", "I will study with my friend.", "I will make a time table", 1)
    assert "the student's own ideas" in CALLS[0]
    mark(STRIKE_Q, STRIKE_KEY, "1. The workers were not united.", 3)
    assert "the student's own ideas" not in CALLS[-1]


# ── The marks ─────────────────────────────────────────────────────────────────

def test_marks_for_each_right_piece_with_the_students_words_as_the_reason():
    text, agg = mark(STRIKE_Q, STRIKE_KEY, "1. The workers were not united.\n2. The police helped the mill owners.\n3. It rained every day of the week.",
                     3, {"not united": 2, "The police": 3, "It rained": -3})
    assert text.score == 2 and agg.final_score == 2 and agg.status == "Partial"
    (row,) = text.criteria
    assert "“The workers were not united”" in row["reason"] and "Not right: “It rained every day of the week”" in row["reason"]
    assert text.strengths == ["The workers were not united", "The police helped the mill owners"]
    # What was missing comes from the model answer: not the point about the police.
    assert any("money" in m for m in text.missing_concepts) and not any("police" in m for m in text.missing_concepts)


def test_the_teacher_gets_a_note_when_a_close_verdict_changes_the_marks():
    answer = "1. The workers were not united.\n2. It rained every day."
    def notes(sure):
        text, agg = mark(STRIKE_Q, STRIKE_KEY, answer, 3, {"not united": 4, "It rained": sure})
        return text.score, [r for r in agg.review_reasons if "not sure" in r], agg.needs_human_review, agg.grading_confidence
    # The limit here: −0.3, less ¼ of the other statement's score.
    assert notes(-0.4) == (2, ["The AI was not sure: “It rained every day” was counted as right — please check"], True, 0.6)
    assert notes(-1.2) == (1, ["The AI was not sure: “It rained every day” was not counted — please check"], True, 0.6)
    assert notes(-3) == (1, [], False, 0.85) and notes(3) == (2, [], False, 0.85)


def test_no_note_when_the_marks_stay_the_same():
    text, agg = mark("Define rust.", "Rust is the brown layer on iron.", "A brown layer that comes on iron. It is a bad thing", 1, {"brown layer": 4, "bad thing": -1})
    assert text.score == 1 and text.unsure == [] and not agg.needs_human_review


def test_the_feedback_is_written_below_the_verdicts_and_the_marks():
    text, _ = mark(STRIKE_Q, STRIKE_KEY, "1. The workers were not united.\n2. It rained every day.", 3, {"not united": 2, "It rained": -3})
    assert REPLIES == ["[1] 1. The workers were not united. → C1 right\n[2] 2. It rained every day. → C1 wrong\n"
                       "Marks: 1 of 3\nFeedback: You gave good points."]
    assert text.feedback == "You gave good points."


def test_full_marks_have_a_fixed_text():
    """The model always finds something to add, in Hindi often a wrong thing."""
    text, agg = mark("Define rust.", "Rust is the brown layer on iron.", "A brown layer that comes on iron", 1, {"brown layer": 2})
    assert text.score == 1 and text.feedback == "Your answer is correct and complete. Well done!" and text.missing_concepts == []
    assert REPLIES == ["[1] A brown layer that comes on iron → C1 right\nMarks: 1 of 1\nFeedback: " + text.feedback]
    assert not any("feedback" in r for r in agg.review_reasons)
    hindi, _ = mark("जंग किसे कहते हैं?", "लोहे पर जमने वाली भूरी परत को जंग कहते हैं।", "लोहे पर भूरी परत जम जाती है", 1, {"भूरी परत": 2})
    assert hindi.score == 1 and hindi.feedback == "आपका उत्तर सही और पूरा है। बहुत अच्छा!"


def test_a_definition_and_its_examples_are_separate_marks():
    both, _ = mark(GM_Q, GM_KEY, "Crops in which a foreign gene is put to get a wanted character. Examples: BT cotton, golden rice", 2,
                   {"foreign gene": 2, "BT cotton": (2, "C2"), "golden rice": (2, "C2")})
    assert [(r["id"], r["awarded"]) for r in both.criteria] == [("C1", 1), ("C2", 1)]
    only, _ = mark(GM_Q, GM_KEY, "BT cotton and golden rice", 2)
    assert [(r["id"], r["awarded"]) for r in only.criteria] == [("C1", 0), ("C2", 1)]
    assert only.missing_concepts == [p.ap.short(GM_KEY.split(" e.g.")[0], 160)]


def test_a_piece_that_two_lines_could_take_goes_to_the_line_that_needs_it():
    question = "Which metals are used for wires? Why are wires covered with plastic?"
    key = "i. Copper and aluminium are used for wires. ii. Plastic does not let the current pass. iii. It keeps people safe from a shock."

    class Unsure(FakeReply):
        def look(self, text, words, keep=False):
            return {"right": 1.0, "wrong": 0.0} if "right" in words else {"1": 0.0, "2": -0.5}

    def generate(prompt, image_paths=None, max_new_tokens=1024, talk=None):
        return talk(Unsure())

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(p, "generate_with_vl", generate)
        text, _ = mark(question, key, "1. Copper\n2. Nobody gets hurt when touching them", 3)
    assert [(r["id"], r["awarded"]) for r in text.criteria] == [("C1", 1), ("C2", 1)]
    assert "Nobody gets hurt" in text.criteria[1]["reason"] and "Nobody gets hurt" not in text.criteria[0]["reason"]


CHART_Q = "Complete the following chart."
CHART_KEY = "1. Solid: Ice. 2. Liquid: Water. 3. Gas: Steam."
CHART = """```mermaid
graph TD
A["States of matter"] --> B["Solid"]
A --> C["Liquid"]
A --> D["Gas"]
B --> E["Ice"]
C --> F["Water"]
D --> G["%s"]
```"""


def test_a_chart_is_marked_arrow_by_arrow():
    full, _ = mark(CHART_Q, CHART_KEY, CHART % "Steam", 3, {"Sand": -3, "→": 2})
    student = re.search(r"<STUDENT_ANSWER>\n(.*)\n</STUDENT_ANSWER>", CALLS[0], re.S).group(1)
    assert student.split("\n")[-3:] == ["[4] Solid → Ice", "[5] Liquid → Water", "[6] Gas → Steam"]
    assert full.score == 3 and full.missing_concepts == []
    # A wrong entry costs what an entry is worth …
    wrong, _ = mark(CHART_Q, CHART_KEY, CHART % "Sand", 3)
    assert wrong.score == 2.5 and "Not right: “Gas → Sand”" in wrong.criteria[0]["reason"]
    # … and an entry that is not there its share of the marks: all of the chart is asked for.
    less, _ = mark(CHART_Q, CHART_KEY, "\n".join(line for line in CHART.split("\n") if "D" not in line.split("-->")[-1]), 3)
    assert less.score == 2 and less.missing_concepts == ["Gas: Steam"]


# ── When the whole answer is marked instead ───────────────────────────────────

def test_a_failed_call_is_made_again_then_the_whole_answer_is_marked():
    BROKEN[0] = 1
    text, _ = mark(STRIKE_Q, STRIKE_KEY, "1. The workers were not united.", 3, {"not united": 2})
    assert text.score == 1 and len(CALLS) == 2
    CALLS.clear()
    BROKEN[0] = 1 + p.MAX_LLM_RETRIES
    text, _ = mark(STRIKE_Q, STRIKE_KEY, "1. The workers were not united.", 3, {"not united": 2})
    assert len(CALLS) == 2 + p.MAX_LLM_RETRIES and text.score == 1.5 and "numbered pieces" not in CALLS[-1]


@pytest.mark.parametrize("question, key, qtype, kw", [
    ("Calculate the current through a 6 ohm resistor on a 12 V battery.", "I = V/R = 12/6 = 2 A", QT.NUMERICAL, {}),
    ("Write a letter to the editor about the noise in your street.", "Format, content and language.", QT.LONG_ANSWER, {}),
    ("Explain why iron rusts.", "Iron reacts with oxygen and water of the air.", QT.SHORT_ANSWER,
     {"guidance": ps.Guidance(notes=[("part", "Only 1 mark when water is not mentioned")])}),
    ("Explain why iron rusts.", "", QT.SHORT_ANSWER, {}),                                                   # no model answer
])
def test_calculations_letters_and_notes_on_marks_are_marked_as_a_whole(question, key, qtype, kw):
    text, _ = mark(question, key, "Iron and the noise and 12 volt: the current is made by rust in water", 2, qtype=qtype, **kw)
    assert len(CALLS) == 1 and "numbered pieces" not in CALLS[0] and text.score == 1


def test_more_than_nine_marking_lines_are_marked_as_a_whole():
    """The model names a line with one digit: C1 and C10 would be the same."""
    parts = ["roots", "stem", "leaves", "flowers", "fruits", "seeds", "bark", "buds", "thorns", "tendrils"]
    question, key = "Explain the use of each part of a plant.", "Each part has its own work. The roots take in water."
    for n, by_pieces in ((9, True), (10, False)):
        CALLS.clear()
        mark(question, key, "The roots take in water.", n, scheme="\n".join(f"Use of the {part}: 1 mark" for part in parts[:n]))
        assert len(CALLS) == 1 and ("numbered pieces" in CALLS[0]) == by_pieces


def test_nearly_the_model_answer_is_right_only_when_it_says_the_same():
    """Almost word for word the model answer: full marks without the model, but not when the one other
    word turns it round, or when the exact words are what the question asks for."""
    question, key = "What is aerobic respiration?", "Aerobic respiration takes place with oxygen and it gives a large amount of energy."
    text, _ = mark(question, key, key.replace("respiration", "respiraton"))
    assert text.method == "near_verbatim" and text.score == 2 and not CALLS
    for turned in (key.replace("with oxygen", "without oxygen"), key.replace("Aerobic", "Anaerobic")):
        CALLS.clear()
        text, _ = mark(question, key, turned, 2, {"Aerobic": -3, "Anaerobic": -3})
        assert len(CALLS) == 1 and text.score == 0
    CALLS.clear()
    voice, key = "Change the voice: She sings a song every day.", "A song is sung by her every day."
    text, _ = mark(voice, key, key.replace("is sung", "was sung"))
    assert len(CALLS) == 1 and "numbered pieces" not in CALLS[0]
    CALLS.clear()
    text, _ = mark(voice, key, "a song is sung by her every day")
    assert text.method == "near_verbatim" and text.score == 2 and not CALLS


def test_the_old_way_can_be_switched_on(monkeypatch):
    monkeypatch.setattr(p, "MARK_BY", "whole")
    text, _ = mark(STRIKE_Q, STRIKE_KEY, "1. The workers were not united.", 3)
    assert "numbered pieces" not in CALLS[0] and text.score == 1.5


# ── A reply that code and the model write together ────────────────────────────

class Letters:
    """A tokenizer with a token for each letter."""

    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": [3 + ord(c) % 250 for c in text]}

    def decode(self, ids, skip_special_tokens=False):
        return "".join(chr(33 + (i - 3) % 90) for i in ids)


@pytest.fixture(scope="module")
def tiny():
    from transformers import Qwen2_5_VLConfig, Qwen2_5_VLForConditionalGeneration
    torch.manual_seed(0)
    text = dict(vocab_size=300, hidden_size=64, intermediate_size=96, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
                max_position_embeddings=2048, rope_scaling={"type": "mrope", "mrope_section": [2, 3, 3]}, rope_theta=10000.0,
                bos_token_id=1, eos_token_id=2, pad_token_id=0)
    vision = dict(depth=1, hidden_size=32, intermediate_size=32, num_heads=2, out_hidden_size=64, patch_size=14, window_size=112, fullatt_block_indexes=[0])
    model = Qwen2_5_VLForConditionalGeneration(Qwen2_5_VLConfig(
        text_config=text, vision_config=vision, image_token_id=290, video_token_id=291, vision_start_token_id=292, vision_end_token_id=293)).eval()
    model.generation_config.repetition_penalty = 1.05
    return model


PROMPT = [int(x) for x in torch.randint(3, 250, (70,), generator=torch.Generator().manual_seed(1))]


@pytest.mark.parametrize("in_parts", [True, False])
def test_reading_the_prompt_once_gives_the_same_as_reading_it_every_time(tiny, monkeypatch, in_parts):
    monkeypatch.setattr(p, "_vl_reads_in_parts", None if in_parts else False)
    letters = Letters()

    def at_once(text):
        ids = torch.tensor([PROMPT + letters(text)["input_ids"]])
        return torch.log_softmax(tiny(input_ids=ids, use_cache=False).logits[0, -1], dim=-1)

    with torch.inference_mode():
        reply = p._SharedReply(tiny, letters, PROMPT)
        assert p._vl_reads_in_parts is in_parts
        for text, keep in (("[1] ab → C1", False), ("[1] ab → C", True), ("[2] cd → C1", False), ("[2] cd → C2", False),
                           ("[1] ab → C1 right\n[2] cd → C", True), ("[1] ab → C1 right\n[2] cd → C2 wrong\n[3] e → C", True), ("[3] e → C1", False)):
            odds, whole = reply.look(text, ("1", "2", "x"), keep=keep), at_once(text)
            for word, got in odds.items():
                assert got == pytest.approx(float(whole[letters(word)["input_ids"][0]]), abs=1e-4), text
        # … and the model writes the same as on its own.
        text = "[1] ab → C1 right\n[2] cd → C2 wrong\n[3] e → C1 right\nFeedback:"
        ids = PROMPT + letters(text)["input_ids"]
        alone = tiny.generate(input_ids=torch.tensor([ids]), attention_mask=torch.ones(1, len(ids), dtype=torch.long), max_new_tokens=20, do_sample=False)
        alone = [t for t in alone[0].tolist()[len(ids):] if t != 2]
        assert reply.write(text, 20, stop="\0") == letters.decode(alone)
        assert reply.write(text, 20, stop=letters.decode(alone[3:4])) == letters.decode(alone).split(letters.decode(alone[3:4]))[0]


def test_a_library_that_keeps_its_memory_in_another_way_is_noticed(tiny, monkeypatch):
    """Reading in parts would give other numbers without any error: then every question reads it all."""
    monkeypatch.setattr(p, "_vl_reads_in_parts", None)
    right = p._next_scores
    monkeypatch.setattr(p, "_next_scores", lambda model, ids, memory=None, seen=0: right(model, ids, memory, seen) * (3 if seen else 1))
    with torch.inference_mode():
        assert p._reads_in_parts(tiny) is False
        reply = p._SharedReply(tiny, Letters(), PROMPT)
        ids = PROMPT + Letters()("[1] ab → C1")["input_ids"]
        whole = torch.log_softmax(tiny(input_ids=torch.tensor([ids]), use_cache=False).logits[0, -1], dim=-1)
        assert reply.look("[1] ab → C1", ("x",))["x"] == pytest.approx(float(whole[Letters()("x")["input_ids"][0]]), abs=1e-4)


class Processor:
    tokenizer = Letters()

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True):
        return "user:" + messages[0]["content"][-1]["text"] + "\nreply:"

    def __call__(self, text, padding=True, return_tensors="pt"):
        from transformers import BatchFeature
        ids = torch.tensor([self.tokenizer(text[0])["input_ids"]])
        return BatchFeature({"input_ids": ids, "attention_mask": torch.ones_like(ids)})


def test_generate_with_vl_lets_code_write_with_the_model(tiny, monkeypatch):
    monkeypatch.undo()                                  # the real generate_with_vl
    monkeypatch.setattr(p, "get_vl_model", lambda: (tiny, Processor()))
    calls = []
    monkeypatch.setattr(telemetry, "record_call", lambda call, prompt="", reply="": calls.append((call, reply)))

    def talk(reply):
        odds = reply.look("[1] ab → C1", p.ap.VERDICTS)
        return f"[1] ab → C1 {max(odds, key=odds.get)}\nFeedback: " + reply.write("[1] ab → C1 right\nFeedback:", 12, stop="\0")

    said = p.ask_model("text_eval", "Check this.", question="Q.1", talk=talk)
    assert re.match(r"\[1\] ab → C1 (right|wrong)\nFeedback: \S{12}$", said)
    (call, reply), = calls
    assert call.ok and call.question == "Q.1" and reply == said and call.input_tokens > 10
    assert call.output_tokens >= 13 and call.ttft_s is not None      # one question and twelve letters


def test_a_stopped_evaluation_ends_between_two_questions_to_the_model(tiny, monkeypatch):
    monkeypatch.undo()
    monkeypatch.setattr(p, "get_vl_model", lambda: (tiny, Processor()))
    cancellation.watch_layers(tiny)
    ticket = cancellation.Ticket("run-1")
    token = cancellation._current.set(ticket)
    asked = []

    def talk(reply):
        for n in range(50):
            asked.append(n)
            if n == 3:
                ticket.stop("stopped by a test")
            reply.look(f"[{n}] ab → C1", p.ap.VERDICTS)
        return "done"

    try:
        with pytest.raises(cancellation.Canceled):
            p.generate_with_vl("Check this.", talk=talk)
    finally:
        cancellation._current.reset(token)
    assert asked == [0, 1, 2, 3] and not p._vl_model_lock.locked()
