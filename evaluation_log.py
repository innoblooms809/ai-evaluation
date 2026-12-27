"""Local inspection of the nine evaluation stages. Never serialize the request or images."""
from __future__ import annotations

import logging
import re
from typing import Any

import log_files
import paper_structure as ps

logger = logging.getLogger("pipeline6.inspect")
SHOW_TEXT = log_files.env_flag("EVAL_LOG_TEXT", False)

STAGES = {
    "exam_cache_loader": "1 | Question tree and model answers",
    "student_ocr_normalizer": "2 | Student OCR after cleanup",
    "rubric_preprocessor": "3 | Marking plan",
    "hybrid_answer_mapper": "4 | Answer mapping",
    "mapping_validator": "5 | Mapping checks",
    "evidence_selector": "6 | Evidence for grading",
    "parallel_evaluator": "7 | Grading",
    "score_aggregator": "8 | Marks before choice rules",
    "response_builder": "9 | Counted marks and teacher review",
}


def safe(value: Any) -> str:
    """Keep each entry on its own line, including untrusted text from the sheet."""
    return re.sub(r"[\x00-\x1f\x7f-\x9f\u2028\u2029]", " ", str(value))


def _text(label, value):
    if not SHOW_TEXT or not value:
        return ""
    # Retain the lines of a table or a long answer, always indented as quoted text.
    return "\n      " + label + " | " + "\n        | ".join(safe(s) for s in str(value).splitlines())


def _tree(out):
    roots = out.get("paper_roots") or []
    answers = out["model_answers"]
    sources = out.get("key_sources", {})

    def key(qid):
        answer = answers.get(qid)
        source = sources.get(qid, "provided" if answer else "missing")
        return f" | key {source}", _text("Model answer", answer)

    for root in roots:
        for node in ps.walk(root):
            rule = f" | attempt any {node.attempt_any} of {len(node.children)}" if node.attempt_any else ""
            heading = f"{'  ' * node.depth}{node.id} | {node.type} | {ps.computed_marks(node):g} marks{rule}"
            source, answer = key(node.id) if node.is_leaf else ("", "")
            yield (heading + source + _text("Question", ps.question_text(node, with_parent=False))
                   + _text("Passage", node.passage) + answer)
    if not roots:
        for q in out["questions"]:
            parent = f" | parent {q.parent_question_id}" if q.parent_question_id else ""
            source, answer = key(q.question_id)
            yield (f"{q.question_id} | {q.max_marks:g} marks{parent}{source}"
                   + _text("Question", q.question_text) + answer)


def _mapping(state, out):
    for q in state["questions"]:
        qid = q.question_id
        sig = out["signal_map"].get(qid, {})
        place = out["placement"].get(qid, {})
        answer = out["aligned_texts"].get(qid, "")
        if qid in out.get("or_skip_ids", []):
            method = "other OR option selected"
        elif qid in out["blank_ids"] and not answer:
            method = "label left blank"
        elif sig.get("unresolved"):
            method = "UNRESOLVED after search"
        elif not answer:
            method = "no match"
        elif sig.get("targeted_page"):
            method = "nearby page image"
        elif sig.get("whole_sheet_fallback"):
            method = "whole sheet image" if sig.get("read_from_image") else "whole sheet text"
        elif sig.get("llm_fallback"):
            method = "text search"
        elif place.get("recovered_heading"):
            method = "recovered heading"
        else:
            method = place.get("how") or ("label" if sig.get("s_number") else "position or content")
        source = place.get("renumbered_from") or place.get("moved_from")
        span = sig.get("pages") or []
        page = "-".join(dict.fromkeys(str(n) for n in span if n > 0)) or "unknown"
        yield (f"{qid} | {method}" + (f" from {source}" if source else "")
               + f" | page {page} | confidence {out['confidence_map'].get(qid, 0):.2f}"
               + _text("Student answer", answer))
    for piece in out["unplaced_text"]:
        yield f"UNPLACED writing | page {piece['page']}" + _text("Text", piece["text"])


def _lines(name, state, out, page_texts):
    if name == "exam_cache_loader":
        yield from _tree(out)
    elif name == "student_ocr_normalizer":
        raw = page_texts(state.get("student_answer_text", ""))
        clean = page_texts(out["clean_student"])
        for number in sorted(raw.keys() | clean.keys()):
            body = clean.get(number, "")
            status = f"{len(raw.get(number, ''))} input characters | "
            status += f"{len(body)} after cleanup" if body else "no usable text after cleanup"
            yield f"Page {number} | {status}" + _text("OCR", body)
    elif name == "rubric_preprocessor":
        for qid, r in out["rubric_allocations"].items():
            line = f"{qid} | text {r.text_marks:g} + diagram {r.visual_marks:g} | {r.allocation_source}"
            if r.plan and SHOW_TEXT:
                line += _text("Criteria", "\n".join(f"{c.marks:g} marks | {c.describe()}" for c in r.plan.criteria))
            yield line
    elif name == "hybrid_answer_mapper":
        yield from _mapping(state, out)
    elif name == "mapping_validator":
        for message in out["validation_warnings"]:
            yield "Warning | " + safe(message)
        for qid, note in out["mapping_reviews"].items():
            yield f"{qid} | CHECK | {safe(note)}"
        if not out["validation_warnings"] and not out["mapping_reviews"]:
            yield "No additional mapping warnings"
    elif name == "evidence_selector":
        for ev in out["evidence_packets"]:
            yield (f"{ev.question_id} | source {ev.answer_source or 'none'} | key {ev.key_source or 'none'}"
                   f" | image pages {ev.student_pages} | cut off pages {ev.cut_off_pages}"
                   f" | uncertain words {len(ev.unsure_words)}"
                   + _text("Check", ev.skip_reason or ev.placement_note or ev.no_drawing_reason)
                   + _text("Uncertain", ", ".join(ev.unsure_words)))
    elif name == "parallel_evaluator":
        for item in out["aggregated_results"]:
            t, v = item.text_result, item.visual_result
            yield (f"{item.question_id} | {item.status} | {item.final_score:g}/{item.final_max_marks:g}"
                   f" | text {t.score:g} ({t.method}) | diagram {v.score:g}"
                   + _text("Feedback", t.feedback or t.reasoning)
                   + _text("Missing", ", ".join(t.missing_concepts))
                   + _text("Diagram", v.diagram_feedback or v.skip_reason))
    elif name == "score_aggregator":
        results = state["aggregated_results"]
        yield f"{len(results)} parts scored. Agent 9 applies OR and best-answer rules."
    elif name == "response_builder":
        result = out["final_response"]
        for root in result.tree:
            marks = root["marks"]
            choice = result.orChoices.get(root["id"])
            yield (f"{root['id']} | section {marks['obtained']:g}/{marks['maximum']:g}"
                   + (f" | selected {choice}" if choice else ""))
        for item in result.questions:
            counted = "COUNTED" if item.counted else "EXCLUDED"
            line = f"{item.questionId} | {counted} | {item.marks.obtained:g}/{item.marks.maximum:g}"
            if item.notCountedReason:
                line += " | " + safe(item.notCountedReason)
            if item.needsReview:
                line += " | CHECK" + _text("Review", "\n".join(item.reviewReasons))
            if item.counted and (item.needsReview or item.marks.obtained < item.marks.maximum):
                line += _text("Question", item.questionText)
                line += _text("Expected", item.expectedAnswer or "[no text key]")
                line += _text("Received", item.studentAnswer or "[no mapped text]")
                line += _text("Feedback", item.evaluation.feedback)
            for c in (item.criteria if SHOW_TEXT else ()):
                line += _text(f"{c.awarded:g}/{c.maxMarks:g}", f"{c.label} - {c.reason}")
            yield line
        s = result.summary
        yield (f"FINAL | {s.obtainedMarks:g}/{s.totalMarks:g} ({s.percentage:g}%) | grade {s.grade}"
               f" | teacher review {result.review.needsReview if result.review else 0} | evaluation {result.evaluationId}")


def stage(name, state, out, seconds, page_texts):
    """Log only selected fields. Failure to inspect an output must never affect its marks."""
    if not logger.isEnabledFor(logging.INFO):
        return
    try:
        prefix = f"[run {safe(state.get('session_id', '-'))}] [Agent {STAGES[name]}]"
        logger.info("%s finished in %.2fs", prefix, seconds)
        for line in _lines(name, state, out, page_texts):
            logger.info("%s %s", prefix, line)
    except Exception as exc:
        logger.warning("Could not format %s log (%s)", name, type(exc).__name__)
