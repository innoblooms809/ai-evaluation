"""Synthetic booklet layouts. No saved exam records, model downloads or network calls."""
import json

import pytest

import paper_structure as ps
import pipeline6 as p


def part(text):
    return {"text": text, "type": "short_answer", "marks": 1}


def group(*children, numbering="alpha", take=None):
    return {"type": "group", "parts": list(children), "numbering": numbering, "attemptAny": take}


def roots():
    return ps.parse_paper({"questions": [
        dict(group(group(part("Respiration"), part("Jellyfish"), numbering="numeric"),
                   group(part("Water"), part("Compare aerobic and anaerobic respiration"),
                         part("Glycolysis"), numbering="numeric"), numbering="upper"), number=2),
        dict(group(group(part("Name"), part("Energy source of this project"), part("Why clean?")),
                   part("List stem cell uses"), part("Explain the chart"), numbering="numeric"), number=3),
        dict(group(group(part("Define biotechnology"), part("Commercial use of biotechnology"),
                         part("Biofertilizers"), part("Remediation"), part("Plants")),
                   group(*(part("Classify each animal. " + s) for s in
                           ("Kangaroo", "Planaria", "Crocodile", "Hydra", "Frog"))),
                   numbering="numeric", take=1), number=4),
    ]})


def placed(text, paper=None):
    blocks, _, _, _, info = p.structured_answer_blocks(paper or roots(), text)
    return {b.detected_q_id: b.raw_text for b in blocks if b.detected_q_id}, info


def test_list_items_stay_in_the_answer_and_upper_section_starts():
    answers, _ = placed("Q) 2) A)\n1) i) Low oxygen\nii) Seeds\niii) Muscles\n"
                        "2) i) Tentacles\nii) Toxin\nB) 1) i) Save water\nii) Fix leaks\n"
                        "2.)\ni) With oxygen\ni) Without oxygen\nii) Complete\nii) Incomplete")
    assert set(answers) == {"Q.2.a.1", "Q.2.a.2", "Q.2.b.1", "Q.2.b.2"}
    assert "Muscles" in answers["Q.2.a.1"] and "Toxin" in answers["Q.2.a.2"]
    assert "Fix leaks" in answers["Q.2.b.1"] and "Incomplete" in answers["Q.2.b.2"]


def test_markdown_plus_roman_points_are_one_answer():
    answers, _ = placed("Q.3 (2) Cell definition\nUses:\n1. i) blood cells\n"
                        "2. ii) transplantation\n3. iii) therapy\n3.) chart response")
    assert set(answers) == {"Q.3.2", "Q.3.3"}
    assert all(w in answers["Q.3.2"] for w in ["blood", "transplantation", "therapy"])
    assert answers["Q.3.3"] == "chart response"


@pytest.mark.parametrize("numbering", ["alpha", "roman"])
@pytest.mark.parametrize("separator", ["\n", " "])
def test_real_subquestions_and_alternative_numbering_still_work(numbering, separator):
    paper = ps.parse_paper({"questions": [dict(group(part("First"), part("Second"),
                                                    numbering=numbering), number=1)]})
    answers, _ = placed(f"Q1{separator}i) Mercury\nii) Venus", paper)
    assert list(answers.values()) == ["Mercury", "Venus"]


def test_bad_heading_and_continuation_are_recovered_from_the_paper():
    answers, info = placed("--- Page 11 ---\nQ.3 (3) previous diagram\n9.) 1)\n"
                           "a) Definition of biotechnology\nb) i) Vaccine production\nii) Antibiotics\n"
                           "c) Rhizobium\n--- Page 12 ---\nd.) Removal of toxins\ne.) Clover")
    assert answers["Q.3.3"] == "previous diagram"
    assert "Antibiotics" in answers["Q.4.1.b"]
    assert answers["Q.4.1.c"] == "Rhizobium"
    assert answers["Q.4.1.d"].startswith("Removal")
    assert answers["Q.4.1.e"] == "Clover"
    assert info["placed"]["Q.4.1.c"]["recovered_heading"]


def test_unrelated_numbered_list_does_not_invent_a_section():
    _, info = placed("Q.3 (2) notes\n9.) 1)\na) One\nb) Two\nc) Three")
    assert not any(x.get("recovered_heading") for x in info["placed"].values())


def test_no_heading_after_header_only_page_restores_correct_parent():
    answers, info = placed(
        "--- Page 6 ---\nQ.2 B) 2) Compare aerobic and anaerobic respiration\n"
        "--- Page 7 ---\n<table><tr><td>Q.No.</td><td></td></tr></table>\n"
        "--- Page 8 ---\nb. Kinetic energy is the source for the project\nc. No pollution\n"
        "--- Page 12 ---\nQ. No.\n--- Page 13 ---\nd. Hydra: tentacles\ne. Frog: skin")
    assert "No pollution" in answers["Q.3.1.c"]
    assert "respiration" in answers["Q.2.b.2"]
    assert answers["Q.4.2.d"].startswith("Hydra")
    assert answers["Q.4.2.e"].startswith("Frog")
    assert info["placed"]["Q.4.2.e"]["recovered_heading"]


def test_cover_and_choice_sections_are_not_shared_across_all_options():
    text = ("--- Page 1 ---\nCandidate should paste barcode sticker here\nQuestion Paper Set Code\n"
            "--- Page 2 ---\nQ.4\nUnlabelled paragraph about plants and sunlight.")
    assert "barcode" not in p.student_ocr_normalizer_node({"student_answer_text": text})["clean_student"]
    answers, info = placed(text)
    assert not any(v["how"] == "whole" for v in info["placed"].values())
    assert len(answers) <= 1
    assert "metaphase" in ps.clean_answer_sheet("--- Page 1 ---\nQ.1 metaphase\n--- Page 2 ---")


def test_out_of_order_named_items_in_table_are_separated():
    answers, _ = placed("--- Page 14 ---\n<table><tr><td>e</td><td>Frog.</td></tr>"
                        "<tr><td>Amphibia</td></tr><tr><td>* Kangaroo</td></tr>"
                        "<tr><td>Mammalia</td></tr></table>\n--- Page 15 ---\n"
                        "• Planaria\nFlatworm\n• Hydra\nTentacles\n• Crocodile\nReptile")
    assert "Amphibia" in answers["Q.4.2.e"]
    assert "Mammalia" in answers["Q.4.2.a"]
    assert "Reptile" in answers["Q.4.2.c"]
    assert "Tentacles" in answers["Q.4.2.d"]
    assert "Flatworm" in answers["Q.4.2.b"]


def test_ruled_booklet_arrows_and_lost_section_before_table():
    answers, _ = placed(
        "Q. 2A\n→ ?\n→ i\nLow oxygen\nii → ?\n→ ii Jellyfish tentacles\n--- Page 6 ---\nQ. No.\n"
        "--- Page 7 ---\n2\n\n→?\n→\nAerobic respiration\nAnaerobic respiration\n"
        "i) With oxygen\nii) Without oxygen\n3\n→?\n→ i) Glycolysis occurs in cells")
    assert "oxygen" in answers["Q.2.a.1"]
    assert "Jellyfish" in answers["Q.2.a.2"]
    assert "Without oxygen" in answers["Q.2.b.2"]
    assert "Glycolysis" in answers["Q.2.b.3"]


def test_validation_flags_unrelated_duplicates_but_respects_shared_group():
    text = "A shared paragraph here is longer than twenty characters."
    state = {"aligned_texts": {"Q.1.a": text, "Q.1.b": text}}
    assert set(p.mapping_validator_node(state)["mapping_reviews"]) == {"Q.1.a", "Q.1.b"}
    state["placement"] = {key: {"how": "whole", "moved_from": "Q.1"} for key in state["aligned_texts"]}
    assert not p.mapping_validator_node(state)["mapping_reviews"]
    state["placement"]["Q.1.a"]["how"] = "content"
    assert not p.mapping_validator_node(state)["mapping_reviews"]
    state["placement"]["Q.1.b"]["moved_from"] = "Q.2"
    assert set(p.mapping_validator_node(state)["mapping_reviews"]) == {"Q.1.a", "Q.1.b"}


def test_only_the_last_answer_before_a_header_only_page_needs_a_scan_check():
    answers = {"Q.1": "First complete response", "Q.2": "My second response starts here"}
    state = {"aligned_texts": answers, "signal_map": {q: {"pages": [1, 1]} for q in answers}}
    text = ("--- Page 1 ---\nQ.1 First complete response\nQ.2 My second response starts here\n"
            "--- Page 2 ---\n")
    state["student_answer_text"] = text + "<table><tr><td>Q.No.</td><td></td></tr></table>"
    reviews = p.mapping_validator_node(state)["mapping_reviews"]
    assert set(reviews) == {"Q.2"} and "page 2" in reviews["Q.2"]
    for body in ("", "Q. No.\nActual writing on the page"):
        state["student_answer_text"] = text + body
        assert not p.mapping_validator_node(state)["mapping_reviews"]


def gap_run(monkeypatch, reply, *, skip=(), blank=(), missing=(5,), images=True):
    qs = [p.ExtractedQuestion(question_id=f"Q.{i}", question_text=f"Explain process number {i}.",
                              question_type=p.QuestionType.SHORT_ANSWER) for i in range(1, 11)]
    blocks = [p.OCRBlock(i-1, f"Recorded answer for part number {i}", i, i, f"Q.{i}", (i+1)//2)
              for i in range(1, 11) if i not in missing]
    calls = []

    def ask(purpose, prompt, **kwargs):
        assert "PRIVATE KEY" not in prompt
        if purpose == "sheet_page":
            calls.append(kwargs["image_paths"][0])
            if isinstance(reply, dict):
                return json.dumps({"answers": reply.get(calls[-1], [])})
            return json.dumps({"answers": reply})
        return '{"found": false}'

    monkeypatch.setattr(p, "ask_model", ask)
    result = p.hybrid_answer_mapping(qs, "answer text", {"Q.5": "PRIVATE KEY"}, blocks=blocks,
                                     student_page_images=[str(i) for i in range(1, 6)] if images else [],
                                     no_search_ids=set(blank), skip_ids=set(skip))
    return result, calls


def test_competing_pages_require_review(monkeypatch):
    result, called = gap_run(monkeypatch, [{"question_id": "Q.5", "answer_text": "My own response",
                                          "confidence": 0.95}], missing=(5, 6), skip=("Q.6",))
    assert set(called) == {"2", "3", "4"}
    assert result[0]["Q.6"] == ""
    assert result[2]["Q.5"]["unresolved"]


def test_one_missing_answer_rechecks_nearby_images_only(monkeypatch):
    (answers, _, signals, pages), calls = gap_run(monkeypatch, {
        "3": [{"question_id": "Q.5", "answer_text": "My own response", "confidence": 0.95},
              {"question_id": "Q.4", "answer_text": "Attempt to overwrite", "confidence": 1}]})
    assert calls == ["2", "3"]
    assert answers["Q.5"] == "My own response" and pages["Q.5"] == 3
    assert signals["Q.5"]["read_from_image"]
    assert all(answers[f"Q.{i}"] == f"Recorded answer for part number {i}" for i in range(1, 11) if i != 5)


@pytest.mark.parametrize("value,confidence", [("", 1), ("invented", 0.1),
                                             ("No answer.", 1), ("the exact answer written by the student", 1),
                                             ("Recorded answer for part number 3", 1)])
def test_failed_or_duplicate_read_never_fills_a_gap(monkeypatch, value, confidence):
    result, _ = gap_run(monkeypatch, [{"question_id": "Q.5", "answer_text": value,
                                       "confidence": confidence}])
    assert result[0]["Q.5"] == "" and result[2]["Q.5"]["unresolved"]


def test_explicit_blank_and_excluded_choice_are_never_searched(monkeypatch):
    result, calls = gap_run(monkeypatch, [], missing=(5, 6), blank=("Q.5",), skip=("Q.6",))
    assert calls == []
    assert all(not result[2][k].get("unresolved") for k in ("Q.5", "Q.6"))


def test_whole_sheet_still_runs_at_half_missing(monkeypatch):
    _, calls = gap_run(monkeypatch, [], missing=(1, 2, 3, 4, 5))
    assert calls == list("12345")


def test_unresolved_gap_is_reported_to_teacher_even_without_images(monkeypatch, caplog):
    from tests.test_pipeline_structured import fake_generate
    monkeypatch.setattr(p.inspection, "SHOW_TEXT", True)
    caplog.set_level("INFO", logger="pipeline6")
    monkeypatch.setattr(p, "get_vl_model", lambda: (None, None))
    monkeypatch.setattr(p, "generate_with_vl", fake_generate)
    paper = {"questions": [dict(part(f"Explain topic {i}"), number=i, answer={"text": "example"})
                           for i in range(1, 11)]}
    sheet = "\n".join(f"Q.{i} My answer to topic number {i}" for i in range(1, 11) if i != 5)
    response = p.run_pipeline6("", "", sheet, student_id="sample", exam_id="gap-test", paper=paper)
    target = next(item for item in response.questions if item.questionId == "Q.5")
    assert target.needsReview and target.status == "Unanswered"
    assert any("No reliable answer match" in reason for reason in target.reviewReasons)
    assert any(item.questionId == "Q.5" for item in response.review.items)
    assert "Q.5 | UNRESOLVED after search" in caplog.text
    assert "1/10 eligible parts missing" in caplog.text
    assert "Received | [no mapped text]" in caplog.text
    assert "No reliable answer match" in caplog.text
