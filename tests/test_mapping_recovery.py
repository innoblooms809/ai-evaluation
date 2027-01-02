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


def test_explicit_labels_one_through_fifty_and_out_of_order():
    paper = ps.parse_paper({"questions": [dict(part("Explain"), number=i) for i in range(1, 51)]})
    text = "\n".join(f"q{i} response {i}" for i in reversed(range(1, 51)))
    assert placed(text, paper)[0] == {f"Q.{i}": f"response {i}" for i in range(1, 51)}


@pytest.mark.parametrize("style,first,second", [("roman", "i", "ii"), ("numeric", "1", "2")])
def test_compact_labels_respect_each_paper(style, first, second):
    paper = ps.parse_paper({"questions": [
        dict(group(part("East"), part("West"), numbering=style), number=1),
        dict(group(group(part("Maps"), part("Scale")), group(part("Key"), part("Compass")),
                   numbering=style), number=7), dict(part("Conclusion"), number=50)]})
    sheet = "q1i East\nQ7ia: Map\nQ.7IIB) North\nQ50 End"
    expected = {f"Q.1.{first}": "East", f"Q.7.{first}.a": "Map",
                f"Q.7.{second}.b": "North", "Q.50": "End"}
    assert placed(sheet, paper)[0] == expected
    assert [b.detected_q_id for b in p._generate_ocr_blocks(sheet, set(expected))] == list(expected)
    assert placed("Q7(i)(a) Map", paper)[0] == {f"Q.7.{first}.a": "Map"}


def test_ambiguous_compact_label_is_not_forced():
    paper = ps.parse_paper({"questions": [
        dict(group(group(part("Step"), numbering="roman"), part("Proof"), numbering="roman"), number=7)]})
    answers, info = placed("Q7ii response", paper)
    assert not answers
    assert info["label_conflicts"] == {"Q.7.i.i": "Q7ii", "Q.7.ii": "Q7ii"}
    assert placed("Q7(ii) proof", paper)[0] == {"Q.7.ii": "proof"}
    assert placed("Q7(i)(i) step", paper)[0] == {"Q.7.i.i": "step"}


def test_reactions_and_physics_variables_remain_working():
    text = "Q3 (2) Calculation\nQ1 = 3 C\nQ1Q2/r\nA → ?\nB → ?\nX " + r"$\rightarrow$ Y"
    answer = placed(text)[0]["Q.3.2"]
    for term in ("Q1 = 3 C", "Q1Q2/r", "A → ?", "B → ?", r"$\rightarrow$"):
        assert term in answer


def test_ruled_form_split_letters_and_bracketed_options():
    choice = dict(part("Choose"), type="mcq", options=["Red", "Blue", "Green", "Grey"],
                  answer={"correctOption": 1})
    paper = ps.parse_paper({"questions": [
        dict(group(group(choice, choice, numbering="numeric"), part("Language"), part("Number"),
                   numbering="upper"), number=1)]})
    answers, _ = placed("Q. No.\nQ.1A\n1\n→ ?\nd]\n2\n→ ?\nb] blve\nB\n→ ?\nमराठी\nC\n→ ?\n42", paper)
    assert answers == {"Q.1.a.1": "d]", "Q.1.a.2": "b] blve", "Q.1.b": "मराठी", "Q.1.c": "42"}
    first, second = ps.leaves(paper)[:2]
    assert ps.grade_objective(first, "d]").score == 0
    assert ps.grade_objective(second, "b] blve").score == 1
    assert ps.read_option_choice(first, "① [b]") == 1
    assert ps.read_option_choice(first, "a] b]") is None
    assert ps.read_option_choice(first, "rate = k[A]") is None


def test_missing_numeric_parent_requires_two_independent_matches(monkeypatch):
    paper = ps.parse_paper({"questions": [
        dict(part("Describe the poem"), number=1),
        dict(group(group(part("Define coastal plains"), part("Name examples"), part("Explain")),
                   part("Discuss rainfall patterns"), numbering="numeric"), number=9)]})
    sheet = ("--- Page 3 ---\nQ. No.\n--- Page 4 ---\n1)\nCoastal plain definition\n"
             "① Coast one\n② Coast two\n2)\nSeasonal rainfall varies")
    answers, info = placed(sheet, paper)
    assert "Coastal" in answers["Q.9.1.a"] and "①" in answers["Q.9.1.b"]
    assert "Q.9.1.c" not in answers
    assert info["placed"]["Q.9.2"]["recovered_heading"]
    # One match only: the label reader leaves both out. The mapper finds them, and asks the teacher to check
    # the one that no word of the paper points to.
    one = sheet.replace("rainfall", "temperatures")
    answers, info = placed(one, paper)
    assert "Coastal" in answers["Q.9.1.a"] and "Q.1" not in answers
    assert "temperatures" in answers["Q.9.2"] and info["placed"]["Q.9.2"]["recovered_heading"]
    monkeypatch.setattr(p, "ANSWER_MAPPER", "labels")
    assert "Q.9.1.a" not in placed(one, paper)[0]


def test_inner_lists_do_not_steal_next_question():
    paper = ps.parse_paper({"questions": [
        dict(group(group(part("Rain"), part("Tides"), part("Wind"), numbering="numeric"),
                   group(part("Ponds"), numbering="numeric"), numbering="upper"), number=2),
        dict(part("Final"), number=3)]})
    answers, _ = placed("Q2A\n1. 1) i) Rain\n2. ii) Cloud\n3. iii) Mist\n2) i) Tide\n"
                        "1. ii) Moon\n2. iii) Sun\n3) i) Wind\nB) 1) Ponds\nQ3 Final", paper)
    assert "Mist" in answers["Q.2.a.1"] and "Sun" in answers["Q.2.a.2"]
    assert "Wind" in answers["Q.2.a.3"] and answers["Q.3"] == "Final"
    answers, _ = placed("Q.3 (2) Process\n1. ① First point\n2. ② Second point\n3. ③ Third point\nQ4 (2)(b) Other")
    assert "Third point" in answers["Q.3.2"] and "Other" in answers["Q.4.2.b"]


def test_repeated_sibling_needs_three_unique_matches():
    paper = ps.parse_paper({"questions": [
        dict(group(part("Winter storms"), part("Coastal winds"), part("Summer showers")), number=7)]})
    text = ("Q7a Summer showers last several days.\nb) Winter storms cause trouble.\n"
            "b Coastal winds shape the dunes.")
    answers, info = placed(text, paper)
    assert answers["Q.7.a"].startswith("Winter") and answers["Q.7.c"].startswith("Summer")
    assert answers["Q.7.b"].startswith("Coastal") and info["placed"]["Q.7.a"]["recovered_heading"]
    assert "Q.7.c" not in placed(text.replace("Summer showers", "The rains"), paper)[0]


def test_out_of_range_guide_needs_a_clear_change_of_topic():
    paper = ps.parse_paper({"questions": [
        dict(group(part("River erosion"), part("Polar ocean currents"), numbering="numeric"), number=1)]})
    sheet = "Q1 (1) River erosion shapes the valley\n8)\n→ Polar ocean currents transport heat."
    answers, info = placed(sheet, paper)
    assert "ocean" not in answers["Q.1.1"] and "ocean" in answers["Q.1.2"]
    assert info["placed"]["Q.1.2"]["recovered_heading"]
    assert "Q.1.2" not in placed(sheet.replace("Polar ocean currents", "Rivers"), paper)[0]


def test_separate_chart_requires_a_unique_chart_question():
    chart = dict(part("Complete the chart"), type="diagram")
    def paper(last):
        return ps.parse_paper({"questions": [
            dict(group(part("Glacial erosion"), chart, last, numbering="numeric"), number=4)]})
    sheet = "--- Page 1 ---\nQ4 (1) Glacial erosion\n--- Page 2 ---\n1)\ngraph TD\nA --> B"
    answers, _ = placed(sheet, paper(part("Draw a triangle")))
    assert "graph TD" in answers["Q.4.2"] and "graph" not in answers["Q.4.1"]
    assert "Q.4.2" not in placed(sheet, paper(chart))[0]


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


def test_empty_table_detection_preserves_even_single_numeric_cells():
    grid = "<table><tr><td>Q. No.</td>" + "<td></td>"*40 + "&lt;td</tr></table>"
    data = "--- Page 2 ---\n" + grid + "\n--- Page 3 ---\n" + grid.replace("<td></td>", "<td>0</td>", 1)
    assert p._empty_table_pages(data) == {2}


def test_four_page_gap_prioritizes_lost_tables_and_out_of_order_siblings(monkeypatch):
    ids = ["Q.1", "Q.2.a", "Q.3", "Q.7.i.a", "Q.7.i.b", "Q.7.i.c", "Q.7.i.d"]
    qs = [p.ExtractedQuestion(question_id=k, question_text="Classify the item " + k,
                              question_type=p.QuestionType.SHORT_ANSWER) for k in ids]
    pages = {"Q.1": 1, "Q.3": 6, "Q.7.i.b": 8, "Q.7.i.c": 8}
    aligned = {k: "original " + k for k in pages}
    signals, called = {}, []
    def ask(purpose, prompt, **kwargs):
        pg = kwargs["image_paths"][0]
        called.append(pg)
        if pg == "7":
            assert "Q.7.i.a" in prompt and "Q.7.i.d" in prompt
            return json.dumps({"answers": [{"question_id": "Q7id", "answer_text": "weathering", "confidence": .92}]})
        return '{"answers":[]}'
    monkeypatch.setattr(p, "ask_model", ask)
    p._recover_missing_pages(qs, [str(i) for i in range(1, 9)],
                             "\n".join(f"--- Page {i} ---" for i in range(1, 9)),
                             aligned, {}, signals, pages, damaged_pages={3, 4, 7})
    assert set(called) == {"3", "4", "7", "5"} and len(called) == 4
    assert "Q.2.a" not in aligned and signals["Q.2.a"]["checked_pages"] == [3, 4, 5]
    assert aligned["Q.7.i.d"] == "weathering" and pages["Q.7.i.d"] == 7
    assert p._normalize_question_ref("Q7ii", ["Q.7.i.i", "Q.7.ii"]) is None


def test_unlocated_diagram_never_uses_an_unrelated_list_number():
    qid = "Q.3.8"
    rubric = p.RubricAllocation(qid, 3, 0, 3)
    question = p.ExtractedQuestion(question_id=qid, question_text="Draw a triangle.", max_marks=3,
                                   question_type=p.QuestionType.SHORT_ANSWER)
    state = dict(questions=[question], rubric_allocations={qid: rubric},
                 student_page_images=["one", "two", "three", "four"],
                 clean_student="--- Page 1 ---\n3. Another answer\n--- Page 3 ---\n![triangle](img)")
    ev = p.evidence_selector_node(state)["evidence_packets"][0]
    assert not ev.student_page_images
    state.update(aligned_texts={qid: "![triangle](img)"}, page_map={qid: 3})
    ev = p.evidence_selector_node(state)["evidence_packets"][0]
    assert ev.student_page_images == ["three"]
    ev.student_answer = ""
    agg = p.aggregate_marks(ev, p.TextEvalResult(), p.VisualEvalResult(score=2, max_marks=3, reference="key"))
    assert agg.status == "Partial" and agg.final_score == 2
    assert not p._question_problems(ev, agg, {})


def test_unreadable_choice_is_not_a_model_json_error():
    ev = p.EvidencePacket("Q.1", "Choose", p.QuestionType.SHORT_ANSWER, "B", "a] b]",
                          p.RubricAllocation("Q.1", 1, 1, 0))
    agg = p.aggregate_marks(ev, p.TextEvalResult(method="rule_mcq", parse_confidence=0),
                            p.VisualEvalResult(skipped=True))
    problems = " ".join(p._question_problems(ev, agg, {}))
    assert "option" in problems and "JSON" not in problems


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
    monkeypatch.setattr(p, "MARK_BY", "whole")      # this fake gives marks, not verdicts (test_marking_by_pieces.py)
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
