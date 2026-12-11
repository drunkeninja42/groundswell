from bench.review_drafts import accept, render, to_review


def draft(n, kind="lookup"):
    return {"id": f"m{n:03d}", "question": f"Question {n}?", "type": kind, "expected": "An answer.",
            "evidence": [{"paper": "A", "quote": "the quoted words"}], "origin": "model",
            "verified": False, "split": "eval", "source_chunks": ["A-c1"]}


def test_only_drafts_not_yet_accepted_or_rejected_are_shown():
    drafts = [draft(1), draft(2), draft(3)]
    questions = [{"id": "q01"}, {"id": "m001"}]
    rejected = [{"id": "m003"}]
    assert [d["id"] for d in to_review(drafts, questions, rejected)] == ["m002"]


def test_accepting_marks_the_draft_verified_and_keeps_everything_else():
    kept = accept(draft(1))
    assert kept["verified"] is True
    assert {k: v for k, v in kept.items() if k != "verified"} == \
           {k: v for k, v in draft(1).items() if k != "verified"}


def test_accepting_can_replace_the_expected_answer():
    assert accept(draft(1), expected="A corrected answer.")["expected"] == "A corrected answer."


def test_accepting_does_not_change_the_draft_it_was_given():
    original = draft(1)
    accept(original, expected="Changed.")
    assert original["verified"] is False and original["expected"] == "An answer."


def test_render_shows_the_question_answer_quote_and_source_text():
    chunks = {"A-c1": {"id": "A-c1", "paper": "A", "text": "Before the quoted words after."}}
    text = render(draft(1), chunks)
    for part in ("Question 1?", "An answer.", "the quoted words", "Before the quoted words after.", "lookup"):
        assert part in text


def test_accepting_can_replace_the_question():
    kept = accept(draft(1), question="How many layers does the Transformer encoder have?")
    assert kept["question"] == "How many layers does the Transformer encoder have?"
    assert kept["expected"] == draft(1)["expected"]


def test_a_draft_pointing_at_the_passage_is_flagged_when_shown():
    flagged = {**draft(1), "question": "How do the two passages differ?"}
    assert "WARNING" in render(flagged, {"A-c1": {"text": "words"}})
    assert "WARNING" not in render(draft(1), {"A-c1": {"text": "words"}})
