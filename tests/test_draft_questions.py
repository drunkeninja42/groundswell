import random

from bench.draft_questions import looks_like_table, pick_chunks, rejection, to_question

LONG = " ".join(["word"] * 100)


def chunk(paper, n, text=LONG, section="2 Method"):
    return {"id": f"{paper}-c{n}", "paper": paper, "section": section, "page": 1, "text": text}


def test_pick_takes_at_most_two_chunks_per_paper():
    chunks = [chunk("A", i) for i in range(10)] + [chunk("B", i) for i in range(10)]
    picked = pick_chunks(chunks, 10, random.Random(0))
    assert len(picked) == 4
    assert sum(c["paper"] == "A" for c in picked) == 2


def test_pick_skips_short_chunks_and_front_matter():
    chunks = [chunk("A", 0, text="too short"), chunk("B", 0, section="front matter"), chunk("C", 0)]
    assert [c["id"] for c in pick_chunks(chunks, 5, random.Random(0))] == ["C-c0"]


def test_table_chunks_are_mostly_numbers():
    assert looks_like_table("Transformer (base) 27.3 38.1 3.3 1018 big 28.4 41.8 2.3 1019")
    assert not looks_like_table("The encoder is composed of a stack of 6 identical layers.")


SOURCE = chunk("A", 3, text="The encoder is composed of a stack of N = 6 identical layers. " + LONG)


def test_a_draft_is_valid_when_its_quote_is_in_the_chunk():
    reply = {"question": "How many layers?", "expected": "Six.", "quote": "stack of N = 6 identical layers"}
    assert rejection(reply, [SOURCE]) is None


def test_a_draft_with_an_invented_quote_is_rejected():
    reply = {"question": "How many layers?", "expected": "Six.", "quote": "a stack of twelve identical layers"}
    assert rejection(reply, [SOURCE]) == "quote not in passage"


def test_a_draft_missing_a_field_is_rejected():
    assert rejection({"question": "How many layers?", "quote": "stack of N = 6 identical layers"},
                     [SOURCE]) == "missing question or answer"
    assert rejection(None, [SOURCE]) == "no usable reply"


def test_a_cross_paper_draft_needs_one_quote_per_passage():
    reply = {"question": "How do they differ?", "expected": "A and B.", "quote": "stack of N = 6 identical layers"}
    assert rejection(reply, [SOURCE, SOURCE]) == "wrong number of quotes"


def test_a_very_short_quote_is_rejected():
    reply = {"question": "How many layers?", "expected": "Six.", "quote": "N = 6"}
    assert rejection(reply, [SOURCE]) == "quote too short"


def test_an_unanswerable_draft_needs_no_quote():
    assert rejection({"question": "What was the GPU budget?", "expected": "Not reported."}, []) is None


def test_to_question_builds_an_unverified_eval_record():
    reply = {"question": "How many layers?", "expected": "Six.", "quote": "stack of N = 6 identical layers"}
    assert to_question("m007", "lookup", reply, [SOURCE], "eval") == {
        "id": "m007", "question": "How many layers?", "type": "lookup", "expected": "Six.",
        "evidence": [{"paper": "A", "quote": "stack of N = 6 identical layers"}],
        "origin": "model", "verified": False, "split": "eval", "source_chunks": ["A-c3"]}


def test_a_question_that_points_at_the_passage_is_rejected():
    """A user has no 'passage': the question must name the paper or method instead."""
    for question in ["How do the two passages differ on the learning rate?",
                     "What does this paper report as the batch size?",
                     "According to the excerpt, how many layers are there?"]:
        reply = {"question": question, "expected": "Six.", "quote": "stack of N = 6 identical layers"}
        assert rejection(reply, [SOURCE]) == "question points at the passage"


def test_a_question_using_the_word_passage_otherwise_is_fine():
    reply = {"question": "How does the encoder handle message passage between layers?", "expected": "Six.",
             "quote": "stack of N = 6 identical layers"}
    assert rejection(reply, [SOURCE]) is None


def test_naming_a_text_encoder_is_not_pointing_at_the_passage():
    reply = {"question": "What is the width of the text encoder?", "expected": "Six.",
             "quote": "stack of N = 6 identical layers"}
    assert rejection(reply, [SOURCE]) is None
