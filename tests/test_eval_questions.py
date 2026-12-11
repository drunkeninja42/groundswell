import json

from groundswell import config
from groundswell.evals.questions import gold_chunk_ids, load_questions, unresolved

CHUNKS = [
    {"id": "A-c0", "paper": "A", "text": "The encoder is a stack of N = 6 identical layers."},
    {"id": "A-c1", "paper": "A", "text": "We trained on 8 NVIDIA P100 GPUs."},
    {"id": "B-c0", "paper": "B", "text": "The encoder is a stack of N = 6 identical layers."},
]


def test_gold_is_the_chunk_from_that_paper_containing_the_quote():
    q = {"evidence": [{"paper": "A", "quote": "stack of N = 6  identical layers"}]}
    assert gold_chunk_ids(q, CHUNKS) == [["A-c0"]]


def test_cross_paper_question_has_one_gold_list_per_evidence_item():
    q = {"evidence": [{"paper": "A", "quote": "8 NVIDIA P100"}, {"paper": "B", "quote": "identical layers"}]}
    assert gold_chunk_ids(q, CHUNKS) == [["A-c1"], ["B-c0"]]


def test_unanswerable_question_has_no_gold():
    assert gold_chunk_ids({"evidence": []}, CHUNKS) == []


def test_quote_matching_nothing_is_reported():
    qs = [{"id": "q1", "evidence": [{"paper": "A", "quote": "not in the text"}]},
          {"id": "q2", "evidence": [{"paper": "A", "quote": "8 NVIDIA P100"}]}]
    assert unresolved(qs, CHUNKS) == ["q1"]


def test_only_verified_questions_of_the_split_are_loaded(monkeypatch, tmp_path):
    rows = [
        {"id": "verified_one", "verified": True, "split": "eval"},
        {"id": "not_checked", "verified": False, "split": "eval"},
        {"id": "dev_one", "verified": True, "split": "dev"},
    ]
    path = tmp_path / "questions.jsonl"
    path.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    monkeypatch.setattr(config, "EVAL_QUESTIONS", path)
    assert [q["id"] for q in load_questions("eval")] == ["verified_one"]
