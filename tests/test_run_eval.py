from bench.run_eval import answer_record, pending, plan_run


def test_pending_skips_questions_already_answered(tmp_path):
    done = tmp_path / "answers_A.jsonl"
    done.write_text('{"id": "q1"}\n', encoding="utf-8")
    assert [q["id"] for q in pending([{"id": "q1"}, {"id": "q2"}], done)] == ["q2"]


def test_pending_returns_everything_when_no_file(tmp_path):
    assert len(pending([{"id": "q1"}], tmp_path / "missing.jsonl")) == 1


def test_stops_before_exceeding_the_token_cap():
    # 3 questions, each estimated at 3,300 tokens, cap 7,000: only 2 run
    assert plan_run([{"id": i} for i in range(3)], est_tokens=3300, max_tokens=7000) == 2


def test_plan_never_exceeds_the_number_of_questions():
    assert plan_run([{"id": 1}], est_tokens=3300, max_tokens=150_000) == 1


QUESTION = {"id": "q1", "type": "lookup"}
ROW = {"request_id": "eval_A-0001", "tokens_in": 1500, "tokens_out": 200}


def test_answer_record_keeps_the_draft_with_its_passage_ids():
    trace = {"outcome": "answered", "reply": "Six layers (Attention 3.1, p.3).",
             "retrieval": {"hits": [{"id": "AIAYN-c3"}, {"id": "AIAYN-c4"}]},
             "checks": [{"round": 1, "draft": "Six layers [AIAYN-c3]."}]}
    assert answer_record(QUESTION, ROW, trace) == {
        "id": "q1", "request_id": "eval_A-0001", "outcome": "answered", "refused": False,
        "answer": "Six layers [AIAYN-c3].", "passages": ["AIAYN-c3", "AIAYN-c4"], "tokens": 1700}


def test_answer_record_of_a_refusal():
    trace = {"outcome": "refused_not_in_papers", "reply": "The papers do not say.",
             "retrieval": {"hits": [{"id": "AIAYN-c3"}]}}
    record = answer_record(QUESTION, ROW, trace)
    assert record["refused"] is True
    assert record["answer"] == "The papers do not say."


def test_answer_record_when_retrieval_never_ran():
    trace = {"outcome": "tool_timeout", "reply": "Too slow."}
    assert answer_record(QUESTION, ROW, trace)["passages"] == []


# --- the retrieval step end to end, on the small test corpus -------------------
import argparse
import json

from bench import run_eval
from groundswell import config
from groundswell.utils import read_jsonl

QUESTIONS = [
    {"id": "t1", "question": "How many identical layers are in the encoder stack?", "type": "lookup",
     "expected": "6", "evidence": [{"paper": "AIAYN", "quote": "stack of N = 6 identical layers"}],
     "origin": "hand", "verified": True, "split": "eval"},
    {"id": "t2", "question": "What is the BLEU score on English-to-Czech?", "type": "unanswerable",
     "expected": "Not reported.", "evidence": [], "origin": "hand", "verified": True, "split": "eval"},
    {"id": "t3", "question": "A question with a broken label", "type": "lookup",
     "expected": "x", "evidence": [{"paper": "AIAYN", "quote": "this sentence is in no chunk at all"}],
     "origin": "hand", "verified": True, "split": "eval"},
]


def test_retrieval_step_writes_one_scored_row_per_question(monkeypatch, tmp_path, capsys):
    questions_file = tmp_path / "questions.jsonl"
    questions_file.write_text("\n".join(json.dumps(q) for q in QUESTIONS), encoding="utf-8")
    monkeypatch.setattr(config, "EVAL_QUESTIONS", questions_file)
    monkeypatch.setattr(config, "EVAL_RESULTS_DIR", tmp_path)
    # the metrics are the owner's code; stand-ins here so this test checks only the plumbing
    monkeypatch.setattr(run_eval, "recall_at_k", lambda retrieved, gold, k: 1.0)
    monkeypatch.setattr(run_eval, "reciprocal_rank", lambda retrieved, gold: 1.0)
    monkeypatch.setattr(run_eval, "is_hit", lambda retrieved, gold, k: True)

    run_eval.run_retrieval(argparse.Namespace(split="eval", setting="A", method="hybrid"))

    rows = {r["id"]: r for r in read_jsonl(tmp_path / "retrieval_A_hybrid.jsonl")}
    assert set(rows) == {"t1", "t2"}                      # t3's quote matches no chunk: excluded
    assert "t3" in capsys.readouterr().out                # ...and reported, not silently dropped
    assert len(rows["t1"]["retrieved"]) == config.EVAL_RETRIEVAL_K
    assert rows["t1"]["hit"] is True
    assert "hit" not in rows["t2"]                        # nothing to find for an unanswerable question
