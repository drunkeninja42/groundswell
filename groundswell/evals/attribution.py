"""Failure attribution: one cause label for every eval result.

The rules, in this order (the order matters):
  1. the judgement has "error"                         -> judge_error
  2. unanswerable question: refused                    -> ok
                            answered                   -> answered_unanswerable
  3. answerable and refused: retrieval missed          -> retrieval_miss
                             retrieval hit             -> wrong_refusal
  4. answered with any unsupported claim               -> hallucination
  5. answered, all claims supported, correctness correct -> ok
  6. otherwise: retrieval missed                       -> retrieval_miss
                retrieval hit                          -> wrong_answer

Hallucination is checked before the retrieval miss on purpose: with the wrong
passages in front of it, the model should have refused. Inventing an answer
is the generator's fault, whatever retrieval did.
"""
LABELS = ("ok", "retrieval_miss", "hallucination", "wrong_answer", "wrong_refusal",
          "answered_unanswerable", "judge_error")


def attribute(record: dict) -> str:
    judgement = record["judgement"]
    if "error" in judgement:
        return "judge_error"
    if record["type"] == "unanswerable":
        return "ok" if record["refused"] else "answered_unanswerable"
    if record["refused"]:
        return "wrong_refusal" if record["hit"] else "retrieval_miss"
    if any(not claim["supported"] for claim in judgement["claims"]):
        return "hallucination"
    if judgement["correctness"] == "correct":
        return "ok"
    return "wrong_answer" if record["hit"] else "retrieval_miss"
