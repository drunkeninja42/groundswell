"""Tests for the owner's failure attribution (groundswell/evals/attribution.py).

A record describes one eval result:
  type       the question type; "unanswerable" means the papers hold no answer
  refused    the service declined to answer
  hit        retrieval found every evidence item (None for unanswerable questions)
  judgement  the judge's output: claims with supported true/false, and correctness
"""
import pytest

from groundswell.evals.attribution import attribute

SUPPORTED = {"claims": [{"text": "c", "supported": True}], "correctness": "correct"}
UNSUPPORTED = {"claims": [{"text": "c", "supported": False}], "correctness": "correct"}
WRONG = {"claims": [{"text": "c", "supported": True}], "correctness": "wrong"}
PARTIAL = {"claims": [{"text": "c", "supported": True}], "correctness": "partial"}
REFUSAL_WRONG = {"claims": [], "correctness": "wrong"}
REFUSAL_RIGHT = {"claims": [], "correctness": "correct"}


@pytest.mark.parametrize("record, label", [
    ({"type": "lookup", "refused": False, "hit": True, "judgement": SUPPORTED}, "ok"),
    ({"type": "lookup", "refused": False, "hit": True, "judgement": UNSUPPORTED}, "hallucination"),
    # a hallucination on top of a retrieval miss is still a hallucination:
    # with the wrong passages the model should have refused
    ({"type": "lookup", "refused": False, "hit": False, "judgement": UNSUPPORTED}, "hallucination"),
    ({"type": "lookup", "refused": False, "hit": False, "judgement": WRONG}, "retrieval_miss"),
    ({"type": "lookup", "refused": False, "hit": True, "judgement": WRONG}, "wrong_answer"),
    ({"type": "lookup", "refused": False, "hit": True, "judgement": PARTIAL}, "wrong_answer"),
    ({"type": "lookup", "refused": True, "hit": False, "judgement": REFUSAL_WRONG}, "retrieval_miss"),
    ({"type": "lookup", "refused": True, "hit": True, "judgement": REFUSAL_WRONG}, "wrong_refusal"),
    ({"type": "unanswerable", "refused": True, "hit": None, "judgement": REFUSAL_RIGHT}, "ok"),
    ({"type": "unanswerable", "refused": False, "hit": None, "judgement": SUPPORTED}, "answered_unanswerable"),
    ({"type": "lookup", "refused": False, "hit": True, "judgement": {"error": "judge_error"}}, "judge_error"),
])
def test_attribute(record, label):
    assert attribute(record) == label
