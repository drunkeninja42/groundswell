"""Tests for the owner's retrieval metrics (groundswell/evals/retrieval_metrics.py).

`retrieved` is the list of chunk ids the search returned, best first.
`gold` has one list per evidence item: the chunk ids that contain that item's quote.
A cross-paper question has two evidence items, so two lists.
"""
from groundswell.evals.retrieval_metrics import is_hit, recall_at_k, reciprocal_rank


def test_recall_counts_evidence_items_not_chunks():
    gold = [["a1", "a2"], ["b1"]]
    assert recall_at_k(["a2", "x", "y"], gold, 3) == 0.5
    assert recall_at_k(["a2", "x", "b1"], gold, 3) == 1.0


def test_two_gold_chunks_of_one_item_do_not_count_twice():
    assert recall_at_k(["a1", "a2"], [["a1", "a2"], ["b1"]], 2) == 0.5


def test_recall_ignores_anything_after_k():
    assert recall_at_k(["x", "y", "a1"], [["a1"]], 2) == 0.0


def test_reciprocal_rank_uses_the_first_gold_position():
    assert reciprocal_rank(["x", "a1", "b1"], [["a1"], ["b1"]]) == 0.5
    assert reciprocal_rank(["a1", "x"], [["a1"]]) == 1.0
    assert reciprocal_rank(["x", "y"], [["a1"]]) == 0.0


def test_hit_needs_every_evidence_item():
    assert is_hit(["a1", "x"], [["a1"], ["b1"]], 2) is False
    assert is_hit(["a1", "b1"], [["a1"], ["b1"]], 2) is True
