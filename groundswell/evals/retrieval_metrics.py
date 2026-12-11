"""Retrieval metrics. No model calls, so they are free to run.

`retrieved`  chunk ids the search returned, best first
`gold`       one list per evidence item: the chunk ids containing that item's quote

Metrics count evidence items, not chunks: a quote split across two chunks is one
thing the question needs, and finding both halves must not count twice.
"""


def found(item: list[str], retrieved: list[str]) -> bool:
    """An evidence item is found when any of its chunks was retrieved."""
    return any(chunk_id in retrieved for chunk_id in item)


def recall_at_k(retrieved: list[str], gold: list[list[str]], k: int) -> float:
    """Share of evidence items with at least one gold chunk in the first k retrieved ids."""
    top = retrieved[:k]
    return sum(found(item, top) for item in gold) / len(gold)


def reciprocal_rank(retrieved: list[str], gold: list[list[str]]) -> float:
    """1 / position of the first retrieved id that is gold for any item; 0.0 if none."""
    gold_ids = {chunk_id for item in gold for chunk_id in item}
    for position, chunk_id in enumerate(retrieved, start=1):
        if chunk_id in gold_ids:
            return 1 / position
    return 0.0


def is_hit(retrieved: list[str], gold: list[list[str]], k: int) -> bool:
    """True when every evidence item is found in the first k."""
    top = retrieved[:k]
    return all(found(item, top) for item in gold)
