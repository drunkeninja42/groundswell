"""The eval set: load it, and work out which chunks hold each answer.

A question's evidence is a quote from a paper, not a chunk id. A chunk is "gold"
when it contains the quote. That way the labels still work after the chunk size
changes, which a list of chunk ids would not survive.
"""
from groundswell import config
from groundswell.checks import normalise
from groundswell.utils import read_jsonl

QUESTION_TYPES = ("lookup", "table", "cross_paper", "unanswerable", "trap")


def load_questions(split: str) -> list[dict]:
    """The checked questions of one split ("dev" for tuning, "eval" for reporting)."""
    return [q for q in read_jsonl(config.EVAL_QUESTIONS) if q["verified"] and q["split"] == split]


def gold_chunk_ids(question: dict, chunks: list[dict]) -> list[list[str]]:
    """One list of chunk ids per evidence item. A cross-paper question has two items,
    and retrieval has to find a chunk for each."""
    gold = []
    for item in question["evidence"]:
        quote = normalise(item["quote"])
        gold.append([c["id"] for c in chunks
                     if c["paper"] == item["paper"] and quote in normalise(c["text"])])
    return gold


def unresolved(questions: list[dict], chunks: list[dict]) -> list[str]:
    """Ids of questions with a quote no chunk contains: the quote crosses a chunk
    boundary, or differs from the PDF text. These must be fixed, not scored."""
    return [q["id"] for q in questions if any(not ids for ids in gold_chunk_ids(q, chunks))]
