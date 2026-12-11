"""Draft candidate eval questions from sampled chunks. A model writes them; the
owner checks every one before it counts (verified stays false until then).

  python -m bench.draft_questions --dry-run
  python -m bench.draft_questions            # appends to data/eval/drafts.jsonl; safe to rerun

Each draft carries a quote copied from its chunk. A draft whose quote is not
really in the chunk is thrown away: the model invented its evidence.
"""
import argparse
import asyncio
import random
import re

import httpx
import numpy as np

from groundswell import config
from groundswell.checks import normalise
from groundswell.corpus import load_corpus
from groundswell.limiter import ModelLimiter
from groundswell.llm import chat
from groundswell.prompts import question_messages
from groundswell.retrieve import Retriever
from groundswell.utils import Deadline, append_jsonl, extract_json, read_jsonl

DRAFTS = config.DATA_DIR / "eval" / "drafts.jsonl"
REJECTED_DRAFTS = config.DATA_DIR / "eval" / "rejected_drafts.jsonl"   # kept to study why the model misquotes
COUNTS = {"lookup": 40, "table": 20, "cross_paper": 20, "unanswerable": 20, "trap": 20}
PER_PAPER = 2            # spread the questions over the corpus
MIN_WORDS = 80           # shorter chunks are captions and fragments
TABLE_NUMBER_SHARE = 0.2
MIN_QUOTE_CHARS = 15
DEV_EVERY = 4            # every 4th draft goes to the dev split: 30 of 120
TOKENS_PER_DRAFT = 1_200


def pick_chunks(chunks: list[dict], n: int, rng: random.Random) -> list[dict]:
    """Up to n usable chunks in random order, at most PER_PAPER from one paper."""
    shuffled = chunks[:]
    rng.shuffle(shuffled)
    picked, per_paper = [], {}
    for c in shuffled:
        usable = len(c["text"].split()) >= MIN_WORDS and c["section"] != "front matter"
        if usable and per_paper.get(c["paper"], 0) < PER_PAPER:
            picked.append(c)
            per_paper[c["paper"]] = per_paper.get(c["paper"], 0) + 1
        if len(picked) == n:
            break
    return picked


def looks_like_table(text: str) -> bool:
    words = text.split()
    numbers = [w for w in words if w[0].isdigit()]
    return len(numbers) / len(words) >= TABLE_NUMBER_SHARE


def quotes_of(reply: dict) -> list[str]:
    return [reply[key] for key in ("quote", "quote2") if key in reply]


# "the two passages", "this paper", "the excerpt": the drafting setup leaking into the
# question. A user has no passage in front of them, so the question can't be answered.
POINTS_AT_PASSAGE = re.compile(
    r"\b(the|this|these|both|each|first|second)( two)? (passages?|excerpts?|papers?)\b", re.I)


def points_at_passage(question: str) -> bool:
    return bool(POINTS_AT_PASSAGE.search(question))


def rejection(reply: dict | None, sources: list[dict]) -> str | None:
    """Why a draft can't be used, or None if it can. It needs a question, an expected
    answer, and one quote per source chunk that really is in that chunk."""
    if not reply:
        return "no usable reply"   # the call failed, or the reply held no JSON
    if not reply.get("question") or not reply.get("expected"):
        return "missing question or answer"
    if points_at_passage(reply["question"]):
        return "question points at the passage"
    quotes = quotes_of(reply)
    if len(quotes) != len(sources):
        return "wrong number of quotes"
    if any(not isinstance(q, str) or len(q) < MIN_QUOTE_CHARS for q in quotes):
        return "quote too short"
    if any(normalise(q) not in normalise(s["text"]) for q, s in zip(quotes, sources)):
        return "quote not in passage"
    return None


def to_question(question_id: str, kind: str, reply: dict, sources: list[dict], split: str) -> dict:
    return {
        "id": question_id, "question": reply["question"], "type": kind, "expected": reply["expected"],
        "evidence": [{"paper": s["paper"], "quote": q} for q, s in zip(quotes_of(reply), sources)],
        "origin": "model", "verified": False, "split": split,
        "source_chunks": [s["id"] for s in sources],
    }


def partner_in_another_paper(chunk: dict, index) -> dict:
    """The most similar chunk from a different paper: two passages on the same
    topic are what a cross-paper question compares."""
    position = next(i for i, c in enumerate(index.chunks) if c["id"] == chunk["id"])
    similarity = index.vectors @ index.vectors[position]
    for i in np.argsort(-similarity):
        if index.chunks[i]["paper"] != chunk["paper"]:
            return index.chunks[i]


async def draft_one(client, limiter, kind: str, shown: list[dict], titles: dict) -> dict | None:
    wait = await limiter.wait_for(TOKENS_PER_DRAFT)
    if wait > 0:
        await asyncio.sleep(wait)
    result = await chat(client, limiter, config.QUESTION_MODEL, "draft_question",
                        question_messages(kind, shown, titles), config.JUDGE_MAX_TOKENS,
                        Deadline(config.JUDGE_TIMEOUT_S))
    await limiter.record_usage(result.tokens_in + result.tokens_out)
    return extract_json(result.text) if result.status == "ok" else None


async def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    existing = read_jsonl(DRAFTS)
    have = {kind: sum(d["type"] == kind for d in existing) for kind in COUNTS}
    todo = {kind: COUNTS[kind] - have[kind] for kind in COUNTS if COUNTS[kind] > have[kind]}
    total = sum(todo.values())
    print(f"to draft: {todo} = {total} questions, about {total * TOKENS_PER_DRAFT:,} tokens "
          f"on {config.QUESTION_MODEL}")
    if args.dry_run or not total:
        return

    index = Retriever().index_for(config.SETTINGS[config.DEFAULT_SETTING]["size"])
    rng = random.Random(args.seed + len(existing))   # a rerun samples different chunks
    limiter = ModelLimiter(config.QUESTION_MODEL)
    titles = {key: paper["title"] for key, paper in load_corpus().items()}
    made = len(existing)
    async with httpx.AsyncClient(timeout=60) as client:
        for kind, count in todo.items():
            pool = [c for c in index.chunks if looks_like_table(c["text"])] if kind == "table" else index.chunks
            for chunk in pick_chunks(pool, count, rng):
                shown = [chunk, partner_in_another_paper(chunk, index)] if kind == "cross_paper" else [chunk]
                sources = [] if kind == "unanswerable" else shown   # an unanswerable question has no evidence
                reply = await draft_one(client, limiter, kind, shown, titles)
                reason = rejection(reply, sources)
                if reason:
                    print(f"  rejected a {kind} draft from {chunk['id']}: {reason}")
                    append_jsonl(REJECTED_DRAFTS, {"type": kind, "source_chunks": [c["id"] for c in shown],
                                                   "reason": reason, "reply": reply})
                    continue
                made += 1
                split = "dev" if made % DEV_EVERY == 0 else "eval"
                draft = to_question(f"m{made:03d}", kind, reply, sources, split)
                draft["source_chunks"] = [c["id"] for c in shown]
                append_jsonl(DRAFTS, draft)
    print(f"{made - len(existing)} drafts added to {DRAFTS}. Rerun to replace the rejected ones.")


if __name__ == "__main__":
    asyncio.run(main())
