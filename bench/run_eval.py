"""The evaluation runner. Three steps, each stored on disk so none is ever paid for twice.

  python -m bench.run_eval retrieval --split eval            # free: no model calls
  python -m bench.run_eval answers --split eval --dry-run    # shows the token plan
  python -m bench.run_eval answers --split eval              # real Groq; rerun daily until done
  python -m bench.run_eval judge --split eval                # grades the stored answers

Answering and judging are separate on purpose: answers cost the large model's
daily budget, so they are generated once and stored. Judging reads the stored
answers, so the judge can be changed and rerun without answering again.
"""
import argparse
import asyncio
import time
from pathlib import Path

import httpx

from groundswell import config
from groundswell.evals.attribution import attribute
from groundswell.evals.judge import judge, refusal_judgement
from groundswell.evals.questions import gold_chunk_ids, load_questions, unresolved
from groundswell.evals.retrieval_metrics import is_hit, recall_at_k, reciprocal_rank
from groundswell.limiter import ModelLimiter
from groundswell.retrieve import Retriever
from groundswell.service import Relay
from groundswell.utils import append_jsonl, read_jsonl

EVAL_DEADLINE_SCALE = 3   # generous deadlines: the eval measures quality, not speed


def results_file(kind: str, setting: str, method: str = "") -> Path:
    suffix = f"_{method}" if method else ""
    return config.EVAL_RESULTS_DIR / f"{kind}_{setting}{suffix}.jsonl"


def pending(questions: list[dict], done_path) -> list[dict]:
    """The questions with no line yet in the result file: what makes a run resumable."""
    done = {row["id"] for row in read_jsonl(done_path)}
    return [q for q in questions if q["id"] not in done]


def plan_run(questions: list[dict], est_tokens: int, max_tokens: int) -> int:
    """How many questions fit under the token cap."""
    return min(len(questions), max_tokens // est_tokens)


def scoreable(questions: list[dict], chunks: list[dict]) -> list[dict]:
    """Drop questions whose evidence quote matches no chunk, and say so.
    Scoring them would count a labelling problem as a retrieval miss."""
    broken = set(unresolved(questions, chunks))
    if broken:
        print(f"EXCLUDED, evidence quote matches no chunk: {sorted(broken)}")
    return [q for q in questions if q["id"] not in broken]


# ---- step 1: retrieval -------------------------------------------------------
def run_retrieval(args):
    retriever = Retriever()
    chunks = retriever.index_for(config.SETTINGS[args.setting]["size"]).chunks
    questions = scoreable(load_questions(args.split), chunks)
    path = results_file("retrieval", args.setting, args.method)
    path.unlink(missing_ok=True)   # free and repeatable, so always a fresh file

    for q in questions:
        started = time.perf_counter()
        hits = retriever.search(q["question"], args.setting, args.method, k=config.EVAL_RETRIEVAL_K)
        search_ms = (time.perf_counter() - started) * 1000
        row = score_retrieval(q, [h["id"] for h in hits], chunks, config.SETTINGS[args.setting]["k"])
        append_jsonl(path, {**row, "search_ms": round(search_ms, 1)})
    print(f"{len(questions)} questions -> {path}")


def score_retrieval(question: dict, retrieved: list[str], chunks: list[dict], answer_k: int) -> dict:
    """One question's retrieval scores. Unanswerable questions have nothing to find,
    so they get no scores (the report leaves them out)."""
    row = {"id": question["id"], "type": question["type"], "retrieved": retrieved}
    gold = gold_chunk_ids(question, chunks)
    if gold:
        row.update({
            "recall_at_k": recall_at_k(retrieved, gold, answer_k),
            "recall_at_10": recall_at_k(retrieved, gold, config.EVAL_RETRIEVAL_K),
            "reciprocal_rank": reciprocal_rank(retrieved, gold),
            "hit": is_hit(retrieved, gold, answer_k),
        })
    return row


# ---- step 2: answers ---------------------------------------------------------
def answer_record(question: dict, row: dict, trace: dict) -> dict:
    """What is kept from one answered request: enough to judge it later."""
    checks = trace.get("checks", [])
    refused = trace["outcome"].startswith("refused")
    # The judge reads the draft with its [chunk-id] citations, not the reply rendered for people.
    answer = checks[-1]["draft"] if checks and not refused else trace["reply"]
    return {
        "id": question["id"], "request_id": row["request_id"], "outcome": trace["outcome"],
        "refused": refused, "answer": answer,
        "passages": [h["id"] for h in trace.get("retrieval", {}).get("hits", [])],
        "tokens": int(row["tokens_in"]) + int(row["tokens_out"]),
    }


async def wait_for_room(limiter, tokens: int):
    wait = await limiter.wait_for(tokens)
    if wait > 0:
        print(f"   waiting {wait:.0f} s for token budget")
        await asyncio.sleep(wait)


async def run_answers(args):
    path = results_file("answers", args.setting)
    todo = pending(load_questions(args.split), path)
    count = plan_run(todo, config.EVAL_TOKENS_PER_ANSWER, args.max_tokens)
    print(f"{len(todo)} questions left; {count} fit under {args.max_tokens:,} tokens "
          f"(~{config.EVAL_TOKENS_PER_ANSWER:,} each on {config.DRAFT_MODEL})")
    if args.dry_run or count == 0:
        return

    retriever = Retriever()
    used = 0
    async with httpx.AsyncClient(timeout=60) as client:
        relay = Relay(retriever, client, scenario="eval", source="real", run_name=f"eval_{args.setting}",
                      setting=args.setting, force_full=True, deadline_scale=EVAL_DEADLINE_SCALE,
                      engine=args.engine)
        relay.count = len(read_jsonl(relay.recorder.traces_path))   # keeps request ids unique on resume
        for q in todo[:count]:
            for model, tokens in config.RESERVE_TOKENS["full"].items():
                await wait_for_room(relay.limiters[model], tokens)
            row = await relay.handle(q["question"], question_id=q["id"], true_type=q["type"])
            trace = read_jsonl(relay.recorder.traces_path)[-1]
            used += int(row["tokens_in"]) + int(row["tokens_out"])
            print(f"{q['id']:8} {row['status']:12} {trace.get('outcome', ''):24} {row['total_ms']:>6} ms")
            if row["status"] == "rate_limited":
                print("Groq refused: the daily budget is used up. Run the same command again tomorrow.")
                break
            if row["status"] != "ok":
                continue   # no answer to store; it stays pending and the next run retries it
            append_jsonl(path, answer_record(q, row, trace))
    print(f"used {used:,} tokens; {len(pending(load_questions(args.split), path))} questions still to answer")


# ---- step 3: judging ---------------------------------------------------------
async def run_judge(args):
    answers = {a["id"]: a for a in read_jsonl(results_file("answers", args.setting))}
    path = results_file("judgements", args.setting)
    if args.rejudge:
        path.unlink(missing_ok=True)
    todo = [q for q in pending(load_questions(args.split), path) if q["id"] in answers]
    print(f"{len(todo)} answers to judge with {config.JUDGE_MODEL}")
    if args.dry_run:
        return

    retriever = Retriever()
    chunks = retriever.index_for(config.SETTINGS[args.setting]["size"]).chunks
    by_id = {c["id"]: c for c in chunks}
    todo = scoreable(todo, chunks)
    limiter = ModelLimiter(config.JUDGE_MODEL)

    async with httpx.AsyncClient(timeout=60) as client:
        for q in todo:
            answer = answers[q["id"]]
            unanswerable = q["type"] == "unanswerable"
            if answer["refused"]:
                judgement = refusal_judgement(unanswerable)
            else:
                await wait_for_room(limiter, config.JUDGE_RESERVE_TOKENS)
                passages = [by_id[i] for i in answer["passages"]]
                judgement = await judge(client, limiter, q["question"], answer["answer"], passages, q["expected"])
                await limiter.record_usage(judgement.get("tokens", 0))
            gold = gold_chunk_ids(q, chunks)
            hit = None if unanswerable else is_hit(answer["passages"], gold, len(answer["passages"]))
            label = attribute({"type": q["type"], "refused": answer["refused"], "hit": hit, "judgement": judgement})
            append_jsonl(path, {"id": q["id"], "type": q["type"], "hit": hit, "judgement": judgement,
                                "label": label, "judge_model": config.JUDGE_MODEL})
            print(f"{q['id']:8} {label}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("step", choices=["retrieval", "answers", "judge"])
    parser.add_argument("--split", default="eval", choices=["dev", "eval"])
    parser.add_argument("--setting", default=config.DEFAULT_SETTING)
    parser.add_argument("--method", default="hybrid", choices=["hybrid", "bm25", "vector"])
    parser.add_argument("--engine", default="plain", choices=config.ENGINES)
    parser.add_argument("--max-tokens", type=int, default=config.EVAL_DAILY_TOKEN_CAP)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--rejudge", action="store_true", help="throw away stored judgements and judge again")
    args = parser.parse_args()

    if args.step == "retrieval":
        run_retrieval(args)
    elif args.step == "answers":
        asyncio.run(run_answers(args))
    else:
        asyncio.run(run_judge(args))


if __name__ == "__main__":
    main()
