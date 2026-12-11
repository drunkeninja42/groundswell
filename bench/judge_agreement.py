"""Is the automatic judge any good? Compare its grades with grades given by hand.

  python -m bench.judge_agreement export --n 30     # writes results/eval/hand_grades.csv
  (the owner fills the two empty columns, without looking at the judge's grades)
  python -m bench.judge_agreement compare

The export leaves the judge's grades out, so the hand grading is blind.
"""
import argparse
import csv
import random

from bench.run_eval import results_file
from groundswell import config
from groundswell.evals.questions import load_questions
from groundswell.retrieve import Retriever
from groundswell.utils import read_jsonl

HAND_GRADES = config.EVAL_RESULTS_DIR / "hand_grades.csv"
COLUMNS = ["id", "question", "expected", "answer", "passages",
           "owner_correctness", "owner_hallucination"]


def agreement(rows: list[dict]) -> dict:
    """Count the rows where the owner and the judge gave the same grade."""
    return {
        "n": len(rows),
        "correctness_agree": sum(r["owner_correctness"] == r["judge_correctness"] for r in rows),
        "hallucination_agree": sum(r["owner_hallucination"] == r["judge_hallucination"] for r in rows),
    }


def judge_grades(judgement: dict) -> dict:
    """The judge's output in the same words the owner uses in the CSV."""
    unsupported = any(not c["supported"] for c in judgement["claims"])
    return {"judge_correctness": judgement["correctness"],
            "judge_hallucination": "yes" if unsupported else "no"}


def sample_across_labels(judgements: list[dict], n: int, seed: int = 0) -> list[dict]:
    """Take answers from every label in turn, so rare failures are graded too
    and the sample is not 30 easy correct answers."""
    rng = random.Random(seed)
    by_label = {}
    for j in judgements:
        by_label.setdefault(j["label"], []).append(j)
    for group in by_label.values():
        rng.shuffle(group)
    picked = []
    while len(picked) < n and any(by_label.values()):
        for label in sorted(by_label):
            if by_label[label] and len(picked) < n:
                picked.append(by_label[label].pop())
    return picked


def export(args):
    questions = {q["id"]: q for q in load_questions(args.split)}
    answers = {a["id"]: a for a in read_jsonl(results_file("answers", args.setting))}
    judged = [j for j in read_jsonl(results_file("judgements", args.setting))
              if "error" not in j["judgement"] and not answers[j["id"]]["refused"]]
    chunks = Retriever().index_for(config.SETTINGS[args.setting]["size"]).chunks
    text_of = {c["id"]: c["text"] for c in chunks}

    with open(HAND_GRADES, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS)
        writer.writeheader()
        for j in sample_across_labels(judged, args.n):
            q, a = questions[j["id"]], answers[j["id"]]
            passages = "\n\n".join(f"[{i}] {text_of[i]}" for i in a["passages"])
            writer.writerow({"id": q["id"], "question": q["question"], "expected": q["expected"],
                             "answer": a["answer"], "passages": passages,
                             "owner_correctness": "", "owner_hallucination": ""})
    print(f"wrote {HAND_GRADES}. Fill owner_correctness (correct / partial / wrong) and "
          f"owner_hallucination (yes if any claim is not in the passages, else no).")


def graded_rows(setting: str) -> list[dict]:
    """The hand-graded rows, each joined with the judge's grades for the same answer."""
    judgements = {j["id"]: j["judgement"] for j in read_jsonl(results_file("judgements", setting))}
    with open(HAND_GRADES, newline="", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["owner_correctness"] and r["owner_hallucination"]]
    return [{**r, **judge_grades(judgements[r["id"]])} for r in rows]


def compare(args):
    rows = graded_rows(args.setting)
    result = agreement(rows)
    print(f"correctness:   judge agrees with the owner on {result['correctness_agree']} of {result['n']}")
    print(f"hallucination: judge agrees with the owner on {result['hallucination_agree']} of {result['n']}")
    for r in rows:
        if r["owner_correctness"] != r["judge_correctness"] or r["owner_hallucination"] != r["judge_hallucination"]:
            print(f"  {r['id']}: owner {r['owner_correctness']}/{r['owner_hallucination']}  "
                  f"judge {r['judge_correctness']}/{r['judge_hallucination']}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("step", choices=["export", "compare"])
    parser.add_argument("--n", type=int, default=30)
    parser.add_argument("--split", default="eval")
    parser.add_argument("--setting", default=config.DEFAULT_SETTING)
    args = parser.parse_args()
    export(args) if args.step == "export" else compare(args)


if __name__ == "__main__":
    main()
