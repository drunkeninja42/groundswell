"""The owner's check of the model-drafted questions. Run it in your own terminal:

  .venv\\Scripts\\python -m bench.review_drafts

For each draft it shows the question, the expected answer, the evidence quote and
the passage the model read. Answer y (keep), n (drop), e (keep, but fix the
expected answer), r (keep, but rewrite the question) or q (stop). Kept drafts go to questions.jsonl as verified,
dropped ones to rejected.jsonl, so stopping and rerunning picks up where you left off.

Why a human checks: a model-written question can be ambiguous, or its expected
answer can be wrong. Scoring against a wrong gold answer would blame the pipeline
for the label's mistake.
"""
from bench.draft_questions import DRAFTS, points_at_passage
from groundswell import config
from groundswell.ingest import build_chunks
from groundswell.utils import append_jsonl, read_jsonl

REJECTED = config.DATA_DIR / "eval" / "rejected.jsonl"

# What the owner should check, per question type.
CHECKS = {
    "lookup": "Is the answer clearly in the passage, and is the question clear without seeing it?",
    "table": "Does the number match the row and column the question names?",
    "cross_paper": "Do both passages really address the point, and does the answer state both sides?",
    "unanswerable": "Is the answer really NOT in the passage? (Gold is a refusal.)",
    "trap": "Is the question's assumption really false, and does the answer correct it?",
}


def to_review(drafts: list[dict], questions: list[dict], rejected: list[dict]) -> list[dict]:
    """Drafts the owner has not decided on yet."""
    decided = {q["id"] for q in questions} | {r["id"] for r in rejected}
    return [d for d in drafts if d["id"] not in decided]


def accept(draft: dict, expected: str | None = None, question: str | None = None) -> dict:
    """The draft as a verified question, optionally with a corrected answer or question."""
    return {**draft, "verified": True, "expected": expected or draft["expected"],
            "question": question or draft["question"]}


def render(draft: dict, chunks: dict) -> str:
    lines = [f"--- {draft['id']}  {draft['type']}  ({draft['split']}) ---",
             f"CHECK: {CHECKS[draft['type']]}", "",
             f"Q: {draft['question']}", f"A: {draft['expected']}"]
    if points_at_passage(draft["question"]):
        lines.append("WARNING: the question points at 'the passage'. A user has none: "
                     "[r]ewrite it to name the paper or method, or drop it.")
    for item in draft["evidence"]:
        lines.append(f'quote [{item["paper"]}]: "{item["quote"]}"')
    for chunk_id in draft["source_chunks"]:
        lines += ["", f"passage {chunk_id}:", chunks[chunk_id]["text"]]
    return "\n".join(lines)


def main():
    chunks = {c["id"]: c for c in build_chunks(config.SETTINGS[config.DEFAULT_SETTING]["size"])}
    todo = to_review(read_jsonl(DRAFTS), read_jsonl(config.EVAL_QUESTIONS), read_jsonl(REJECTED))
    print(f"{len(todo)} drafts to review")
    for n, draft in enumerate(todo, start=1):
        print(f"\n[{n}/{len(todo)}]\n{render(draft, chunks)}\n")
        choice = ""
        while choice not in ("y", "n", "e", "r", "q"):
            choice = input("keep? [y]es / [n]o / [e]dit answer / [r]ewrite question / [q]uit: ").strip().lower()
        if choice == "q":
            break
        if choice == "n":
            append_jsonl(REJECTED, {"id": draft["id"]})
            continue
        expected = input("correct answer: ").strip() if choice == "e" else None
        question = input("question: ").strip() if choice == "r" else None
        append_jsonl(config.EVAL_QUESTIONS, accept(draft, expected, question))
    kept = [q for q in read_jsonl(config.EVAL_QUESTIONS) if q["verified"]]
    print(f"verified questions: {sum(q['split'] == 'eval' for q in kept)} eval, "
          f"{sum(q['split'] == 'dev' for q in kept)} dev")


if __name__ == "__main__":
    main()
