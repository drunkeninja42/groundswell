"""Zero-token pilot: replay the CURRENT citation check on every real draft we already have.

Shows which drafts the check stops now, and why — so format bugs are found on stored
outputs before spending tokens on a new run.

  python -m bench.replay_checks
"""
from collections import Counter

from groundswell import config
from groundswell.checks import citation_check, clean_dashes
from groundswell.ingest import build_chunks
from groundswell.utils import read_jsonl


def main():
    stopped, total = Counter(), 0
    for path in sorted((config.RESULTS_DIR / "runs").glob("eval*.traces.jsonl")):
        if "dev" in path.name:
            continue
        for t in read_jsonl(path):
            retrieval = t.get("retrieval", {})
            size = config.SETTINGS[retrieval["setting"]]["size"] if retrieval else 300
            hits = [{"id": h["id"], "text": chunk_text(size, h["id"])} for h in retrieval.get("hits", [])]
            for check in t.get("checks", []):
                total += 1
                ok, problems = citation_check(clean_dashes(check["draft"]), hits)
                if not ok:
                    reason = problems[0].split(",")[0].split('"')[0].strip()
                    stopped[reason] += 1
                    print(f"{path.stem.split('.')[0]:18} {t['question_id']} round {check['round']}: {problems}")
    print(f"\n{total} drafts replayed; stopped by the code check now: {sum(stopped.values())}")
    for reason, n in stopped.most_common():
        print(f"  {n} x {reason}")


def chunk_text(size: int, chunk_id: str) -> str:
    """Ids repeat across chunk sizes (AIAYN-c7 exists at 300 and 800 tokens), so look up by both."""
    return build_chunks_by_id(size)[chunk_id]


_BY_SIZE = {}


def build_chunks_by_id(size: int) -> dict:
    if size not in _BY_SIZE:
        _BY_SIZE[size] = {c["id"]: c["text"] for c in build_chunks(size)}
    return _BY_SIZE[size]


if __name__ == "__main__":
    main()
