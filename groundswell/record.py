"""Writes what happened: one CSV row + one trace line per request.

Each run writes its own files under results/runs/, and bench/merge_results.py joins them
into results/results.csv. That way parallel load runs never write to the same file.
"""
import csv
from pathlib import Path

from groundswell import config
from groundswell.utils import append_jsonl

COLUMNS = ["request_id", "scenario", "source", "start_time", "first_token_ms", "total_ms",
           "status", "retries", "tokens_in", "tokens_out", "retrieval_setting", "answer_grade"]


class Recorder:
    def __init__(self, run_name: str):
        runs = config.RESULTS_DIR / "runs"
        runs.mkdir(parents=True, exist_ok=True)
        self.csv_path = runs / f"{run_name}.csv"
        self.traces_path = runs / f"{run_name}.traces.jsonl"

    def write(self, row: dict, trace: dict):
        is_new = not self.csv_path.exists()
        with open(self.csv_path, "a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=COLUMNS)
            if is_new:
                writer.writeheader()
            writer.writerow({column: row.get(column, "") for column in COLUMNS})
        append_jsonl(self.traces_path, {"request_id": row["request_id"], **trace})


def read_rows(path: Path) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))
