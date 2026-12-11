"""Build results/eval/report.md from the stored eval results. Every figure shows its n.

  python -m bench.eval_report [--setting A] [--experiments-split dev]

Reads whatever exists: retrieval results are free and usually come first, answers
and judgements arrive over several days, hand grades last. Missing parts are
reported as missing, never filled in.
"""
import argparse
from collections import Counter

from bench import autoscale_sim
from bench.capacity_model import ASSUMPTIONS, capacity_lines, load_inputs
from bench.graph_overhead import OVERHEAD_FILE
from bench.judge_agreement import HAND_GRADES, agreement, graded_rows
from bench.parity import PARITY_FILE
from bench.retrieval_experiments import experiment_lines, load_results
from bench.service_checks import load_service_results, service_lines
from bench.service_load import LOAD_DIR, load_lines, load_runs, ramp_lines
from bench.shard_experiments import load_shard_results, shard_lines
from bench.run_eval import results_file
from groundswell import config
from groundswell.evals.attribution import LABELS
from groundswell.utils import percent, read_jsonl

METHODS = ("bm25", "vector", "hybrid")


def mean(values: list[float]) -> float:
    return sum(values) / len(values)


def summarise_retrieval(rows: list[dict]) -> dict:
    """Retrieval scores per question type and overall ("all").
    Rows without "hit" are unanswerable questions: there was nothing to find."""
    scored = [r for r in rows if "hit" in r]
    groups = {"all": scored}
    for r in scored:
        groups.setdefault(r["type"], []).append(r)
    return {
        name: {
            "n": len(group),
            "hit_rate": mean([r["hit"] for r in group]),
            "mrr": mean([r["reciprocal_rank"] for r in group]),
            "recall_at_k": mean([r["recall_at_k"] for r in group]),
            "recall_at_10": mean([r["recall_at_10"] for r in group]),
        }
        for name, group in groups.items() if group
    }


def count_labels(rows: list[dict]) -> dict:
    counts = {label: 0 for label in LABELS}
    for r in rows:
        counts[r["label"]] += 1
    return counts


def hallucination_rate(judgements: list[dict], answers: dict) -> tuple[int, int]:
    """(answers with an unsupported claim, answers given). Refusals make no claims,
    so they are left out of the denominator."""
    given = [j for j in judgements if not answers[j["id"]]["refused"]]
    return sum(j["label"] == "hallucination" for j in given), len(given)


def retrieval_section(setting: str) -> list[str]:
    k = config.SETTINGS[setting]["k"]
    lines = ["## Retrieval", "",
             f"Setting {setting}. A hit means every evidence item of the question is in the top {k}.", "",
             f"| method | question type | n | hit rate | recall@{k} | recall@{config.EVAL_RETRIEVAL_K} | MRR |",
             "|---|---|---|---|---|---|---|"]
    for method in METHODS:
        rows = read_jsonl(results_file("retrieval", setting, method))
        if not rows:
            lines.append(f"| {method} | not run yet | | | | | |")
            continue
        for name, s in summarise_retrieval(rows).items():
            lines.append(f"| {method} | {name} | {s['n']} | {s['hit_rate']:.3f} | {s['recall_at_k']:.3f} "
                         f"| {s['recall_at_10']:.3f} | {s['mrr']:.3f} |")
    return lines


def answers_section(setting: str) -> list[str]:
    answers = {a["id"]: a for a in read_jsonl(results_file("answers", setting))}
    judgements = read_jsonl(results_file("judgements", setting))
    lines = ["", "## Answers", ""]
    if not judgements:
        return lines + [f"{len(answers)} answers stored, none judged yet."]

    counts = count_labels(judgements)
    lines += [f"{len(answers)} answers stored, {len(judgements)} judged "
              f"by {judgements[0]['judge_model']}.", "",
              "| cause | count |", "|---|---|"]
    lines += [f"| {label} | {percent(count, len(judgements))} |" for label, count in counts.items()]
    hallucinated, given = hallucination_rate(judgements, answers)
    lines += ["", f"Hallucination rate (answers with an unsupported claim / answers given): "
                  f"{percent(hallucinated, given)}"]
    return lines


def judge_section(setting: str) -> list[str]:
    lines = ["", "## Can the judge be trusted", ""]
    if not HAND_GRADES.exists():
        return lines + ["No hand grades yet, so the judge's figures above are unverified."]
    result = agreement(graded_rows(setting))
    return lines + [
        f"The owner graded {result['n']} answers by hand without seeing the judge's grades.", "",
        f"- correctness: the judge agreed on {percent(result['correctness_agree'], result['n'])}",
        f"- hallucination: the judge agreed on {percent(result['hallucination_agree'], result['n'])}",
    ]


def graph_lines(parity: list[dict], overhead: list[dict]) -> list[str]:
    """Stage 2: do the engines agree (bench.parity), and what does the framework cost
    per request (bench.graph_overhead)."""
    lines = ["", "## LangGraph port", ""]
    if not parity:
        lines.append("Parity: not run yet (`python -m bench.parity`).")
    else:
        differing = sum(bool(r["differs"]) for r in parity)
        outcomes = ", ".join(f"{o}: {n}" for o, n in Counter(r["plain"] for r in parity).most_common())
        lines += [f"Parity on the stand-in: {differing} of {len(parity)} runs differ between the engines.",
                  f"Outcomes covered: {outcomes}."]
    lines.append("")
    if not overhead:
        return lines + ["Overhead: not run yet (`python -m bench.graph_overhead`)."]
    by_key = {(r["path"], r["engine"]): r for r in overhead}
    lines += ["Per-request time with an instant model and search: the orchestration alone.", "",
              "| path | n | plain p50 ms | graph p50 ms | graph cost |", "|---|---|---|---|---|"]
    for path in dict.fromkeys(r["path"] for r in overhead):
        plain, graph = by_key[(path, "plain")], by_key[(path, "graph")]
        lines.append(f"| {path} | {graph['n']} | {plain['p50_ms']:.3f} | {graph['p50_ms']:.3f} "
                     f"| {graph['p50_ms'] - plain['p50_ms']:+.3f} |")
    return lines


def load_capacity_lines(runs: dict, steps: list[dict], autoscale_rows: list[dict], inputs: dict,
                        assumptions: dict) -> list[str]:
    users = f"{assumptions['concurrent_users']:,}"
    return (["", "## Load and capacity (stage 4c)", "", "### Load runs", "", *load_lines(runs),
             "", "### Ramp: the most this laptop sustains", "", *ramp_lines(steps),
             "", "### Autoscaling rules, replayed", "", *autoscale_sim.autoscale_lines(autoscale_rows),
             "", f"### Capacity for {users} concurrent users", "", *capacity_lines(inputs, assumptions)])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--setting", default=config.DEFAULT_SETTING)
    parser.add_argument("--experiments-split", default="eval", choices=["dev", "eval"],
                        help="which split's retrieval experiments to show (dev while tuning)")
    args = parser.parse_args()

    lines = ["# Evaluation report", "", "Generated by `python -m bench.eval_report`. Do not edit by hand.", ""]
    lines += retrieval_section(args.setting) + answers_section(args.setting) + judge_section(args.setting)
    lines += graph_lines(read_jsonl(PARITY_FILE), read_jsonl(OVERHEAD_FILE))
    lines += experiment_lines(load_results(args.experiments_split), args.experiments_split)
    lines += shard_lines(load_shard_results())
    lines += service_lines(load_service_results())
    lines += load_capacity_lines(load_runs(), read_jsonl(LOAD_DIR / "ramp.steps.jsonl"),
                                 read_jsonl(autoscale_sim.OUT), load_inputs(), ASSUMPTIONS)
    path = config.EVAL_RESULTS_DIR / "report.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
