"""Measured p90s for admission (relay/config.py RESERVE_TOKENS, SERVICE_P90_S, STEP_P90_S),
from the real eval traces. Prints the numbers; config.py is updated by hand with a comment.

  python -m bench.admission_numbers
"""
from groundswell import config
from groundswell.utils import percentile, read_jsonl


def main():
    traces = [t for path in (config.RESULTS_DIR / "runs").glob("eval_[A-D].traces.jsonl")
              for t in read_jsonl(path)]
    per_model = {config.DRAFT_MODEL: [], config.CHECK_MODEL: []}
    work_s, step_ms = [], {"draft": [], "check": []}
    for t in traces:
        for model in per_model:
            per_model[model].append(sum(c["tokens_in"] + c["tokens_out"] for c in t["calls"] if c["model"] == model))
        split = t["time_split_ms"]
        work_s.append((split["working"] + split["retrying"]) / 1000)
        for c in t["calls"]:
            if c["status"] == "ok":
                step_ms["draft" if c["purpose"] in ("draft", "redraft") else "check"].append(c["ms"])

    print(f"{len(traces)} real eval requests")
    for model, values in per_model.items():
        print(f"  tokens per request on {model}: p50 {percentile(values, 50)}  p90 {percentile(values, 90)}")
    print(f"  work time per request (s): p50 {percentile(work_s, 50):.1f}  p90 {percentile(work_s, 90):.1f}")
    for step, values in step_ms.items():
        print(f"  {step} call (ms): p50 {percentile(values, 50)}  p90 {percentile(values, 90)}  p99 {percentile(values, 99)}")


if __name__ == "__main__":
    main()
