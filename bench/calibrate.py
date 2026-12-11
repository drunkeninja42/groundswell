"""Calibrate the stand-in from REAL measurements (design §9).

Reads the probe (results/probe_raw.jsonl) and the real eval traces, and writes
standin/calibration.json:
  per model: time to first answer token, and answer tokens per second    <- probe + real eval calls
  reasoning share of output tokens                                        <- probe
  output tokens per call type (draft / check)                             <- eval traces
  check failure rate and NOT_IN_PAPERS rate                               <- eval traces (printed as knobs)

  python -m bench.calibrate
"""
import json

from groundswell import config
from groundswell.utils import read_jsonl

OUT = config.ROOT / "standin" / "calibration.json"
MIN_SAMPLES = 5   # fewer real samples than this and we keep the provisional numbers


def from_probe(probes):
    models = {}
    reasoning, output = 0, 0
    for p in probes:
        if p["status"] != "ok" or not p["first_token_ms"]:
            continue
        stream_s = (p["ms"] - p["first_token_ms"]) / 1000
        answer_tokens = p["tokens_out"] - p["reasoning_tokens"]
        model = models.setdefault(p["model"], {"first_token_ms": [], "tokens_per_s": []})
        model["first_token_ms"].append(round(p["first_token_ms"]))
        if stream_s > 0.05 and answer_tokens > 0:
            model["tokens_per_s"].append(round(answer_tokens / stream_s))
        reasoning += p["reasoning_tokens"]
        output += p["tokens_out"]
    return models, (reasoning / output if output else None)


def latency_from_eval(traces, models):
    """Add per-call latency from the real eval: real prompts (~1,500 tokens of passages)
    are bigger than the probe's, so this keeps the stand-in's timing realistic."""
    for t in traces:
        for call in t.get("calls", []):
            if call["status"] != "ok" or not call["first_token_ms"]:
                continue
            model = models.setdefault(call["model"], {"first_token_ms": [], "tokens_per_s": []})
            model["first_token_ms"].append(round(call["first_token_ms"]))
            stream_s = (call["ms"] - call["first_token_ms"]) / 1000
            answer_tokens = call["tokens_out"] - call["reasoning_tokens"]
            if stream_s > 0.05 and answer_tokens > 0:
                model["tokens_per_s"].append(round(answer_tokens / stream_s))


def from_eval(traces):
    lengths = {"draft": [], "check": []}
    checks, failed, drafted, not_in_papers = 0, 0, 0, 0
    for t in traces:
        for call in t.get("calls", []):
            purpose = "draft" if call["purpose"] in ("draft", "redraft") else call["purpose"]
            if call["status"] == "ok" and purpose in lengths:
                lengths[purpose].append(call["tokens_out"])
        for check in t.get("checks", []):
            # Count failures from BOTH the code check and the model check: the stand-in's
            # stitched drafts always cite correctly, so its (model) check must fail as often
            # as either real check did, or load runs would contain too few redrafts.
            checks += 1
            failed += check["verdict"] != "pass"
        if any(c["purpose"] == "draft" for c in t.get("calls", [])):
            drafted += 1
            not_in_papers += t.get("outcome") == "refused_not_in_papers"
    rates = {
        "check_fail_rate": round(failed / checks, 3) if checks else None,
        "not_in_papers_rate": round(not_in_papers / drafted, 3) if drafted else None,
    }
    return lengths, rates, checks, drafted


def main():
    calibration = json.loads(OUT.read_text())
    probes = read_jsonl(config.RESULTS_DIR / "probe_raw.jsonl")
    eval_traces = [t for path in (config.RESULTS_DIR / "runs").glob("eval_[A-D].traces.jsonl")
                   for t in read_jsonl(path)]

    models, reasoning_share = from_probe(probes)
    latency_from_eval(eval_traces, models)
    for model, values in models.items():
        if min(len(v) for v in values.values()) >= MIN_SAMPLES:
            calibration["models"][model] = values
            print(f"{model}: {len(values['first_token_ms'])} first-token samples (probe + real eval)")
    if reasoning_share is not None:
        calibration["reasoning_share"] = round(reasoning_share, 3)

    lengths, rates, checks, drafted = from_eval(eval_traces)
    for purpose, values in lengths.items():
        if len(values) >= MIN_SAMPLES:
            calibration["output_tokens"][purpose] = values
    calibration["_note"] = (f"Calibrated from {len(probes)} probe calls and {len(eval_traces)} real eval "
                            f"requests ({checks} checks, {drafted} drafts) by bench/calibrate.py.")
    calibration["knobs"] = {k: v for k, v in rates.items() if v is not None}   # the stand-in loads these
    OUT.write_text(json.dumps(calibration, indent=1))
    print(calibration["_note"])
    print("Measured stand-in knobs:", calibration["knobs"])


if __name__ == "__main__":
    main()
