from bench.eval_report import count_labels, graph_lines, hallucination_rate, percent, summarise_retrieval


def row(kind, hit, rr, recall_k=None, recall_10=1.0):
    return {"type": kind, "hit": hit, "reciprocal_rank": rr,
            "recall_at_k": 1.0 if recall_k is None and hit else (recall_k or 0.0), "recall_at_10": recall_10}


def test_summarise_retrieval_reports_rate_and_n_per_type():
    rows = [row("lookup", True, 1.0), row("lookup", False, 0.0), row("table", True, 0.5)]
    s = summarise_retrieval(rows)
    assert s["lookup"] == {"n": 2, "hit_rate": 0.5, "mrr": 0.5, "recall_at_k": 0.5, "recall_at_10": 1.0}
    assert s["all"]["n"] == 3
    assert s["all"]["mrr"] == 0.5


def test_unanswerable_questions_are_not_part_of_retrieval_scores():
    rows = [row("lookup", True, 1.0), {"type": "unanswerable", "retrieved": ["x"]}]
    s = summarise_retrieval(rows)
    assert s["all"]["n"] == 1
    assert "unanswerable" not in s


def test_count_labels_includes_zero_counts():
    counts = count_labels([{"label": "ok"}, {"label": "ok"}])
    assert counts["ok"] == 2
    assert counts["hallucination"] == 0


def test_hallucination_rate_is_over_answers_given_not_all_questions():
    answers = {"q1": {"refused": False}, "q2": {"refused": False}, "q3": {"refused": True}}
    judgements = [{"id": "q1", "label": "hallucination"}, {"id": "q2", "label": "ok"}, {"id": "q3", "label": "ok"}]
    assert hallucination_rate(judgements, answers) == (1, 2)


def test_percent_shows_the_count_behind_it():
    assert percent(1, 4) == "25.0% (1/4)"
    assert percent(0, 0) == "n/a (0/0)"


def test_graph_lines_report_parity_and_overhead_with_n():
    parity = [{"plain": "answered", "graph": "answered", "differs": []},
              {"plain": "refused_low_score", "graph": "refused_low_score", "differs": ["tokens"]}]
    overhead = [{"path": "answered", "engine": "plain", "n": 500, "p50_ms": 0.1, "p95_ms": 0.2},
                {"path": "answered", "engine": "graph", "n": 500, "p50_ms": 5.1, "p95_ms": 9.2}]
    text = "\n".join(graph_lines(parity, overhead))
    assert "1 of 2" in text                       # pairs that differ, with n
    assert "answered: 1" in text and "refused_low_score: 1" in text
    assert "| answered | 500 | 0.100 | 5.100 | +5.000 |" in text


def test_graph_lines_say_what_is_missing():
    assert "not run yet" in "\n".join(graph_lines([], []))


def test_load_and_capacity_sections_appear_and_say_what_to_run():
    from bench.capacity_model import ASSUMPTIONS, missing
    from bench.eval_report import load_capacity_lines
    gone = missing("python -m bench.service_load ramp")
    inputs = {key: gone for key in ("knee_served_per_s", "knee_counts", "cpu_s_per_answer", "time_in_system_s",
                                    "redis_calls_per_request", "redis_usec_per_request", "tokens_per_answer",
                                    "mb_per_process")}
    lines = load_capacity_lines(runs={}, steps=[], autoscale_rows=[], inputs=inputs, assumptions=ASSUMPTIONS)
    titles = [line for line in lines if line.startswith("## ") or line.startswith("### ")]
    assert titles == ["## Load and capacity (stage 4c)", "### Load runs", "### Ramp: the most this laptop sustains",
                      "### Autoscaling rules, replayed", "### Capacity for 100,000 concurrent users"]
    text = "\n".join(lines)
    assert text.count("Not run yet") == 3
    assert "not measured: run python -m bench.service_load ramp" in text
