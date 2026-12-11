from bench.parity import compare

RUN = {"status": "ok", "outcome": "answered", "reply": "Six layers.", "purposes": ["draft", "check"],
       "total_ms": 812, "start_time": "2026-12-02T10:00:00.000", "request_id": "parity_plain-0001"}


def test_equal_runs_have_no_differences():
    assert compare(RUN, dict(RUN)) == []


def test_a_different_outcome_is_reported_by_name():
    assert compare(RUN, {**RUN, "outcome": "refused_failed_check"}) == ["outcome"]


def test_timing_and_ids_are_ignored():
    other = {**RUN, "total_ms": 990, "start_time": "2026-12-02T10:00:05.000", "request_id": "parity_graph-0001"}
    assert compare(RUN, other) == []
