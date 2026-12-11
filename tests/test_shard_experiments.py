from bench.shard_experiments import shard_lines

PARITY = [{"same_top10": True, "shards": 2, "candidates": 1000}, {"same_top10": False, "shards": 2, "candidates": 1000}]
STATS = [{"same_top4": False, "chunks_changed": 1, "shards": 2}, {"same_top4": True, "chunks_changed": 0, "shards": 2}]
HEDGING = [{"mode": "no hedging", "n": 500, "p50_ms": 39.6, "p95_ms": 74.4, "p99_ms": 550.9, "hedges": 0,
            "shard_calls": 1000, "hedge_after_ms": 69.4, "shards": 2, "replicas": 2, "concurrency": 2,
            "hedge_budget": 0.05, "slow": {"shard": 0, "replica": 0, "delay_ms": 500, "slow_share": 0.1}},
           {"mode": "hedged", "n": 500, "p50_ms": 44.0, "p95_ms": 119.5, "p99_ms": 471.2, "hedges": 50,
            "shard_calls": 1000, "hedge_after_ms": 69.4, "shards": 2, "replicas": 2, "concurrency": 2,
            "hedge_budget": 0.05, "slow": {"shard": 0, "replica": 0, "delay_ms": 500, "slow_share": 0.1}}]


BATCHING = [{"kind": "capacity", "texts": "questions", "max_batch": 1, "n": 1024, "rounds": 3, "per_s": 45.4,
             "max_wait_ms": 5},
            {"kind": "capacity", "texts": "questions", "max_batch": 16, "n": 1024, "rounds": 3, "per_s": 38.8,
             "max_wait_ms": 5},
            {"kind": "capacity", "texts": "one length", "max_batch": 1, "n": 1024, "rounds": 3, "per_s": 50.0,
             "max_wait_ms": 5},
            {"kind": "capacity", "texts": "one length", "max_batch": 16, "n": 1024, "rounds": 3, "per_s": 80.1,
             "max_wait_ms": 5},
            {"kind": "open_loop", "max_batch": 16, "load_share": 2.0, "rate_per_s": 420.8, "n": 600,
             "p50_ms": 12.5, "p95_ms": 20.1, "p99_ms": 25.0, "mean_batch": 6.2, "max_wait_ms": 5}]


BM25 = [{"method": "rank_bm25", "chunks": 10934, "n": 123, "p50_ms": 34.5, "p95_ms": 40.0, "p99_ms": 45.0,
         "same_scores": 123},
        {"method": "postings", "chunks": 10934, "n": 123, "p50_ms": 0.2, "p95_ms": 0.4, "p99_ms": 0.5,
         "same_scores": 123}]


def test_bm25_lines():
    text = "\n".join(shard_lines({"bm25": BM25}))
    assert "| inverted index | 123 | 0.2 | 0.4 | 0.5 |" in text
    assert "10934 chunks" in text
    assert "identical scores on 100.0% (123/123)" in text


def test_batching_lines():
    text = "\n".join(shard_lines({"batching": BATCHING}))
    assert "| 16 | 38.8 | 80.1 |" in text                      # capacity: real questions vs no padding
    assert "| 420.8 (2x) | 16 | 600 | 12.5 | 20.1 | 25.0 | 6.2 |" in text
    assert "n=1024" in text and "median of 3 rounds" in text


def test_shard_lines_give_every_figure_its_n():
    text = "\n".join(shard_lines({"parity": PARITY, "stats": STATS, "hedging": HEDGING}))
    assert "50.0% (1/2)" in text                                  # parity, with n
    assert "top 4 changed on 50.0% (1/2)" in text                 # local statistics
    assert "| hedged | 500 | 44.0 | 119.5 | 471.2 | 5.0% (50/1000) |" in text
    assert "500 ms on 10% of its requests" in text


def test_shard_lines_say_what_is_missing():
    assert "\n".join(shard_lines({})).lower().count("not run yet") == 5


def test_hedging_rows_say_which_timer_ran():
    from bench.shard_experiments import hedging_base
    assert hedging_base()["timer"] == "fine (1 ms)"


def test_hedging_lines_name_the_timer_and_flag_old_coarse_rows():
    from bench.shard_experiments import hedging_lines
    fine = [{**row, "timer": "fine (1 ms)"} for row in HEDGING]
    assert "Timer: fine (1 ms)" in "\n".join(hedging_lines(fine))
    assert "Timer: coarse (Windows default, ~15.6 ms)" in "\n".join(hedging_lines(HEDGING))
