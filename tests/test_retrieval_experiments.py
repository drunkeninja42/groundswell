from bench.retrieval_experiments import aliases, experiment_lines, latency_summary, papers_named, take_turns

CORPUS = {
    "AIAYN": {"title": "Attention Is All You Need"},
    "MOSHI": {"title": "Moshi: a speech-text foundation model for real-time dialogue"},
    "HNET": {"title": "Dynamic Chunking for End-to-End Hierarchical Sequence Modeling"},
    "P2410_00037": {"title": "Scaling Laws: A Study"},
    "P2609_17509": {"title": "LACE: Layer-Wise Compression for Dynamic Frame Rate Codecs"},
}


def test_the_first_cold_query_is_left_out_of_latency():
    summary = latency_summary([900.0, 10.0, 20.0, 30.0])
    assert summary == {"n": 3, "p50_ms": 20.0, "p95_ms": 30.0}


def test_a_paper_is_known_by_its_title_its_short_name_and_its_key():
    assert aliases("MOSHI", CORPUS["MOSHI"]["title"]) == {
        "moshi a speechtext foundation model for realtime dialogue", "moshi"}
    assert "hnet" in aliases("HNET", CORPUS["HNET"]["title"])
    assert aliases("P2410_00037", CORPUS["P2410_00037"]["title"]) == {"scaling laws a study", "scaling laws"}


def test_papers_named_finds_each_paper_a_question_mentions():
    question = "How does H-Net's chunking differ from the tokenizer in Moshi?"
    assert papers_named(question, CORPUS) == ["HNET", "MOSHI"]
    assert papers_named("What is the learning rate?", CORPUS) == []


def test_a_name_inside_another_word_is_not_a_mention():
    """'LACE' is inside 'placement'; only whole words count."""
    assert papers_named("How does the placement of normalization in H-Net differ?", CORPUS) == ["HNET"]


def test_take_turns_interleaves_per_paper_results_without_repeats():
    assert take_turns([["a1", "a2", "a3"], ["b1", "b2"]], 4) == ["a1", "b1", "a2", "b2"]
    assert take_turns([["a1"], ["b1", "b2", "b3"]], 3) == ["a1", "b1", "b2"]


def latency(p50):
    return {"n": 17, "p50_ms": p50, "p95_ms": p50 * 2}


RESULTS = {
    "fusion": [{"candidates": 100, "questions": 123, "top10_kept": 0.93, "same_top4": 0.927}],
    "ann": [{"data": "real corpus", "vectors": 10934, "queries": 123, "index": "flat", "build_s": 0.3,
             "latency": latency(2.5), "recall_at_10": 1.0},
            {"data": "real corpus", "vectors": 10934, "queries": 123, "index": "hnsw", "hnsw_m": 32,
             "ef_search": 64, "build_s": 0.7, "latency": latency(0.3), "recall_at_10": 0.992}],
    "methods": [{"method": "bm25", "id": "q1", "type": "lookup", "hit": True, "recall_at_k": 1.0,
                 "recall_at_10": 1.0, "reciprocal_rank": 1.0},
                {"method": "bm25", "id": "q2", "type": "unanswerable"},
                {"method": "bm25", "latency": latency(120.0)}],
    "rerank": [{"candidates": 10, "n": 14, "recall_at_4": 0.5, "hit_rate": 0.43, "latency": latency(1600.0)}],
    "router": [{"id": "q10", "papers_named": ["A", "B"], "routed": True,
                "plain": {"hit": False, "recall_at_10": 0.5}, "router": {"hit": True, "recall_at_10": 1.0}},
               {"id": "q11", "papers_named": ["A"], "routed": False,
                "plain": {"hit": False, "recall_at_10": 0.0}, "router": {"hit": False, "recall_at_10": 0.0}}],
}


def test_experiment_lines_give_every_figure_its_n():
    text = "\n".join(experiment_lines(RESULTS, "eval"))
    assert "| 100 | 123 | 0.930 | 0.927 |" in text                     # fusion, over 123 questions
    assert "| real corpus | 10934 | hnsw | 64 | 123 | 0.992 | 0.30 | 0.60 | 0.7 |" in text
    assert "| bm25 | 1 | 1.000 | 1.000 | 1.000 | 1.000 | 17 | 120.00 | 240.00 |" in text
    assert "| 10 | 14 | 0.500 | 0.430 | 17 | 1600.00 | 3200.00 |" in text
    assert "routed 1 of 2" in text and "plain hit rate 0.0% (0/1), router 100.0% (1/1)" in text


def test_experiment_lines_say_what_is_missing():
    text = "\n".join(experiment_lines({}, "dev"))
    assert text.lower().count("not run yet") == 5
