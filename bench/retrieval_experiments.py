"""Stage 3: the retrieval experiments. Local only, zero Groq tokens.

  .venv\\Scripts\\python -m bench.retrieval_experiments fusion            # no labels needed
  .venv\\Scripts\\python -m bench.retrieval_experiments ann               # no labels needed
  .venv\\Scripts\\python -m bench.retrieval_experiments methods --split dev
  .venv\\Scripts\\python -m bench.retrieval_experiments rerank  --split dev
  .venv\\Scripts\\python -m bench.retrieval_experiments router  --split dev

Settings are chosen on dev and reported once on eval. Each experiment writes one
file under results/retrieval/; bench.eval_report turns them into tables.
"""
import argparse
import re
import time

import faiss
import numpy as np

from bench.run_eval import score_retrieval
from groundswell import config
from groundswell.corpus import load_corpus
from groundswell.evals.questions import load_questions, unresolved
from groundswell.retrieve import Retriever, build_faiss
from groundswell.utils import append_jsonl, percent, percentile, read_jsonl

OUT = config.RESULTS_DIR / "retrieval"
FUSION_SIZES = (50, 100, 200, 400, 1000)
RERANK_CANDIDATES = (10, 15, 30, 50)
SYNTHETIC_VECTORS = 100_000   # 1M x 384 floats is 1.5 GB; this machine has under 1 GB free
SYNTHETIC_QUERIES = 200
EF_SWEEP = (16, 64, 256, 1024)  # HNSW candidates explored per query
CORPUS_LIKE_NOISE = 0.02        # per-dimension noise on copied chunk vectors (norm ~0.4 before renormalising)
MIN_ALIAS_CHARS = 4           # shorter names ("LM") would match inside other words


def latency_summary(times_ms: list[float]) -> dict:
    """The first query is left out: it pays for loading models, not for searching."""
    warm = times_ms[1:]
    return {"n": len(warm), "p50_ms": round(percentile(warm, 50), 2), "p95_ms": round(percentile(warm, 95), 2)}


def timed(search) -> tuple[list, float]:
    started = time.perf_counter()
    hits = search()
    return hits, (time.perf_counter() - started) * 1000


def fresh(name: str):
    path = OUT / f"{name}.jsonl"
    path.unlink(missing_ok=True)   # free and repeatable, so always a fresh file
    return path


def scored_questions(split: str, chunks: list[dict]) -> list[dict]:
    broken = set(unresolved(load_questions(split), chunks))
    return [q for q in load_questions(split) if q["id"] not in broken]


# ---- fusion: how many candidates per method? (no labels) ----------------------------
def run_fusion(retriever: Retriever, args):
    """Top-N fusion against fusion over every chunk, on question texts alone."""
    texts = [q["question"] for q in read_jsonl(config.EVAL_QUESTIONS)]
    texts += [d["question"] for d in read_jsonl(config.DATA_DIR / "eval" / "drafts.jsonl")]
    chosen = config.FUSION_CANDIDATES

    def top10(n):
        config.FUSION_CANDIDATES = n
        return [[h["id"] for h in retriever.search(t, "A", "hybrid", k=10)] for t in texts]

    full = top10(len(retriever.index_for(300).chunks))
    path = fresh("fusion")
    for n in FUSION_SIZES:
        got = top10(n)
        append_jsonl(path, {"candidates": n, "questions": len(texts),
                            "top10_kept": sum(len(set(a) & set(b)) for a, b in zip(full, got)) / (10 * len(texts)),
                            "same_top4": sum(a[:4] == b[:4] for a, b in zip(full, got)) / len(texts)})
    config.FUSION_CANDIDATES = chosen


# ---- methods: BM25 vs vectors vs hybrid vs hybrid + reranker ------------------------
METHODS = {"bm25": ("A", "bm25"), "vector": ("A", "vector"), "hybrid": ("A", "hybrid"),
           "hybrid+rerank": ("D", "hybrid")}


def run_methods(retriever: Retriever, args):
    chunks = retriever.index_for(300).chunks
    questions = scored_questions(args.split, chunks)
    path = fresh(f"methods_{args.split}")
    for name, (setting, method) in METHODS.items():
        times = []
        for q in questions:
            hits, ms = timed(lambda: retriever.search(q["question"], setting, method, k=config.EVAL_RETRIEVAL_K))
            times.append(ms)
            append_jsonl(path, {"method": name, **score_retrieval(q, [h["id"] for h in hits], chunks,
                                                                   config.SETTINGS[setting]["k"])})
        append_jsonl(path, {"method": name, "latency": latency_summary(times)})


# ---- rerank: what each extra candidate buys, and costs -------------------------------
def run_rerank(retriever: Retriever, args):
    chunks = retriever.index_for(300).chunks
    questions = scored_questions(args.split, chunks)
    path = fresh(f"rerank_{args.split}")
    for n in RERANK_CANDIDATES:
        setting = f"rerank{n}"
        config.SETTINGS[setting] = {"size": 300, "k": 4, "fetch": n, "rerank": True}
        rows, times = [], []
        for q in questions:
            hits, ms = timed(lambda: retriever.search(q["question"], setting, "hybrid"))
            times.append(ms)
            rows.append(score_retrieval(q, [h["id"] for h in hits], chunks, 4))
        scored = [r for r in rows if "hit" in r]
        append_jsonl(path, {"candidates": n, "n": len(scored),
                            "recall_at_4": sum(r["recall_at_k"] for r in scored) / len(scored),
                            "hit_rate": sum(r["hit"] for r in scored) / len(scored),
                            "latency": latency_summary(times)})


# ---- ann: exact (flat) vs approximate (HNSW) ------------------------------------------
def overlap_at_10(exact: np.ndarray, approximate: np.ndarray) -> float:
    return sum(len(set(e) & set(a)) for e, a in zip(exact, approximate)) / exact.size


def top10_timed(index, queries: np.ndarray) -> tuple[np.ndarray, dict]:
    times, found = [], []
    for q in queries:
        (_, rows), ms = timed(lambda: index.search(q[None], 10))
        times.append(ms)
        found.append(rows[0])
    return np.array(found), latency_summary(times)


def compare_indexes(vectors: np.ndarray, queries: np.ndarray, label: str, path):
    """Flat (exact) gives the true top 10. HNSW is built once, then searched at several
    efSearch values: the recall-against-speed curve that tuning picks a point on."""
    base = {"data": label, "vectors": len(vectors), "queries": len(queries)}
    started = time.perf_counter()
    flat = build_faiss(vectors, "flat")
    exact, latency = top10_timed(flat, queries)
    append_jsonl(path, {**base, "index": "flat", "build_s": round(time.perf_counter() - started, 2),
                        "latency": latency, "recall_at_10": 1.0})
    del flat   # one index in memory at a time

    started = time.perf_counter()
    hnsw = build_faiss(vectors, "hnsw")
    build_s = round(time.perf_counter() - started, 2)
    for ef in EF_SWEEP:
        hnsw.hnsw.efSearch = ef
        approximate, latency = top10_timed(hnsw, queries)
        append_jsonl(path, {**base, "index": "hnsw", "hnsw_m": config.HNSW_M, "ef_search": ef,
                            "build_s": build_s, "latency": latency,
                            "recall_at_10": overlap_at_10(exact, approximate)})


def run_ann(retriever: Retriever, args):
    path = fresh("ann")
    index = retriever.index_for(300)
    texts = [q["question"] for q in read_jsonl(config.EVAL_QUESTIONS)]
    texts += [d["question"] for d in read_jsonl(config.DATA_DIR / "eval" / "drafts.jsonl")]
    queries = np.array(list(retriever.embedder.query_embed(texts)), dtype=np.float32)
    compare_indexes(index.vectors, queries, "real corpus", path)

    # Two synthetic sets at 10x the corpus, both labelled synthetic in the report.
    # Corpus-like: real chunk vectors plus noise, so they keep the corpus's clusters (what
    # growing to 3,000 papers would look like). Random: no clusters at all, every point
    # almost equally far from every other: the worst case for any graph index.
    rng = np.random.default_rng(0)
    base = index.vectors[rng.integers(0, len(index.vectors), SYNTHETIC_VECTORS)]
    corpus_like = base + rng.standard_normal(base.shape, dtype=np.float32) * CORPUS_LIKE_NOISE
    del base
    faiss.normalize_L2(corpus_like)
    compare_indexes(corpus_like, queries, "synthetic, corpus-like", path)
    del corpus_like

    random_vectors = rng.standard_normal((SYNTHETIC_VECTORS, index.vectors.shape[1]), dtype=np.float32)
    faiss.normalize_L2(random_vectors)
    probes = random_vectors[rng.choice(SYNTHETIC_VECTORS, SYNTHETIC_QUERIES, replace=False)]
    compare_indexes(random_vectors, probes, "synthetic, random", path)


# ---- router: search each named paper separately ----------------------------------------
def normalise(text: str) -> str:
    """Lower-case words separated by single spaces. Hyphens inside a word are dropped,
    so "H-Net" and "HNet" both become "hnet"."""
    text = re.sub(r"(?<=\w)[-‐‑](?=\w)", "", text.lower())
    return " ".join(re.findall(r"[a-z0-9]+", text))


def aliases(key: str, title: str) -> set[str]:
    """How a question may name a paper: its full title, the short name before a colon
    ("Moshi"), or its key when the key is a name ("HNET"), not an arXiv number."""
    names = {normalise(title), normalise(title.split(":")[0])}
    if not re.fullmatch(r"P\d+_\d+", key):
        names.add(normalise(key))
    return {n for n in names if len(n) >= MIN_ALIAS_CHARS}


def papers_named(question: str, corpus: dict) -> list[str]:
    """Keys of the papers a question mentions, in the order it mentions them.
    Whole words only: "LACE" must not match inside "placement"."""
    text = f" {normalise(question)} "
    found = {}
    for key, paper in corpus.items():
        positions = [text.find(f" {a} ") for a in aliases(key, paper["title"]) if f" {a} " in text]
        if positions:
            found[key] = min(positions)
    return sorted(found, key=found.get)


def take_turns(lists: list[list[str]], k: int) -> list[str]:
    """Round-robin over per-paper results, so each paper gets its share of the k slots."""
    merged = []
    for rank in range(max(map(len, lists), default=0)):
        for ranked in lists:
            if rank < len(ranked) and ranked[rank] not in merged:
                merged.append(ranked[rank])
    return merged[:k]


def run_router(retriever: Retriever, args):
    chunks = retriever.index_for(300).chunks
    corpus = load_corpus()
    questions = [q for q in scored_questions(args.split, chunks) if q["type"] == "cross_paper"]
    path = fresh(f"router_{args.split}")
    for q in questions:
        named = papers_named(q["question"], corpus)
        plain = [h["id"] for h in retriever.search(q["question"], "A", "hybrid", k=config.EVAL_RETRIEVAL_K)]
        routed = plain
        if len(named) >= 2:
            per_paper = [[h["id"] for h in retriever.search(q["question"], "A", "hybrid", k=config.EVAL_RETRIEVAL_K,
                                                            paper=p)] for p in named]
            routed = take_turns(per_paper, config.EVAL_RETRIEVAL_K)
        append_jsonl(path, {"id": q["id"], "papers_named": named, "routed": len(named) >= 2,
                            "plain": score_retrieval(q, plain, chunks, 4),
                            "router": score_retrieval(q, routed, chunks, 4)})


# ---- the report section ------------------------------------------------------------------
def load_results(split: str) -> dict:
    names = {"fusion": "fusion", "ann": "ann", "methods": f"methods_{split}", "rerank": f"rerank_{split}",
             "router": f"router_{split}"}
    return {key: read_jsonl(OUT / f"{name}.jsonl") for key, name in names.items()}


def ms(latency: dict) -> str:
    return f"{latency['n']} | {latency['p50_ms']:.2f} | {latency['p95_ms']:.2f}"


def fusion_lines(rows):
    lines = ["How many candidates each method hands to fusion, against fusing every chunk "
             "(question texts only, no labels).", "",
             "| candidates | questions | top-10 kept | same top 4 |", "|---|---|---|---|"]
    return lines + [f"| {r['candidates']} | {r['questions']} | {r['top10_kept']:.3f} | {r['same_top4']:.3f} |"
                    for r in rows]


def ann_lines(rows):
    lines = ["Exact (flat) against approximate (HNSW) search. Recall@10 = share of flat's true top 10 "
             "that HNSW also returns. Synthetic rows are generated vectors, not papers.", "",
             "| data | vectors | index | efSearch | queries | recall@10 | p50 ms | p95 ms | build s |",
             "|---|---|---|---|---|---|---|---|---|"]
    return lines + [f"| {r['data']} | {r['vectors']} | {r['index']} | {r.get('ef_search', '')} | {r['queries']} "
                    f"| {r['recall_at_10']:.3f} | {r['latency']['p50_ms']:.2f} | {r['latency']['p95_ms']:.2f} "
                    f"| {r['build_s']} |" for r in rows]


def methods_lines(rows):
    lines = ["| method | n | hit rate | recall@4 | recall@10 | MRR | latency n | p50 ms | p95 ms |",
             "|---|---|---|---|---|---|---|---|---|"]
    for method in dict.fromkeys(r["method"] for r in rows):
        scored = [r for r in rows if r["method"] == method and "hit" in r]
        latency = next(r["latency"] for r in rows if r["method"] == method and "latency" in r)
        lines.append(f"| {method} | {len(scored)} | {mean([r['hit'] for r in scored]):.3f} "
                     f"| {mean([r['recall_at_k'] for r in scored]):.3f} "
                     f"| {mean([r['recall_at_10'] for r in scored]):.3f} "
                     f"| {mean([r['reciprocal_rank'] for r in scored]):.3f} | {ms(latency)} |")
    return lines


def rerank_lines(rows):
    lines = ["Hybrid candidates re-ranked by the cross-encoder down to 4.", "",
             "| candidates | n | recall@4 | hit rate | latency n | p50 ms | p95 ms |",
             "|---|---|---|---|---|---|---|"]
    return lines + [f"| {r['candidates']} | {r['n']} | {r['recall_at_4']:.3f} | {r['hit_rate']:.3f} "
                    f"| {ms(r['latency'])} |" for r in rows]


def router_lines(rows):
    routed = [r for r in rows if r["routed"]]
    return [f"Cross-paper questions: routed {len(routed)} of {len(rows)} (two or more papers named). "
            f"On the routed ones, plain hit rate {percent(sum(r['plain']['hit'] for r in routed), len(routed))}, "
            f"router {percent(sum(r['router']['hit'] for r in routed), len(routed))}."]


def mean(values: list) -> float:
    return sum(values) / len(values)


SECTIONS = {"fusion": ("Fusion candidates", fusion_lines), "ann": ("Exact vs approximate search", ann_lines),
            "methods": ("Search methods", methods_lines), "rerank": ("Re-ranker: gain against cost", rerank_lines),
            "router": ("Cross-paper router", router_lines)}


def experiment_lines(results: dict, split: str) -> list[str]:
    """Stage 3's tables, from the stored result rows. Labelled tables are for `split`."""
    lines = ["", f"## Retrieval experiments (labelled ones on the {split} split)"]
    for key, (title, render) in SECTIONS.items():
        rows = results.get(key)
        lines += ["", f"### {title}", ""]
        lines += render(rows) if rows else [
            f"Not run yet (`python -m bench.retrieval_experiments {key} --split {split}`)."]
    return lines


EXPERIMENTS = {"fusion": run_fusion, "methods": run_methods, "rerank": run_rerank, "ann": run_ann,
               "router": run_router}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("experiment", choices=EXPERIMENTS)
    parser.add_argument("--split", default="dev", choices=["dev", "eval"])
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    EXPERIMENTS[args.experiment](Retriever(), args)
    print(f"done -> {OUT}")


if __name__ == "__main__":
    main()
