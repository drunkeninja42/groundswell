"""Grow the corpus: ask arXiv for papers on our topics, record them in
data/corpus.json, and download the PDFs that are missing.

  python -m bench.fetch_corpus --dry-run     # list what would be added, download nothing
  python -m bench.fetch_corpus               # safe to rerun: skips what is already there
"""
import argparse
import time

import httpx

from groundswell import config
from groundswell.corpus import merge_corpus, parse_arxiv_feed, read_registry, write_registry

TOPICS = [
    "transformer architecture",
    "attention mechanism",
    "subword tokenization",
    "speech language model",
    "neural audio codec",
    "retrieval augmented generation",
]
PER_TOPIC = 60
HEADERS = {"User-Agent": "python-corpus-fetch/0.1"}   # generic on purpose: no personal details


def search(client: httpx.Client, topic: str) -> list[dict]:
    params = {
        "search_query": f'cat:cs.CL AND all:"{topic}"',
        "sortBy": "relevance",
        "max_results": PER_TOPIC,
    }
    response = client.get(config.ARXIV_API, params=params)
    response.raise_for_status()
    return parse_arxiv_feed(response.text)


def download(client: httpx.Client, paper: dict) -> bool:
    """Fetch one PDF. Written to a .part file first, so a download that was cut
    off is never mistaken for a finished one."""
    target = config.PAPERS_DIR / paper["file"]
    part = target.with_suffix(".part")
    response = client.get(config.ARXIV_PDF + paper["arxiv_id"])
    if response.status_code != 200 or not response.content.startswith(b"%PDF"):
        print(f"  failed {paper['arxiv_id']}: HTTP {response.status_code}")
        return False
    part.write_bytes(response.content)
    part.replace(target)
    return True


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    with httpx.Client(headers=HEADERS, timeout=60, follow_redirects=True) as client:
        papers = read_registry()
        for topic in TOPICS:
            if len(papers) >= config.CORPUS_TARGET:
                break
            found = search(client, topic)
            before = len(papers)
            papers = merge_corpus(papers, found)
            print(f"{topic}: {len(found)} found, {len(papers) - before} new")
            time.sleep(config.ARXIV_DELAY_S)

        missing = [p for p in papers if not (config.PAPERS_DIR / p["file"]).exists()]
        print(f"registry: {len(papers)} papers, {len(missing)} PDFs to download")
        if args.dry_run:
            return

        write_registry(papers)
        config.PAPERS_DIR.mkdir(exist_ok=True)
        failed = 0
        for i, paper in enumerate(missing, 1):
            failed += not download(client, paper)
            if i % 25 == 0:
                print(f"  {i}/{len(missing)} done")
            time.sleep(config.ARXIV_DELAY_S)
        print(f"downloaded {len(missing) - failed}, failed {failed}")


if __name__ == "__main__":
    main()
