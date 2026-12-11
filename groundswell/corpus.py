"""The corpus registry: which papers Groundswell knows about.

data/corpus.json is the source of truth and is committed, so the corpus is the
same on every machine. The PDFs themselves are downloaded into papers/.
"""
import json
import re
import xml.etree.ElementTree as ET
from functools import lru_cache

from groundswell import config

ATOM = "{http://www.w3.org/2005/Atom}"


def base_id(arxiv_id: str) -> str:
    """'2410.00037v2' -> '2410.00037': two versions are the same paper."""
    return re.sub(r"v[0-9]+$", "", arxiv_id)


def paper_key(arxiv_id: str) -> str:
    """The key used in chunk ids and citations, e.g. 'P2410_00037'."""
    return "P" + re.sub(r"[^0-9A-Za-z]", "_", base_id(arxiv_id))


def parse_arxiv_feed(xml_text: str) -> list[dict]:
    """Read the arXiv API's Atom answer into [{arxiv_id, title}]."""
    papers = []
    for entry in ET.fromstring(xml_text).iter(f"{ATOM}entry"):
        url = entry.findtext(f"{ATOM}id")
        title = entry.findtext(f"{ATOM}title")
        papers.append({
            "arxiv_id": url.rsplit("/abs/", 1)[1],
            "title": " ".join(title.split()),   # titles wrap over lines in the feed
        })
    return papers


def merge_corpus(existing: list[dict], found: list[dict], limit: int = config.CORPUS_TARGET) -> list[dict]:
    """Add newly found papers to the registry, skipping ones already in it."""
    merged = list(existing)
    known = {base_id(p["arxiv_id"]) for p in existing}
    for paper in found:
        if len(merged) >= limit:
            break
        if base_id(paper["arxiv_id"]) in known:
            continue
        known.add(base_id(paper["arxiv_id"]))
        merged.append({
            "key": paper_key(paper["arxiv_id"]),
            "arxiv_id": paper["arxiv_id"],
            "title": paper["title"],
            "file": f"{paper['arxiv_id']}.pdf",
        })
    return merged


def read_registry() -> list[dict]:
    return json.loads(config.CORPUS_JSON.read_text(encoding="utf-8"))


def write_registry(papers: list[dict]) -> None:
    config.CORPUS_JSON.write_text(json.dumps(papers, ensure_ascii=False, indent=1), encoding="utf-8")
    load_corpus.cache_clear()


@lru_cache(maxsize=1)
def load_corpus() -> dict[str, dict]:
    """The registry keyed by paper key."""
    return {p["key"]: p for p in read_registry()}
