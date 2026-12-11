"""Zero-token code steps: the understand rules, the citation check and citation rendering."""
import re

from groundswell import config
from groundswell.corpus import load_corpus
from groundswell.prompts import NOT_IN_PAPERS
from groundswell.utils import extract_json

# Wording that signals a question needs reasoning (longer deadline) rather than a lookup.
REASONING_WORDS = re.compile(
    r"\b(compare|comparison|differ|difference|versus|vs\.?|why|explain|trade-?off|"
    r"advantage|disadvantage|relationship|implication|would|think|how (does|do|did|is|are))\b",
    re.IGNORECASE,
)
ID_PATTERN = re.compile(r"[A-Z][A-Z0-9_]*-c\d+")   # AIAYN-c3, P2410_00037-c12
# gpt-oss cites with fullwidth brackets 【AIAYN-c7】 even when the prompt shows [AIAYN-c7];
# accepting only [ ] made the check block correct, cited answers.
BRACKETS = re.compile(r"[\[【]([^\]】]+)[\]】]")
QUOTES = re.compile(r"[\"“]([^\"”]{12,})[\"”]")
# gpt-oss also writes ids with typographic dashes (HNET‑c12 uses U+2011, a non-breaking hyphen),
# which blocked correct answers the same way.
DASHES = re.compile("[‐‑‒–—−]")
# A paper's own title in quotes is a name, not a quotation from a passage.
PAPER_TITLES = {
    "attention is all you need",
    "moshi: a speech-text foundation model for real-time dialogue",
    "dynamic chunking for end-to-end hierarchical sequence modeling",
}


def clean_dashes(text: str) -> str:
    """Turn typographic dashes into '-' so citation ids like HNET‑c12 are recognised."""
    return DASHES.sub("-", text)


def understand(question: str) -> str:
    """Step 1: lookup or reasoning, from the wording alone."""
    return "reasoning" if REASONING_WORDS.search(question) else "lookup"


def cited_ids(answer: str) -> list[str]:
    """All ids inside [...], including lists like [AIAYN-c3, AIAYN-c4]."""
    ids = []
    for group in BRACKETS.findall(answer):
        ids += ID_PATTERN.findall(group)
    return ids


def normalise(text: str) -> str:
    return " ".join(text.lower().split())


def citation_check(answer: str, hits: list[dict]) -> tuple[bool, list[str]]:
    """Step 5a: every cited id was retrieved, and every quote really is in a cited passage."""
    if answer.strip() == NOT_IN_PAPERS:
        return True, []
    by_id = {h["id"]: h for h in hits}
    ids = cited_ids(answer)
    problems = []
    if not ids:
        problems.append("the answer has no citations")
    for unknown in sorted(set(ids) - set(by_id)):
        problems.append(f"cites {unknown}, which was not retrieved")
    cited_text = " ".join(normalise(by_id[i]["text"]) for i in ids if i in by_id)
    for quote in QUOTES.findall(answer):
        if normalise(quote) in PAPER_TITLES:
            continue
        if normalise(quote) not in cited_text:
            problems.append(f'quote "{quote[:60]}" is not in the cited passages')
    return not problems, problems


def parse_verdict(text: str) -> dict:
    """Step 5b's reply. An unreadable reply counts as a failed check — never as a pass."""
    verdict = extract_json(text) or {}
    if verdict.get("verdict") not in ("pass", "unsupported", "incomplete", "off_topic"):
        return {"verdict": "unsupported", "problem": "checker reply was unreadable"}
    return {"verdict": verdict["verdict"], "problem": str(verdict.get("problem", ""))}


def citation_label(hit: dict) -> str:
    """'Attention Is All You Need §3.2.2 Multi-Head Attention, p.5'"""
    return f"{load_corpus()[hit['paper']]['title']} §{hit['section']}, p.{hit['page']}"


def render_citations(answer: str, hits: list[dict]) -> str:
    """Step 6: turn [AIAYN-c12] into (Attention Is All You Need §3.2.2, p.4)."""
    by_id = {h["id"]: h for h in hits}

    def replace(match):
        ids = [i for i in ID_PATTERN.findall(match.group(1)) if i in by_id]
        return "(" + "; ".join(citation_label(by_id[i]) for i in ids) + ")" if ids else match.group(0)

    return BRACKETS.sub(replace, answer)
