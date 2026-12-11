"""Turn the corpus PDFs into chunks the retriever can search.

Each chunk remembers its paper, section and page, so an answer can cite
"Attention §3.2.2, p.4" instead of just "the Attention paper".
"""
import json
import re

import pymupdf

from groundswell import config
from groundswell.corpus import load_corpus

# "3.2.1" or "A.2" alone on a line (Attention / H-Net style), title on the next line
NUMBER_ONLY = re.compile(r"^([0-9]+(\.[0-9]+)*|[A-H](\.[0-9]+)*)$")
# "3.2.1 Scaled Dot-Product Attention" on one line (Moshi style),
# also Moshi's "Appendix A. Additional ablation on Mimi codec"
NUMBER_AND_TITLE = re.compile(r"^(?:Appendix )?([0-9]+(\.[0-9]+)*|[A-H](\.[0-9]+)*)\.?\s+([A-Z][^.]{2,70})$")
WORDS_PER_TOKEN = 0.75   # ~0.75 English words per token
MAX_CHAPTER = 30         # no paper has 30 chapters, so "54.3 MPT" is a table value, not section 54
MAX_SUBSECTION = 20      # nor 20 subsections, so "2.705 H-Net" is a table value too
APPENDIX_BASE = 100      # appendix "A" is numbered 100, "B" 101... so appendices sort after chapters
LAST_APPENDIX = APPENDIX_BASE + 25   # "Z"
MIN_HEADINGS = 3         # fewer detected headings than this: the parser did not understand the paper

# What happened to each paper during ingestion, by paper key.
REPORT = {"ok": [], "no_sections": [], "no_text": [], "missing": []}


def ingest_report() -> dict:
    return REPORT


def looks_like_title(line: str) -> bool:
    return 2 < len(line) < 80 and line[0].isupper() and not line.endswith(".")


def section_number(heading: str):
    """'3.2.1 Title' -> (3, 2, 1). Appendix 'A.2 Title' -> (100, 2) so appendices sort last."""
    parts = heading.split()[0].split(".")
    first = APPENDIX_BASE + ord(parts[0]) - ord("A") if parts[0].isalpha() else int(parts[0])
    return (first, *[int(p) for p in parts[1:]])


def is_next_section(new: tuple, current: tuple) -> bool:
    """Tables are full of lines like '23.75 Deep-Att' that look like headings.
    A real heading always comes after the current one and never skips a chapter."""
    if MAX_CHAPTER < new[0] < APPENDIX_BASE or new[0] > LAST_APPENDIX:
        return False
    if any(part == 0 or part > MAX_SUBSECTION for part in new[1:]):
        return False
    if new <= current:
        return False
    return new[0] <= current[0] + 1 or new[0] >= APPENDIX_BASE


def read_lines(paper_key: str):
    """Yield (page_number, section, line) for every body line, skipping the reference list."""
    doc = pymupdf.open(config.PAPERS_DIR / load_corpus()[paper_key]["file"])
    section, number = "front matter", (0,)
    in_references = False

    for page_index, page in enumerate(doc):
        lines = [line.strip() for line in page.get_text().splitlines()]
        i = 0
        while i < len(lines):
            line = lines[i]
            heading = None
            one_line = NUMBER_AND_TITLE.match(line)
            if one_line:
                heading = f"{one_line.group(1)} {one_line.group(4)}"
            elif NUMBER_ONLY.match(line) and i + 1 < len(lines) and looks_like_title(lines[i + 1]):
                heading = f"{line} {lines[i + 1]}"

            # Appendix letters only count once the references have started.
            if heading and heading[0].isalpha() and not in_references and number[0] < APPENDIX_BASE:
                heading = None
            if heading and not is_next_section(section_number(heading), number):
                heading = None

            if line.lower() in ("references", "bibliography"):
                in_references = True
            elif heading:
                section, number = heading, section_number(heading)
                in_references = False   # an appendix after the references is body text again
                if not one_line:
                    i += 1   # the title was on the next line; it belongs to the heading
            elif line and not in_references:
                yield page_index + 1, section, line
            i += 1


def join_lines(lines: list[str]) -> str:
    """Join PDF lines into running text, repairing words split with a hyphen."""
    text = ""
    for line in lines:
        if text.endswith("-"):
            text = text[:-1] + line
        else:
            text = f"{text} {line}" if text else line
    return text


def body_lines(paper_key: str) -> list[tuple]:
    """read_lines, made safe for papers the heading rules were not written for.

    The rules were tuned on three papers. On a paper where they find almost no
    headings, a wrong section is worse than none, so the page number is used as
    the section and the citation reads "p.4".
    """
    if not (config.PAPERS_DIR / load_corpus()[paper_key]["file"]).exists():
        REPORT["missing"].append(paper_key)
        return []
    try:
        lines = list(read_lines(paper_key))
    except pymupdf.FileDataError:   # not a readable PDF
        lines = []
    if not lines:
        REPORT["no_text"].append(paper_key)   # a scanned PDF: images, no text layer
        return []
    headings = {section for _, section, _ in lines} - {"front matter"}
    if len(headings) < MIN_HEADINGS:
        REPORT["no_sections"].append(paper_key)
        return [(page, f"p.{page}", line) for page, _, line in lines]
    REPORT["ok"].append(paper_key)
    return lines


def chunk_paper(paper_key: str, size_tokens: int) -> list[dict]:
    target_words = int(size_tokens * WORDS_PER_TOKEN)
    chunks, current, current_words = [], [], 0
    start_page, current_section = None, None

    def close_chunk():
        if current:
            chunks.append({
                "id": f"{paper_key}-c{len(chunks)}",
                "paper": paper_key,
                "section": current_section,
                "page": start_page,
                "text": join_lines(current),
            })

    for page, section, line in body_lines(paper_key):
        # Start a new chunk when it is full or when the section changes,
        # so a chunk never mixes two sections (keeps citations accurate).
        if current and (current_words >= target_words or section != current_section):
            close_chunk()
            current, current_words = [], 0
        if not current:
            start_page, current_section = page, section
        current.append(line)
        current_words += len(line.split())
    close_chunk()
    return chunks


def build_chunks(size_tokens: int) -> list[dict]:
    """Chunks for every paper in the corpus, cached in data/chunks_<size>.json."""
    cache = config.DATA_DIR / f"chunks_{size_tokens}.json"
    if cache.exists():
        return json.loads(cache.read_text(encoding="utf-8"))
    for papers in REPORT.values():
        papers.clear()
    chunks = []
    for paper_key in load_corpus():
        chunks += chunk_paper(paper_key, size_tokens)
    config.DATA_DIR.mkdir(exist_ok=True)
    cache.write_text(json.dumps(chunks, ensure_ascii=False, indent=1), encoding="utf-8")
    # New chunks make the old embeddings wrong, even if the count happens to match.
    (config.DATA_DIR / f"embeddings_{size_tokens}.npy").unlink(missing_ok=True)
    return chunks


if __name__ == "__main__":
    for size in sorted({s["size"] for s in config.SETTINGS.values()}):
        chunks = build_chunks(size)
        print(f"{size}-token chunks: {len(chunks)}")
    # Empty when the chunks came from the cache: delete data/chunks_*.json to re-ingest.
    for outcome, papers in ingest_report().items():
        print(f"{outcome}: {len(papers)} {papers if outcome != 'ok' else ''}")
