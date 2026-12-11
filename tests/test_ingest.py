from groundswell.ingest import build_chunks, is_next_section, section_number


def test_table_values_are_not_headings():
    current = section_number("3.2 Attention")
    assert not is_next_section(section_number("23.75 Deep-Att"), current)
    assert not is_next_section(section_number("11264 Number of heads"), current)
    assert is_next_section(section_number("3.2.1 Scaled Dot-Product Attention"), current)
    assert is_next_section(section_number("4 Why Self-Attention"), current)


def test_chunks_have_citation_fields_and_no_references():
    chunks = build_chunks(300)
    assert all(c["page"] >= 1 and c["section"] for c in chunks)
    reference_like = [c for c in chunks if c["text"].count("arXiv preprint") > 2]
    assert reference_like == []


def test_multi_head_section_exists():
    chunks = build_chunks(300)
    sections = {c["section"] for c in chunks if c["paper"] == "AIAYN"}
    assert "3.2.2 Multi-Head Attention" in sections


# --- Papers the section parser was not tuned for ------------------------------
import json
from pathlib import Path

import pymupdf
import pytest

from groundswell import config, ingest
from groundswell.ingest import chunk_paper, ingest_report

PROSE = "This line is ordinary body text without any numbered heading in it."


def make_corpus(monkeypatch, tmp_path, key, pages):
    """A one-paper corpus in a temporary folder; `pages` is a list of line lists."""
    doc = pymupdf.open()
    for lines in pages:
        page = doc.new_page()
        for n, line in enumerate(lines):
            page.insert_text((72, 72 + 14 * n), line)
    doc.save(tmp_path / f"{key}.pdf")
    monkeypatch.setattr(config, "PAPERS_DIR", tmp_path)
    monkeypatch.setattr(ingest, "load_corpus", lambda: {key: {"file": f"{key}.pdf"}})


def test_paper_without_headings_uses_page_as_section(monkeypatch, tmp_path):
    make_corpus(monkeypatch, tmp_path, "PLAIN", [[PROSE] * 20, [PROSE] * 20])
    chunks = chunk_paper("PLAIN", 300)
    assert {c["section"] for c in chunks} == {"p.1", "p.2"}
    assert "PLAIN" in ingest_report()["no_sections"]


def test_paper_without_text_is_skipped_and_reported(monkeypatch, tmp_path):
    make_corpus(monkeypatch, tmp_path, "EMPTY", [[]])
    assert chunk_paper("EMPTY", 300) == []
    assert "EMPTY" in ingest_report()["no_text"]


def test_paper_whose_file_is_missing_is_skipped_and_reported(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "PAPERS_DIR", tmp_path)
    monkeypatch.setattr(ingest, "load_corpus", lambda: {"GONE": {"file": "gone.pdf"}})
    assert chunk_paper("GONE", 300) == []
    assert "GONE" in ingest_report()["missing"]


def test_references_heading_in_capitals_is_skipped(monkeypatch, tmp_path):
    make_corpus(monkeypatch, tmp_path, "CAPS", [[PROSE] * 5 + ["REFERENCES", "Smith et al. A cited paper title."]])
    text = " ".join(c["text"] for c in chunk_paper("CAPS", 300))
    assert "Smith et al." not in text


def test_original_three_chunk_exactly_as_before():
    """Guards the hand-written questions: same ids and sections as before the parser changed."""
    if not (config.PAPERS_DIR / "1706.03762v7.pdf").exists():
        pytest.skip("the original PDFs are not downloaded")
    snapshot = json.loads((Path(__file__).parent / "data" / "chunks_300.json").read_text(encoding="utf-8"))
    chunks = chunk_paper("AIAYN", 300) + chunk_paper("MOSHI", 300) + chunk_paper("HNET", 300)
    assert [(c["id"], c["section"], c["text"]) for c in chunks] == [(c["id"], c["section"], c["text"]) for c in snapshot]
