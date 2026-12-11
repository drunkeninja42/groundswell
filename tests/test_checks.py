from groundswell.checks import citation_check, cited_ids, parse_verdict, render_citations, understand

HITS = [
    {"id": "AIAYN-c7", "paper": "AIAYN", "section": "3.2.2 Multi-Head Attention", "page": 5,
     "text": "In this work we employ h = 8 parallel attention layers, or heads."},
]


def test_understand_rules():
    assert understand("Compare how Moshi and H-Net handle tokens") == "reasoning"
    assert understand("Why does the Transformer scale dot products?") == "reasoning"
    assert understand("How many attention heads does the base model use?") == "lookup"


def test_good_citation_passes():
    ok, problems = citation_check("It uses 8 heads [AIAYN-c7].", HITS)
    assert ok, problems


def test_unknown_citation_fails():
    ok, problems = citation_check("It uses 8 heads [AIAYN-c99].", HITS)
    assert not ok and "AIAYN-c99" in problems[0]


def test_invented_quote_fails():
    ok, _ = citation_check('The paper says "we use sixteen parallel heads" [AIAYN-c7].', HITS)
    assert not ok


def test_real_quote_passes():
    ok, _ = citation_check('It says "we employ h = 8 parallel attention layers" [AIAYN-c7].', HITS)
    assert ok


def test_no_citation_fails_but_refusal_passes():
    assert not citation_check("It uses 8 heads.", HITS)[0]
    assert citation_check("NOT_IN_PAPERS", HITS)[0]


def test_unreadable_verdict_is_a_failure():
    assert parse_verdict("sure, looks fine")["verdict"] == "unsupported"
    assert parse_verdict('{"verdict": "pass", "problem": ""}')["verdict"] == "pass"


def test_render_citations():
    rendered = render_citations("8 heads [AIAYN-c7].", HITS)
    assert rendered == "8 heads (Attention Is All You Need §3.2.2 Multi-Head Attention, p.5)."


def test_bm25_tokens_ignore_punctuation():
    from groundswell.retrieve import words
    assert words("BLEU? (WMT-14)") == ["bleu", "wmt", "14"]


def test_typographic_dash_in_id_counts_as_citation():
    from groundswell.checks import clean_dashes
    answer = clean_dashes("It uses 8 heads [AIAYN‑c7].")
    assert citation_check(answer, HITS)[0]


def test_paper_title_in_quotes_is_not_a_quotation():
    ok, problems = citation_check('As "Attention Is All You Need" says, it uses 8 heads [AIAYN-c7].', HITS)
    assert ok, problems


def test_fullwidth_brackets_from_gpt_oss_count_as_citations():
    answer = "The encoder stacks six identical layers (N = 6)【AIAYN-c7】."
    assert citation_check(answer, HITS)[0]
    assert "Multi-Head Attention, p.5" in render_citations(answer, HITS)


def test_citation_ids_of_downloaded_papers_are_recognised():
    # keys of papers added from arXiv contain digits and an underscore
    assert cited_ids("Mimi runs at 12.5 Hz [P2410_00037-c12], unlike [AIAYN-c3].") == ["P2410_00037-c12", "AIAYN-c3"]
