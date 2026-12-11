from groundswell.corpus import merge_corpus, paper_key, parse_arxiv_feed

FEED_WITH_TWO_ENTRIES = """<?xml version="1.0" encoding="UTF-8"?>
<feed xmlns="http://www.w3.org/2005/Atom">
  <title>ArXiv Query</title>
  <entry>
    <id>http://arxiv.org/abs/2410.00037v1</id>
    <title>Moshi: a speech-text
  foundation model</title>
  </entry>
  <entry>
    <id>http://arxiv.org/abs/1706.03762v7</id>
    <title>Attention Is All You Need</title>
  </entry>
</feed>"""


def test_parse_arxiv_feed_reads_id_and_title():
    assert parse_arxiv_feed(FEED_WITH_TWO_ENTRIES) == [
        {"arxiv_id": "2410.00037v1", "title": "Moshi: a speech-text foundation model"},
        {"arxiv_id": "1706.03762v7", "title": "Attention Is All You Need"},
    ]


def test_parse_arxiv_feed_with_no_entries():
    empty = '<feed xmlns="http://www.w3.org/2005/Atom"><title>ArXiv Query</title></feed>'
    assert parse_arxiv_feed(empty) == []


def test_key_for_new_paper():
    assert paper_key("2410.00037v1") == "P2410_00037"


def test_merge_keeps_original_keys_and_drops_duplicates():
    existing = [{"key": "MOSHI", "arxiv_id": "2410.00037v1", "title": "Moshi", "file": "2410.00037v1.pdf"}]
    found = [{"arxiv_id": "2410.00037v2", "title": "Moshi"}, {"arxiv_id": "2501.00001v1", "title": "X"}]
    merged = merge_corpus(existing, found)
    assert [p["key"] for p in merged] == ["MOSHI", "P2501_00001"]
    assert merged[1] == {"key": "P2501_00001", "arxiv_id": "2501.00001v1", "title": "X",
                         "file": "2501.00001v1.pdf"}


def test_merge_stops_at_the_limit():
    found = [{"arxiv_id": f"2501.0000{i}v1", "title": "T"} for i in range(5)]
    assert len(merge_corpus([], found, limit=3)) == 3
