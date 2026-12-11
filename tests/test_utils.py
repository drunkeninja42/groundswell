from groundswell.utils import estimate_tokens, percentile


def test_percentile_nearest_rank():
    values = list(range(1, 101))
    assert percentile(values, 50) == 50
    assert percentile(values, 95) == 95
    assert percentile(values, 99) == 99


def test_percentile_empty():
    assert percentile([], 50) is None


def test_estimate_tokens():
    assert estimate_tokens("abcd" * 10) == 10
