from ftpipe.metrics import exact_match, normalize_text, rouge_l, token_f1


def test_normalize_keeps_decimals_and_strips_noise():
    assert normalize_text("3.11 Miles.") == "3.11 miles"
    assert normalize_text("<think>hmm</think> 42!") == "42"


def test_metrics():
    assert exact_match("3.11 miles.", "3.11 miles") == 1.0
    assert exact_match("3.12 miles", "3.11 miles") == 0.0
    assert token_f1("3.12 miles", "3.11 miles") == 0.5
    assert rouge_l("the cat sat", "the cat sat") == 1.0
    assert 0 < rouge_l("the big cat sat", "the cat sat") < 1
