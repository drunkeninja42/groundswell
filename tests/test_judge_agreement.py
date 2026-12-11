from bench.judge_agreement import agreement, judge_grades, sample_across_labels


def test_agreement_counts_matching_rows():
    rows = [
        {"owner_correctness": "correct", "judge_correctness": "correct",
         "owner_hallucination": "no", "judge_hallucination": "no"},
        {"owner_correctness": "wrong", "judge_correctness": "correct",
         "owner_hallucination": "yes", "judge_hallucination": "yes"},
    ]
    assert agreement(rows) == {"n": 2, "correctness_agree": 1, "hallucination_agree": 2}


def test_one_unsupported_claim_makes_it_a_hallucination():
    judgement = {"claims": [{"text": "a", "supported": True}, {"text": "b", "supported": False}],
                 "correctness": "partial"}
    assert judge_grades(judgement) == {"judge_correctness": "partial", "judge_hallucination": "yes"}
    assert judge_grades({"claims": [], "correctness": "correct"})["judge_hallucination"] == "no"


def test_sample_takes_from_every_label():
    judgements = [{"id": f"ok{i}", "label": "ok"} for i in range(20)]
    judgements += [{"id": "h1", "label": "hallucination"}, {"id": "w1", "label": "wrong_answer"}]
    picked = sample_across_labels(judgements, 6)
    assert len(picked) == 6
    assert {"h1", "w1"} <= {p["id"] for p in picked}


def test_sample_is_everything_when_fewer_than_n():
    assert len(sample_across_labels([{"id": "a", "label": "ok"}], 30)) == 1
