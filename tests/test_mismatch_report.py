"""The statistics of the breakdown report, against values worked out by hand."""
import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tools"))
import mismatch_report as report  # noqa: E402

EOS = 9


def result(logp, kl=None, flips=None, equal=False):
    logp = torch.tensor(logp)
    return {"logp": logp, "kl": torch.zeros(logp.shape) if kl is None else torch.tensor(kl),
            "top1": torch.ones(logp.shape, dtype=torch.bool),
            "flips": torch.zeros(2, 2, 3, dtype=torch.bool) if flips is None else torch.tensor(flips),
            "logits_equal": [equal] * 2, "router_equal": [equal] * 2}


@pytest.fixture
def study(tmp_path):
    # Two sequences of 4 tokens; the second ends (EOS) at its second token, so 4 + 2 tokens count.
    flips = [[[True, False, False], [True, True, False]], [[True, False, True], [False, False, True]]]
    data = {"tokens": torch.tensor([[1, 2, 3, 4], [5, EOS, 6, 7]]), "eos": [EOS], "t2_logp": torch.zeros(2, 4),
            "results": {"none": result([[0.5, 0.0, -1.0, 0.0], [0.5, 0.0, 99.0, 99.0]], flips=flips),
                        "attn": result([[0.0, 0.0, -0.5, 0.0], [0.5, 0.0, 99.0, 99.0]]),
                        "repeat-T1": result([[0.5, 0.0, -1.0, 0.0], [0.5, 0.0, 99.0, 99.0]], equal=True)}}
    path = tmp_path / "study.pt"
    torch.save(data, path)
    return report.Study(path)


def test_tokens_after_the_first_eos_do_not_count(study):
    assert study.mask.tolist() == [[True] * 4, [True, True, False, False]]


def test_summary_by_hand(study):
    s = study.summary("none")
    assert s["mean"][0] == pytest.approx(2.0 / 6)
    assert s["equal"][0] == pytest.approx(3 / 6)
    assert s["max"] == 1.0
    assert s["outside_half_to_two"] == pytest.approx(1 / 6)  # only exp(-1) is below 1/2; exp(0.5) < 2
    # Input rows that count: 3 of the first sequence, 2 of the second; two layers each.
    assert s["flips"][0] == pytest.approx((1 + 2 + 1 + 0) / ((3 + 2) * 2))
    assert s["flips_per_layer"] == pytest.approx([2 / 5, 2 / 5])
    assert s["mean"][1] <= s["mean"][0] <= s["mean"][2]


def test_relative_is_paired(study):
    point, low, high = study.relative("attn")
    assert point == pytest.approx(1.0 / 2.0)
    assert low == pytest.approx(1 / 3) and high == pytest.approx(1.0)  # only prompt 1, or only prompt 2, drawn
    assert study.relative("none") == pytest.approx((1.0, 1.0, 1.0))


def test_the_repeated_pass_is_compared_with_the_first_not_with_decoding(study):
    s = study.summary("repeat-T1")
    assert s["mean"][0] == 0 and s["equal"][0] == 1 and s["closed"] == 2


def test_labels():
    assert report.describe("attn+dense+router+norm") == "all but experts"
    assert report.describe("attn+router") == "attention + router"
    assert report.describe("only-head") == "lm_head alone" and report.describe("all-but-o") == "all but output projection"
