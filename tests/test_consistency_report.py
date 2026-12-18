"""The consistency tables must show what the files say, worst case first."""
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "tools"))
import consistency_report as report  # noqa: E402


def suite(logits, router, n=4):
    return {"sequences": n, "logits_equal": logits, "router_equal": router, "top1_logprob_gap_mean": 0.5,
            "top1_logprob_gap_max": 2.0, "kl_mean": 0.25}


def test_a_router_difference_alone_lowers_the_count_and_batch_sizes_share_a_row(tmp_path):
    a = {"suites": {"decoding, alone": suite(4, 3), "decoding, batches of 16, shuffled": suite(4, 4)}, "distance": {}}
    b = {"suites": {"decoding, alone": suite(4, 4), "decoding, batches of 64, shuffled": suite(1, 2)},
         "distance": {"stock one pass to stock decoding": suite(0, 0)}}
    json.dump(a, open(tmp_path / "exact_kernels.json", "w"))
    json.dump(b, open(tmp_path / "exact_kernels_b64.json", "w"))
    text = report.report(tmp_path, "t")
    assert "| decoding, alone | 3/4 | 4/4 |" in text
    assert "| decoding, batched, shuffled | 4/4 | 1/4 |" in text
    assert "| kernels, batch 64 | stock one pass to stock decoding | 0.5 | 2 | 0.25 |" in text


def test_speed_is_the_median_over_processes_and_relative_to_stock(tmp_path):
    for i, (stock, ours) in enumerate(((10, 11), (12, 14), (100, 12)), 1):
        rows = [{"what": "one pass", "mode": m, "length": 256, "ms": v} for m, v in (("stock", stock), ("kernels", ours))]
        rows += [{"what": "decode", "mode": "stock", "moehotspot_experts": e, "batch": 1, "ms_per_token": v}
                 for e, v in ((False, 4.0), (True, 3.0))]
        json.dump({"results": rows}, open(tmp_path / f"speed_r{i}.json", "w"))
    text = report.report(tmp_path, "t")
    assert "| 256 | 12.00 | 12.00 (1.00x) |" in text
    assert "| 1 | 4.00 | 3.00 (0.75x) |" in text and "processes: 3" in text


def test_accuracy_keeps_the_largest_error_of_any_layer(tmp_path):
    rows = [{"operation": "norm", "stock": {"mean": m, "max": x}, "ours": {"mean": m, "max": x}}
            for m, x in ((1e-3, 5e-3), (3e-3, 4e-3))]
    json.dump({"rows": rows}, open(tmp_path / "accuracy.json", "w"))
    assert "| norm | 2.0000e-03 / 5.0000e-03 | - | 2.0000e-03 / 5.0000e-03 |" in report.report(tmp_path, "t")
