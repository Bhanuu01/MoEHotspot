"""tools/full_setup_report.py on numbers worked out by hand."""
import json
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "tools"))
import full_setup_report  # noqa: E402


def write(path, rows, first):
    path.write_text(f"batch,implementation,status,tpot_ms,{first}\n" + "".join(",".join(map(str, r)) + "\n" for r in rows))


def test_fastest_stock_medians_and_failures(tmp_path, monkeypatch, capsys):
    folder = tmp_path / "run"
    folder.mkdir()
    (folder / "gpu.txt").write_text("Some GPU\n")
    for r, (default, graph, ours) in enumerate(((5, 4, 2), (6, 3, 2.5), (7, 3.5, 1)), 1):
        write(folder / f"loop_p128_r{r}.csv", [(4, "stock-default", "ok", default, 10), (4, "stock-grouped_mm+graph", "ok", graph, 12),
                                               (4, "moehotspot+graph", "ok", ours, 20), (8, "stock-default", "ok", 9, 10),
                                               (8, "stock-grouped_mm+graph", "failed: no graph", "", ""), (8, "moehotspot+graph", "ok", 3, 5)], "ttft_ms")
        write(folder / f"loop_switched_p128_r{r}.csv", [(8, "stock-switched+graph", "ok", 6, 11)], "ttft_ms")
        write(folder / f"vllm_p128_r{r}.csv", [(4, "vllm", "ok", 1, 8)], "ttft_ms")
        write(folder / f"generate_r{r}.csv", [(4, "generate", "ok", 12, 30, 0.9), (4, "generate+grouped", "ok", 8, 30, 0.6), (4, "moehotspot", "ok", 2, 40, 1.2)],
              "first_token_ms,total_s")
    monkeypatch.setattr(sys, "argv", ["x", f"gpu={folder}", "--out", str(tmp_path / "out")])
    full_setup_report.main()
    text, data = capsys.readouterr().out, json.load(open(tmp_path / "out" / "full_setup.json"))["gpu"]
    assert "| 128 | 4 | 6.00 (5.00-7.00) | 3.50 (3.00-4.00) | not run | 2.00 (1.00-2.50) | 1.75x | 1.20-3.50x | 1.00 (1.00-1.00) | 2.00x |" in text
    assert "| 128 | 8 | 9.00 (9.00-9.00) | failed | 6.00 (6.00-6.00) | 3.00 (3.00-3.00) | 2.00x | 2.00-2.00x |  |  |" in text
    assert [r["ratio"] for r in data["generate"]] == [4.0] and data["first_token"][0]["ratio"] == pytest.approx(0.5)
    assert data["total"] == [{"prompt": 128, "batch": 4, "stock": ["generate+grouped", 0.6], "ours": ["moehotspot", 1.2], "ratio": 0.5, "each_process": [0.5, 0.5]}]
    assert data["generate_first_token"][0]["ratio"] == pytest.approx(0.75)
    assert data["loop"][0]["stock"] == ["stock-grouped_mm+graph", 3.5]
