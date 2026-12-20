"""The energy table: medians over processes, ratios within a process, the fastest stock as the base."""
import csv
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "tools"))
import generate_energy_report as report  # noqa: E402


def write(folder, process, rows):
    with open(folder / f"energy_b1_r{process}.csv", "w", newline="") as handle:
        out = csv.writer(handle)
        out.writerow(["batch", "implementation", "status", "energy_j_per_token", "watts", "energy_run_s", "idle_watts"])
        out.writerows([1, *row] for row in rows)


def test_ratios_are_to_the_fastest_stock_within_each_process(tmp_path):
    for process, stock in ((1, 4.0), (2, 8.0), (3, 5.0)):
        write(tmp_path, process, [("generate", "ok", stock, 200, 2.0, 100), ("generate+grouped", "ok", 1.0, 200, 3.0, 100),
                                  ("moehotspot", "ok", 2.0, 400, 1.0, 100), ("moehotspot+fkv", "failed: X", "", "", "", "")])
    records = {r["arm"]: r for r in report.compare(report.read(tmp_path)[1])}
    assert set(records) == {"generate", "generate+grouped", "moehotspot"}
    assert records["generate"]["fastest_stock"] and records["generate"]["j_per_token"] == 5.0
    ours = records["moehotspot"]
    assert ours["ratio"] == pytest.approx(0.4) and ours["ratio_range"] == pytest.approx([0.25, 0.5])
    assert ours["ratio_without_idle"] == pytest.approx(1.5 / 2.5)  # 2 J at 400 W and 5 J at 200 W, idle 100 W


def test_arms_with_different_processes_are_refused(tmp_path):
    write(tmp_path, 1, [("generate", "ok", 1, 200, 1, 100), ("moehotspot", "ok", 1, 200, 1, 100)])
    write(tmp_path, 2, [("generate", "ok", 1, 200, 1, 100)])
    with pytest.raises(ValueError, match="different processes"):
        report.compare(report.read(tmp_path)[1])
