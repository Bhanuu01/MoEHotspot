"""The comparison with other kernels (moe_layer_fair_bench.py): saved calls, proof of tuning, report."""
import contextlib
import csv
import importlib.util
import json
import sys
import types
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))
import moe_layer_fair_bench as bench  # noqa: E402


def load_tool(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "tools" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("family", ["mixtral", "qwen"])
def test_saved_calls_reproduce_the_models_own_expert_output(family, tmp_path):
    from transformers import AutoModelForCausalLM
    from transformers.integrations.moe import ALL_EXPERTS_FUNCTIONS

    import helpers
    torch.manual_seed(0)
    config = getattr(helpers, f"{family}_config")()
    model = AutoModelForCausalLM.from_config(config, experts_implementation="grouped_mm").bfloat16().eval()
    real = {}
    module = model.model.layers[1].mlp.experts
    module.register_forward_hook(lambda m, a, k, out: real.update({out.shape[0]: out.clone()}), with_kwargs=True)
    batches = [torch.randint(0, 97, (rows, 12)) for rows in (1, 3)]
    calls = bench.capture_calls(model, batches, [0, 1])
    assert set(calls) == {(1, 0), (1, 1), (3, 0), (3, 1)}
    data = {"class": (type(module).__module__, type(module).__name__),
            "weights": {1: {"gate_up_proj": module.gate_up_proj.detach(), "down_proj": module.down_proj.detach()}}}
    torch.save({"data": data, "calls": calls}, tmp_path / "calls.pt")
    saved = torch.load(tmp_path / "calls.pt", weights_only=True)  # readable without Transformers' classes
    experts = bench.build_experts(saved["data"], model.config, 1, device="cpu")
    for rows in (1, 3):
        call = saved["calls"][rows, 1]
        assert call["hidden"].shape[0] == call["ids"].shape[0] == rows
        out = ALL_EXPERTS_FUNCTIONS["grouped_mm"](experts, call["hidden"], call["ids"], call["gates"])
        assert bench.difference(out, real[rows])[0]


def test_layers():
    assert bench.layers_to_use("", 32) == [0, 15, 31] and bench.layers_to_use("2,5", 6) == [2, 5]
    for text, count in (("6", 6), ("-1", 6), ("1,1", 6)):
        with pytest.raises(ValueError):
            bench.layers_to_use(text, count)


def test_difference_sees_one_bit():
    stock = torch.randn(4, 8, generator=torch.Generator().manual_seed(0)).bfloat16()
    other = stock.clone()
    assert bench.difference(other, stock) == (True, 0.0)
    other.view(torch.int16)[2, 3] += 1
    same, error = bench.difference(other, stock)
    assert not same and 0 < error < 0.01


def store(folder, name, times):
    target = folder / name
    target.mkdir(parents=True)
    stored = {"key": ["False", f"torch.Size([{name}, 4])"],
              "configs_timings": [[f"config {i}", [t, t, t]] for i, t in enumerate(times)]}
    (target / "gemm_tuned.autotune.json").write_text(json.dumps(stored))


@pytest.mark.parametrize("failed, trusted", [(0, True), (2, True), (21, False), (22, False)])
def test_failed_sonicmoe_tuning_is_refused(tmp_path, failed, trusted):
    """21 and 22 of 22 are what job 26981673 recorded while its compile workers died."""
    store(tmp_path, "8", [float("inf")] * failed + [0.5 + i for i in range(22 - failed)])
    records = bench.sonicmoe_records(tmp_path)
    assert [r["failed"] for r in records] == [failed] and records[0]["candidates"] == 22
    assert bool(bench.untuned(records)) != trusted
    if failed < 22:
        assert records[0]["best"] == f"config {failed}" and records[0]["best_ms"] == 0.5


def test_untuned_vllm_kernel_is_refused():
    def found(hits, misses, skipped=0):
        return types.SimpleNamespace(hits=hits, misses=misses, skipped=skipped, records=[])
    bench.check_report("x", found(5, 0))
    for bad in (found(5, 1), found(0, 0), found(5, 0, 1)):
        with pytest.raises(SystemExit):
            bench.check_report("x", bad)


def test_interleaving_rotates_and_times_inside_the_context(monkeypatch):
    log, active = [], []

    @contextlib.contextmanager
    def context(name):
        active.append(name)
        yield
        active.pop()

    monkeypatch.setattr(bench, "graph_time_us", lambda fn: log.append((fn(), active[-1])) or float(len(log)))
    times = bench.interleaved({n: (lambda n=n: n) for n in "abc"}, 3, context)
    assert [a for a, _ in log] == list("abcbcacab") and all(a == b for a, b in log)
    assert times == {"a": [1.0, 6.0, 8.0], "b": [2.0, 4.0, 9.0], "c": [3.0, 5.0, 7.0]}


def test_shim_gives_workers_the_real_kernel(tmp_path, monkeypatch):
    shim = load_tool("sonicmoe_shim")
    build = tmp_path / "sonic" / "build" / "torch-cuda"
    build.mkdir(parents=True)
    (build / "metadata.json").write_text(json.dumps({"id": "_sonic_moe_test_id"}))
    monkeypatch.setenv("LOCAL_KERNELS", f"other/one=/nowhere:{shim.REPO}={tmp_path / 'sonic'}")
    monkeypatch.setattr(sys, "argv", ["shim", str(tmp_path / "shim")])
    shim.main()
    real = types.ModuleType("_sonic_moe_test_id")

    def get_kernel(repo, revision):
        assert (repo, revision) == (shim.REPO, "ep-support")
        sys.modules["_sonic_moe_test_id"] = real  # what the kernels package does
        return real

    monkeypatch.setitem(sys.modules, "kernels", types.SimpleNamespace(get_kernel=get_kernel))
    monkeypatch.syspath_prepend(str(tmp_path / "shim"))
    try:
        assert importlib.import_module("_sonic_moe_test_id") is real
    finally:
        sys.modules.pop("_sonic_moe_test_id", None)
    with pytest.raises(SystemExit):
        shim.local_kernel(shim.REPO, "other/one=/nowhere")


# ---- report -------------------------------------------------------------------------------------

def write_runs(folder, scale, processes=3):
    """Planted times: ours 100 us at batch 1 and 200 at 8; the others are `scale` times that."""
    for p in range(1, processes + 1):
        rows = {"transformers": [], "vllm": []}
        for batch, ours in ((1, 100.0), (8, 200.0)):
            for layer in (0, 5):
                for name, factor in {"moehotspot": 1.0, **scale}.items():
                    env = "vllm" if name.startswith("vllm") else "transformers"
                    rows[env].append({"batch": batch, "layer": layer, "implementation": name,
                                      "us": ours * p * (factor + 0.1 * (layer == 5) * (factor != 1.0))})
        tuning = [{"candidates": 22, "failed": 1, "best_ms": 1.0, "slowest_ms": 3.0}]
        (folder / f"mixtral_transformers_r{p}.json").write_text(
            json.dumps({"rows": rows["transformers"], "sonicmoe_records": tuning}))
        (folder / f"mixtral_vllm_r{p}.json").write_text(
            json.dumps({"rows": rows["vllm"], "lookups": {"vllm-cutedsl-tuned": {"hits": 9, "misses": 0}}}))


SCALE = {"grouped_mm": 1.5, "sonicmoe": 0.8, "vllm-triton": 0.95, "vllm-cutedsl-engine": 1.3,
         "vllm-cutedsl-tuned": 1.2, "vllm-cutedsl-untuned": 1.4}


def test_report_recovers_planted_ratios(tmp_path):
    report = load_tool("fair_report")
    write_runs(tmp_path, SCALE)
    table = report.compare_layers(report.load_layers(tmp_path, "mixtral"))
    for batch, ours in ((1, 200.0), (8, 400.0)):
        assert table[batch]["moehotspot"][0] == pytest.approx(ours)  # the middle process is twice the first
        expect = {"grouped_mm": ([1.5, 1.6], "ours faster"), "sonicmoe": ([0.8, 0.9], "ours slower"),
                  "vllm-triton": ([0.95, 1.05], "mixed"), "vllm-cutedsl": ([1.2, 1.3], "ours faster")}
        for name, (ratios, word) in expect.items():
            assert table[batch][name][1] == pytest.approx(ratios) and table[batch][name][2] == word
    text = report.report(tmp_path)
    assert "1 of 22 candidates failed" in text and "9 lookups found a tuned setting, 0 did not" in text


def test_report_refuses_unequal_processes(tmp_path):
    report = load_tool("fair_report")
    write_runs(tmp_path, SCALE)
    (tmp_path / "mixtral_vllm_r3.json").unlink()
    with pytest.raises(ValueError, match="pair up"):
        report.load_layers(tmp_path, "mixtral")
    write_runs(tmp_path, SCALE)
    data = json.loads((tmp_path / "mixtral_transformers_r2.json").read_text())
    data["rows"].pop()
    (tmp_path / "mixtral_transformers_r2.json").write_text(json.dumps(data))
    with pytest.raises(ValueError, match="different points"):
        report.load_layers(tmp_path, "mixtral")


def test_decode_table(tmp_path):
    report = load_tool("fair_report")
    for p, (a, b) in enumerate(((1.0, 5.0), (3.0, None), (2.0, 6.0)), 1):
        with open(tmp_path / f"qwen_loop_r{p}.csv", "w", newline="") as handle:
            writer = csv.DictWriter(handle, ["batch", "implementation", "status", "tpot_ms"])
            writer.writeheader()
            writer.writerow({"batch": 4, "implementation": "ours", "status": "ok", "tpot_ms": a})
            writer.writerow({"batch": 4, "implementation": "other", "status": "ok" if b else "failed: x",
                             "tpot_ms": b or ""})
    assert report.decode_table(tmp_path, "qwen_loop_r*.csv")[-1] == "| 4 | 2.00 | failed 1/3 |"
