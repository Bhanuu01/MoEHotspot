"""GPU power sampling and energy per CUDA-graph replay (no model code; usable in any venv).

PowerSampler runs nvidia-smi in the background (power field from MOE_POWER_FIELD,
default power.draw.instant, every 20 ms). graph_energy() captures fn in a CUDA graph,
replays it back to back for about `seconds`, and returns joules per call from the mean
power over the middle 80% of the window times the elapsed time, divided by calls.
"""
import os, sys  # noqa: E401
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # the repository root, for moehotspot

import os
import statistics
import subprocess
import threading
import time

import torch


class PowerSampler:
    def __init__(self, interval_ms=20):
        field = os.environ.get("MOE_POWER_FIELD", "power.draw.instant")
        self.samples = []
        self.proc = subprocess.Popen(
            ["nvidia-smi", f"--query-gpu={field}", "--format=csv,noheader,nounits",
             f"-lms={interval_ms}", "-i", os.environ.get("MOE_POWER_GPU", "0")],
            stdout=subprocess.PIPE, text=True, bufsize=1)
        self.thread = threading.Thread(target=self._read, daemon=True)
        self.thread.start()

    def _read(self):
        for line in self.proc.stdout:
            try:
                self.samples.append((time.time(), float(line.split(",")[0])))
            except ValueError:
                pass

    def window(self, start, end):
        return [w for t, w in self.samples if start <= t <= end]

    def stop(self):
        self.proc.terminate()
        self.proc.wait()


def idle_watts(seconds=3.0):
    torch.cuda.synchronize()
    sampler = PowerSampler()
    time.sleep(seconds + 0.5)
    sampler.stop()
    values = [w for _, w in sampler.samples]
    return statistics.median(values) if values else float("nan")


def graph_energy(fn, sampler, seconds=4.0, est_us=None):
    """Joules per call, mean watts, microseconds per call and the number of power readings, for back-to-back
    replays of fn's CUDA graph."""
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        for _ in range(3):
            fn()
    torch.cuda.current_stream().wait_stream(side)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        fn()
    torch.cuda.synchronize()
    if est_us is None:
        start = time.perf_counter()
        for _ in range(50):
            graph.replay()
        torch.cuda.synchronize()
        est_us = (time.perf_counter() - start) / 50 * 1e6
    calls = max(100, int(seconds * 1e6 / est_us))
    for _ in range(min(calls, 2000)):  # warm the clocks up
        graph.replay()
    torch.cuda.synchronize()
    t0 = time.time()
    for _ in range(calls):
        graph.replay()
    torch.cuda.synchronize()
    t1 = time.time()
    time.sleep(0.1)
    trim = 0.1 * (t1 - t0)
    watts = sampler.window(t0 + trim, t1 - trim)
    if len(watts) < 5:
        return float("nan"), float("nan"), (t1 - t0) / calls * 1e6, len(watts)
    mean_w = statistics.mean(watts)
    return mean_w * (t1 - t0) / calls, mean_w, (t1 - t0) / calls * 1e6, len(watts)
