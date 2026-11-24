"""The model servers' own counters, sampled over a run.

`nvidia-smi` reads a GPU as busy whenever a kernel runs, so it showed 99 % while vLLM ran 10 to 20
requests (M1). vLLM's Prometheus metrics say what the server does: requests running and waiting,
KV cache use, prompt and generated tokens, prefix-cache queries and hits, preemptions, and the
prompt tokens it had to compute (not found in its prefix cache).
"""

from __future__ import annotations

import re
import threading
import time
import urllib.request

GAUGES = ("num_requests_running", "num_requests_waiting", "kv_cache_usage_perc")
COUNTERS = (
    "prompt_tokens_total",
    "generation_tokens_total",
    "prefix_cache_queries_total",
    "prefix_cache_hits_total",
    "num_preemptions_total",
    "request_success_total",
    "request_prefill_kv_computed_tokens_sum",
)
_LABEL = re.compile(r'(\w+)="([^"]*)"')


def fetch(url: str, key: str | None, timeout: float = 5.0) -> str:
    req = urllib.request.Request(
        url.rstrip("/") + "/metrics", headers={"Authorization": f"Bearer {key}"} if key and key != "EMPTY" else {}
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read().decode()


def parse(text: str) -> tuple[dict[str, float], dict[str, str]]:
    """vLLM's metrics summed over labels, and the labels of `vllm:cache_config_info`."""
    values: dict[str, float] = {}
    cache_info: dict[str, str] = {}
    for line in text.splitlines():
        if not line.startswith("vllm:"):
            continue
        name, _, value = line.rpartition(" ")
        base = name.split("{", 1)[0][len("vllm:") :]
        if base == "cache_config_info":
            cache_info = dict(_LABEL.findall(name))
            continue
        if base.endswith(("_bucket", "_created")):
            continue
        try:
            values[base] = values.get(base, 0.0) + float(value)
        except ValueError:
            pass
    return values, cache_info


def kv_capacity(cache_info: dict[str, str]) -> int | None:
    """The KV cache's size in tokens, from `cache_config_info`'s labels."""
    try:
        return int(cache_info["num_gpu_blocks"]) * int(cache_info["block_size"])
    except (KeyError, ValueError):
        return None


class VllmSampler(threading.Thread):
    """Reads each server's metrics every `interval` seconds, into one time series per server."""

    def __init__(self, endpoints: list[str], key: str | None, interval: float = 2.0) -> None:
        super().__init__(name="vllm-sampler", daemon=True)
        self.endpoints = list(endpoints)
        self.key = key
        self.interval = interval
        self.series: dict[str, dict[str, list]] = {
            u: {"t": [], **{g: [] for g in GAUGES}, **{c: [] for c in COUNTERS}} for u in self.endpoints
        }
        self.cache_info: dict[str, dict] = {}
        self.errors = 0
        self._halt = threading.Event()

    def sample(self) -> None:
        for u in self.endpoints:
            try:
                values, info = parse(fetch(u, self.key))
            except Exception:  # noqa: BLE001 - a missed sample is counted, not fatal
                self.errors += 1
                continue
            if info:
                self.cache_info[u] = info
            s = self.series[u]
            s["t"].append(time.time())
            for name in GAUGES + COUNTERS:
                s[name].append(values.get(name))

    def run(self) -> None:
        while not self._halt.is_set():
            t = time.monotonic()
            self.sample()
            self._halt.wait(max(self.interval - (time.monotonic() - t), 0.0))

    def stop(self) -> None:
        self._halt.set()
        self.join(timeout=30)
        self.sample()  # the last counters, after the run

    def raw(self) -> dict:
        return {
            "interval_s": self.interval,
            "errors": self.errors,
            "cache_info": self.cache_info,
            "series": self.series,
        }
