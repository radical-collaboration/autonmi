"""The model servers' own counters, sampled over a run.

A GPU's utilisation counts it busy whenever a kernel runs, so it says little about a vLLM server.
vLLM's Prometheus metrics (`GET /metrics`) say what the server does: requests running and waiting,
KV cache use, prompt and generated tokens, prefix-cache queries and hits, preemptions, and the
prompt tokens it had to compute (not found in its prefix cache). `VllmSampler` reads them from every
server over a run; the script writes `raw()` to `<run>/vllm/vllm.json`, where
`autonmi.assemble.verify_vllm` reads it.
"""

from __future__ import annotations

import re
import threading
import time
import urllib.request

__all__ = ["VllmSampler", "fetch", "parse"]

_GAUGES = ("num_requests_running", "num_requests_waiting", "kv_cache_usage_perc")
_COUNTERS = (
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
    """Return a server's Prometheus metrics, the text of `GET <url>/metrics`.

    Args:
        url: The server's base URL, without `/v1`.
        key: The servers' key, sent as a bearer token; None or `"EMPTY"`: no key.
        timeout: Seconds to wait for the answer.

    Raises:
        OSError: The server did not answer, or answered with an error status.
    """
    req = urllib.request.Request(
        url.rstrip("/") + "/metrics", headers={"Authorization": f"Bearer {key}"} if key and key != "EMPTY" else {}
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read().decode()


def parse(text: str) -> tuple[dict[str, float], dict[str, str]]:
    """Sum vLLM's metrics over their labels, and read the labels of `vllm:cache_config_info`.

    Only `vllm:` lines count. Histograms' `_bucket` lines and every `_created` line are left out; a
    histogram's `_sum` and `_count` stay. A value that is not a number is skipped.

    Returns:
        The values by name without the `vllm:` prefix, each summed over its label sets, in vLLM's
        units: counters since the server started; `kv_cache_usage_perc` a fraction per engine, 1
        for a full cache, so a server of several engines sums theirs. And the labels of
        `vllm:cache_config_info` by name, as strings; empty without it.
    """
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


class VllmSampler(threading.Thread):
    """Read each server's metrics every `interval` seconds, into one time series per server.

    A daemon thread: `start()` it, and `stop()` it once the run has ended. A server that does not
    answer misses that sample, counted in `errors`.

    Args:
        endpoints: The servers' base URLs, without `/v1`.
        key: The servers' key; None or `"EMPTY"`: no key.
        interval: Seconds between samples.

    Attributes:
        series: Per server URL, `"t"`, the samples' times (Unix seconds), and a list aligned with
            it for each of `num_requests_running`, `num_requests_waiting`, `kv_cache_usage_perc`,
            `prompt_tokens_total`, `generation_tokens_total`, `prefix_cache_queries_total`,
            `prefix_cache_hits_total`, `num_preemptions_total`, `request_success_total` and
            `request_prefill_kv_computed_tokens_sum`, as `parse` gives them; None where a sample
            lacked the metric.
        cache_info: Per server URL, its last `vllm:cache_config_info` labels.
        errors: Samples missed, a server's failed fetch or parse counting one.
    """

    def __init__(self, endpoints: list[str], key: str | None, interval: float = 2.0) -> None:
        super().__init__(name="vllm-sampler", daemon=True)
        self.endpoints = list(endpoints)
        self.key = key
        self.interval = interval
        self.series: dict[str, dict[str, list]] = {
            u: {"t": [], **{g: [] for g in _GAUGES}, **{c: [] for c in _COUNTERS}} for u in self.endpoints
        }
        self.cache_info: dict[str, dict] = {}
        self.errors = 0
        self._halt = threading.Event()

    def sample(self) -> None:
        """Take one sample of every server, now."""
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
            for name in _GAUGES + _COUNTERS:
                s[name].append(values.get(name))

    def run(self) -> None:
        """Sample every `interval` seconds until `stop`."""
        while not self._halt.is_set():
            t = time.monotonic()
            self.sample()
            self._halt.wait(max(self.interval - (time.monotonic() - t), 0.0))

    def stop(self) -> None:
        """Stop sampling, wait up to 30 s for the thread, then take a last sample, after the run.

        Raises:
            RuntimeError: The sampler was never started.
        """
        self._halt.set()
        self.join(timeout=30)
        self.sample()

    def raw(self) -> dict:
        """Return what was sampled, for `vllm.json`.

        Returns:
            `{"interval_s": interval, "errors": errors, "cache_info": cache_info, "series": series}`.
            The example mini-app adds `endpoints_at_end`, the model job's servers once the run has
            ended, which tells `verify_vllm` that the job moved.
        """
        return {
            "interval_s": self.interval,
            "errors": self.errors,
            "cache_info": self.cache_info,
            "series": self.series,
        }
