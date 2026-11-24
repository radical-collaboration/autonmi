"""The model servers: finding the model job's servers, and the fleet's transports to them.

The demo's model job (`jobs/model.sh`) starts one `vllm serve` per GPU and writes, once every server
answers, `endpoints` (one base URL per server, without `/v1`) and `api-key`. A campaign waits for
them (`wait_for_servers`), and each population's fleet gets one Flowgentic `HTTPTransport` per server
(`model_transports`) with the demo's settings (`autonmi.demo.fleet.openai_model`): temperature 0,
`max_tokens` 512, a 600 s timeout, and the model's thinking off as chat-template arguments of every
call. It waits out a server that went away, as the demo's fleet does (`model_recovery`). The settings
travel as a plain dict, so they cross into a population's process; the key stays in its file, since
the settings go into the run's records.
"""

from __future__ import annotations

import asyncio
import time
import urllib.request
from pathlib import Path
from typing import Any

THINKING_OFF = {"enable_thinking": False}  # Qwen3's switch; NVIDIA Nemotron 3 takes the same


def read_endpoints(path: str | Path) -> list[str]:
    """The base URLs in a model job's `endpoints` file; none while it is missing or empty."""
    if not path:
        return []
    path = Path(path)
    if not path.is_file():
        return []
    return [u.strip() for u in path.read_text().splitlines() if u.strip()]


def healthy(url: str, timeout: float = 5.0) -> bool:
    """Whether the server at `url` answers `/health` (vLLM answers it without a key)."""
    try:
        with urllib.request.urlopen(url.rstrip("/") + "/health", timeout=timeout):
            return True
    except Exception:  # noqa: BLE001 - any failure means not ready yet
        return False


async def wait_for_servers(
    endpoints_file: str | Path,
    api_key_file: str | Path | None = None,
    *,
    wait_s: float = 1800.0,
    name: str = "Qwen3-8B",
    max_tokens: int = 512,
    timeout_s: float = 600.0,
    thinking_off: dict | None = None,
    outage_s: float = 1800.0,
    poll_s: float = 5.0,
) -> dict:
    """The fleet's settings, once every server of the model job answers. The file is read again
    until all its servers answer, so a file left by an earlier job, or one rewritten by a job that
    was requeued while it started, does not hold the campaign. Raises `TimeoutError` after `wait_s`."""
    end = time.monotonic() + wait_s
    while True:
        urls = read_endpoints(endpoints_file)
        if urls and all([await asyncio.to_thread(healthy, u) for u in urls]):
            break
        if time.monotonic() > end:
            raise TimeoutError(f"no healthy servers in {endpoints_file} after {wait_s} s (last read: {urls})")
        await asyncio.sleep(poll_s)
    return {
        "endpoints": urls,
        "endpoints_file": str(endpoints_file),  # read again after a requeue (`ServerRecovery`)
        "api_key_file": str(api_key_file) if api_key_file else None,
        "name": name,
        "max_tokens": max_tokens,
        "timeout_s": timeout_s,
        "thinking_off": dict(THINKING_OFF if thinking_off is None else thinking_off),
        "outage_s": outage_s,
    }


def api_key(model: dict) -> str | None:
    """The key of a fleet's settings, read from its `api_key_file`. The settings never hold the key
    itself: they go into the run's records."""
    if model.get("api_key"):
        raise ValueError("give the model servers' key as api_key_file: the settings go into the run's records")
    path = model.get("api_key_file")
    key = Path(path).read_text().strip() if path else ""
    return key or None


def transport(model: dict, url: str, key: str | None):
    """A Flowgentic `HTTPTransport` to one server, with the fleet's settings: temperature 0,
    `max_tokens`, `timeout_s`, and `thinking_off` as the chat-template arguments of every call."""
    from flowgentic.fleet import HTTPTransport

    params: dict[str, Any] = {"temperature": 0, "max_tokens": int(model.get("max_tokens", 512))}
    thinking_off = model.get("thinking_off", THINKING_OFF)
    if thinking_off:
        params["extra_body"] = {"chat_template_kwargs": dict(thinking_off)}
    return HTTPTransport(
        model.get("name", "Qwen3-8B"),
        base_url=url.rstrip("/") + "/v1",
        api_key=key,
        timeout=float(model.get("timeout_s", 600.0)),
        **params,
    )


def endpoints_of(model: dict) -> list[str]:
    """The servers of the fleet's settings: `endpoints`, or else its `endpoints_file`'s."""
    return list(model.get("endpoints") or []) or read_endpoints(model.get("endpoints_file") or "")


def model_transports(model: dict) -> list:
    """One `transport` per server of the fleet's settings, with the demo's settings."""
    urls = endpoints_of(model)
    if not urls:
        raise ValueError("the model fleet has no endpoints")
    key = api_key(model)
    return [transport(model, u, key) for u in urls]


class ServerRecovery:
    """The check behind Flowgentic's `Recovery` for a model job's servers, as the demo's fleet has it
    (`autonmi.demo.fleet.Recovery`).

    Flowgentic waits out a replica whose calls failed with a transient error (a refused connection, a
    timeout, a 5xx, a 401 after a new key), for at most the fleet's `outage_s`, calling `check` every
    `poll_s`. The check reads the model job's endpoints and key files again and asks the server's
    `/health`: a server restarted in place comes back at its URL, while a job that was preempted and
    requeued comes back on new ports with a new key. A replica's transport is rebuilt the first time
    its check finds its URL or the key changed."""

    def __init__(self, model: dict, transports: list, health=healthy) -> None:
        self.model = model
        self.health = health
        self.transports = list(transports)
        key = api_key(model)
        self.built = [(u, key) for u in endpoints_of(model)]  # the URL and key of each transport

    def _now(self) -> tuple[list[str], str | None] | None:
        """The model job's servers and key now; None while its files are missing or partial."""
        try:
            urls = read_endpoints(self.model.get("endpoints_file") or "") or list(self.model.get("endpoints") or [])
            key = api_key(self.model)
        except OSError:
            return None
        if len(urls) != len(self.transports):
            return None  # a job still starting, or one with another number of servers
        return urls, key

    async def check(self, i: int):
        """Replica `i`'s transport once its server answers; a new one if its URL or key changed."""
        now = await asyncio.to_thread(self._now)
        if now is None or not await asyncio.to_thread(self.health, now[0][i]):
            return None
        urls, key = now
        if (urls[i], key) != self.built[i]:
            self.transports[i] = transport(self.model, urls[i], key)
            self.built[i] = (urls[i], key)
        return self.transports[i]


def model_recovery(model: dict, transports: list):
    """Flowgentic's `Recovery` for the fleet's servers, waiting `outage_s` (1,800 s, the demo's) for a
    replica to come back; None with `outage_s` 0, where a failed call fails at once."""
    outage_s = float(model.get("outage_s", 1800.0))
    if outage_s <= 0:
        return None
    from flowgentic.fleet import Recovery

    check = ServerRecovery(model, transports).check
    return Recovery(check, outage_s=outage_s, poll_s=float(model.get("poll_s", 5.0)))
