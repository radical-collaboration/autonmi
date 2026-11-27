"""The model servers: finding the model job's servers, and the fleet's transports to them.

The model job (`jobs/model.sh`) starts one `vllm serve` per GPU and writes, once every server
answers, `endpoints` (one base URL per server, without `/v1`) and `api-key`. A campaign waits for
them (`wait_for_servers`), which returns the fleet's `ModelSettings`; with them in
`PopulationConfig.model`, each population's fleet gets one Flowgentic `HTTPTransport` per server, and
waits out a server that went away. The settings pickle into a population's process and go into the
run's records, so they hold the key's file, never the key.
"""

from __future__ import annotations

import asyncio
import time
import urllib.request
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from flowgentic.fleet import HTTPTransport, Recovery

__all__ = ["ModelSettings", "api_key", "read_endpoints", "wait_for_servers"]

_THINKING_OFF = {"enable_thinking": False}  # Qwen3's switch; NVIDIA Nemotron 3 takes the same


@dataclass(frozen=True)
class ModelSettings:
    """An OpenAI-compatible fleet: where its servers are, and how each call is made.

    Every call is made at temperature 0.

    Attributes:
        endpoints: The servers' base URLs, without `/v1`; empty: `endpoints_file`'s.
        endpoints_file: The model job's `endpoints` file, read again after an outage.
        api_key_file: The file that holds the servers' key; None: no key.
        name: The served model's name.
        max_tokens: Tokens per reply.
        timeout_s: Seconds per call.
        thinking_off: Chat-template arguments sent with every call; empty: none, so a model whose
            template thinks by default, as Qwen3's does, thinks.
        outage_s: Seconds a call waits for its server to come back; 0: a failed call fails at once.
        poll_s: Seconds between checks of the servers, while waiting for them and during an outage.
    """

    endpoints: tuple[str, ...] = ()
    endpoints_file: str | None = None
    api_key_file: str | None = None
    name: str = "Qwen3-8B"
    max_tokens: int = 512
    timeout_s: float = 600.0
    thinking_off: Mapping[str, Any] = field(default_factory=lambda: dict(_THINKING_OFF))
    outage_s: float = 1800.0
    poll_s: float = 5.0


def read_endpoints(path: str | Path) -> list[str]:
    """Return the base URLs in a model job's `endpoints` file, one per non-blank line.

    Returns:
        The URLs, stripped; empty while the file is missing or empty, or when `path` is empty.

    Raises:
        OSError: The file exists but cannot be read.
    """
    if not path:
        return []
    path = Path(path)
    if not path.is_file():
        return []
    return [u.strip() for u in path.read_text().splitlines() if u.strip()]


def _healthy(url: str, timeout: float = 5.0) -> bool:
    """Tell whether the server at `url` answers `/health` (vLLM answers it without a key)."""
    try:
        with urllib.request.urlopen(url.rstrip("/") + "/health", timeout=timeout):
            return True
    except Exception:  # noqa: BLE001 - any failure means not ready yet
        return False


async def wait_for_servers(
    endpoints_file: str | Path, api_key_file: str | Path | None = None, *, wait_s: float = 1800.0, **settings: Any
) -> ModelSettings:
    """Return the fleet's settings once every server of the model job answers `/health`.

    The file is read again until all its servers answer, so a file left by an earlier job, or one
    rewritten by a job that was requeued while it started, does not hold the campaign.

    Args:
        endpoints_file: The model job's `endpoints` file.
        api_key_file: The file that holds the servers' key; None: no key.
        wait_s: Seconds to wait for every server to answer.
        **settings: More `ModelSettings` fields; `poll_s` also sets how often the servers are asked.

    Returns:
        The settings, with `endpoints` the servers that answered.

    Raises:
        TimeoutError: Not every server answered within `wait_s`.
        TypeError: A key of `settings` is not a `ModelSettings` field.
    """
    model = ModelSettings(
        endpoints_file=str(endpoints_file), api_key_file=str(api_key_file) if api_key_file else None, **settings
    )
    end = time.monotonic() + wait_s
    while True:
        urls = read_endpoints(endpoints_file)
        if urls and all([await asyncio.to_thread(_healthy, u) for u in urls]):
            return replace(model, endpoints=tuple(urls))
        if time.monotonic() > end:
            raise TimeoutError(f"no healthy servers in {endpoints_file} after {wait_s} s (last read: {urls})")
        await asyncio.sleep(model.poll_s)


def api_key(model: ModelSettings) -> str | None:
    """Return the servers' key, read from `model.api_key_file`.

    Returns:
        The key, stripped; None without a key file, or with an empty one.

    Raises:
        OSError: The key file cannot be read.
    """
    key = Path(model.api_key_file).read_text().strip() if model.api_key_file else ""
    return key or None


def _transport(model: ModelSettings, url: str, key: str | None) -> HTTPTransport:
    """Make a Flowgentic `HTTPTransport` to one server, with the fleet's settings."""
    from flowgentic.fleet import HTTPTransport

    params: dict[str, Any] = {"temperature": 0, "max_tokens": model.max_tokens}
    if model.thinking_off:
        params["extra_body"] = {"chat_template_kwargs": dict(model.thinking_off)}
    return HTTPTransport(model.name, base_url=url.rstrip("/") + "/v1", api_key=key, timeout=model.timeout_s, **params)


def _endpoints_of(model: ModelSettings) -> list[str]:
    """Return the fleet's servers: `endpoints`, or else its `endpoints_file`'s."""
    return list(model.endpoints) or read_endpoints(model.endpoints_file or "")


def _model_transports(model: ModelSettings) -> list[HTTPTransport]:
    """Make one `_transport` per server of the fleet; raise `ValueError` when it has none."""
    urls = _endpoints_of(model)
    if not urls:
        raise ValueError("the model fleet has no endpoints")
    key = api_key(model)
    return [_transport(model, u, key) for u in urls]


class _ServerRecovery:
    """The check behind Flowgentic's `Recovery` for a model job's servers.

    Flowgentic waits out a replica whose calls failed with a transient error (a refused connection, a
    timeout, a 5xx, a 401 after a new key), for at most the fleet's `outage_s`, calling `check` every
    `poll_s`. The check reads the model job's endpoints and key files again and asks the server's
    `/health`: a server restarted in place comes back at its URL, while a job that was preempted and
    requeued comes back on new ports with a new key. A replica's transport is rebuilt the first time
    its check finds its URL or the key changed.
    """

    def __init__(
        self, model: ModelSettings, transports: list[HTTPTransport], health: Callable[[str], bool] = _healthy
    ) -> None:
        self.model = model
        self.health = health
        self.transports = list(transports)
        key = api_key(model)
        self.built = [(u, key) for u in _endpoints_of(model)]  # the URL and key of each transport

    def _now(self) -> tuple[list[str], str | None] | None:
        """Return the model job's servers and key now; None while its files are missing or partial."""
        try:
            urls = read_endpoints(self.model.endpoints_file or "") or list(self.model.endpoints)
            key = api_key(self.model)
        except OSError:
            return None
        if len(urls) != len(self.transports):
            return None  # a job still starting, or one with another number of servers
        return urls, key

    async def check(self, i: int) -> HTTPTransport | None:
        """Return replica `i`'s transport once its server answers, a new one if its URL or key changed."""
        now = await asyncio.to_thread(self._now)
        if now is None or not await asyncio.to_thread(self.health, now[0][i]):
            return None
        urls, key = now
        if (urls[i], key) != self.built[i]:
            self.transports[i] = _transport(self.model, urls[i], key)
            self.built[i] = (urls[i], key)
        return self.transports[i]


def _model_recovery(model: ModelSettings, transports: list[HTTPTransport]) -> Recovery | None:
    """Make Flowgentic's `Recovery` for the fleet's servers; None with `outage_s` 0: a failed call fails."""
    if model.outage_s <= 0:
        return None
    from flowgentic.fleet import Recovery

    check = _ServerRecovery(model, transports).check
    return Recovery(check, outage_s=model.outage_s, poll_s=model.poll_s)
