"""A stand-in for Flowgentic's owner of remote agents (`flowgentic.remote`), until a Flowgentic release has it.

The tests of `autonmi.remote` install it as `flowgentic.remote` when Flowgentic has none
(`tests/test_remote.py`). It follows the interface Flowgentic's design gives, as far as AUTONMI uses
it, and no further:

- `RemoteRunner(session, spec, backend=, store=, key_prefix=, then=, on_turn=, max_turns=,
  max_restarts=, stop_timeout=, keep_failed=)`, which an agent host drives with `start(agent)`. For
  each agent it builds the spec with the caller's factory, starts the agent on the session's agent
  backend, sends its turns as `AITask`s through the session until `then` gives no next turn, stops the
  agent however it ended (in the background when cancelled), and returns
  `Finished(RemoteOutput(answer, turns))`.
- `on_turn(TurnEvent)` once per send, before `then`; each turn's key `<token>/<n>`, and its uid
  `flowgentic.turn/<key>`.
- `stats()`, and `aclose(timeout)`, which waits for the stops in the background and then stops what
  is still live.
- The errors `AgentNotStarted`, `TurnFailed`, `SessionEnded` and `TurnLimitExceeded`.

It keeps no state in the store, restarts no agent and resumes none: AUTONMI asks for none of it.
"""

from __future__ import annotations

import asyncio
import inspect
import time
import uuid
from collections import Counter
from dataclasses import dataclass
from typing import Any

from flowgentic.host import Finished


@dataclass(frozen=True)
class TurnRecord:
    n: int
    key: str
    uid: str
    input: str
    answer: str | None
    new_messages: list
    usage: dict | None
    elapsed: float
    engine_turn: int


@dataclass(frozen=True)
class RemoteOutput:
    answer: str | None
    turns: tuple[TurnRecord, ...]


@dataclass(frozen=True)
class TurnEvent:
    agent_id: str
    n: int
    key: str
    uid: str
    state: str
    result: Any
    record: TurnRecord | None
    usage: dict | None
    exception: BaseException | None
    elapsed_s: float
    session_ended: bool
    resend: int = 0


class AgentNotStarted(RuntimeError):
    def __init__(self, agent_id: str, cause: BaseException) -> None:
        super().__init__(f"agent {agent_id} did not start: {type(cause).__name__}: {cause}")
        self.agent_id, self.cause = agent_id, cause


class TurnFailed(RuntimeError):
    def __init__(self, agent_id: str, key: str, uid: str, result: Any, cause: BaseException | None) -> None:
        super().__init__(f"agent {agent_id}: turn {key} failed: {type(cause).__name__}: {cause}")
        self.agent_id, self.key, self.uid, self.result, self.cause = agent_id, key, uid, result, cause


class SessionEnded(TurnFailed):
    pass


class TurnLimitExceeded(RuntimeError):
    pass


def _prompt(given: Any) -> str:
    if isinstance(given, str):
        return given
    if (
        isinstance(given, list)
        and len(given) == 1
        and isinstance(given[0], dict)
        and given[0].get("role") == "user"
        and isinstance(given[0].get("content"), str)
    ):
        return given[0]["content"]
    raise TypeError(f"an agent's input is a string or one user message, not {given!r:.80}")


class RemoteRunner:
    def __init__(
        self,
        session: Any,
        spec: Any,
        *,
        backend: str = "agents",
        store: Any = None,
        key_prefix: str = "",
        then: Any = None,
        on_turn: Any = None,
        max_turns: int = 20,
        max_restarts: int = 3,
        rebuild: Any = None,
        stop_timeout: float = 30.0,
        keep_failed: bool = True,
        store_threads: int = 8,
    ) -> None:
        engine = session.backends.get(backend)
        if engine is None or not all(hasattr(engine, m) for m in ("start_agents", "stop_agents", "agent_state")):
            raise ValueError(f"the session has no agent backend {backend!r}")
        self._session, self._engine, self._backend = session, engine, backend
        self._spec, self._then, self._on_turn = spec, then, on_turn
        self._max_turns, self._stop_timeout = max_turns, stop_timeout
        self._live: set[str] = set()
        self._stopping: set[asyncio.Future] = set()
        self._counts: Counter = Counter()
        self._unstopped: dict[str, str] = {}

    async def start(self, agent: Any) -> Finished:
        from rhapsody.api import AITask

        prompt = _prompt(agent.input)
        try:
            spec = self._spec(agent)
            if spec.agent_id != agent.id:
                raise ValueError(f"the spec names agent {spec.agent_id}")
            failed = await self._engine.start_agents([spec])
        except Exception as exc:
            self._counts["start_failures"] += 1
            raise AgentNotStarted(agent.id, exc) from exc
        if agent.id in failed:
            self._counts["start_failures"] += 1
            raise AgentNotStarted(agent.id, failed[agent.id])
        self._counts["agents_started"] += 1
        self._live.add(agent.id)
        token, turns, cancelled = uuid.uuid4().hex[:12], [], False
        try:
            for n in range(self._max_turns + 1):
                if n == self._max_turns:
                    raise TurnLimitExceeded(f"agent {agent.id}: more than {self._max_turns} turns")
                key = f"{token}/{n}"
                uid = f"flowgentic.turn/{key}"
                task = AITask(prompt=prompt, agent_id=agent.id, backend=self._backend, uid=uid)
                t0 = time.monotonic()
                self._counts["turns_sent"] += 1
                (future,) = await self._session.submit_tasks([task])
                try:
                    await future
                except Exception as exc:
                    result = task.get("return_value")
                    ended = bool(getattr(result, "session_ended", False))
                    self._counts["turns_failed"] += 1
                    self._counts["sessions_ended"] += ended
                    self._event(agent.id, n, key, uid, "FAILED", task, None, exc, t0, ended)
                    raise (SessionEnded if ended else TurnFailed)(agent.id, key, uid, None, exc) from exc
                result = task["return_value"]
                record = TurnRecord(
                    n=n,
                    key=key,
                    uid=uid,
                    input=prompt,
                    answer=result.answer,
                    new_messages=list(result.new_messages),
                    usage=task.get("usage"),
                    elapsed=result.elapsed,
                    engine_turn=result.turn,
                )
                turns.append(record)
                self._counts["turns_done"] += 1
                self._counts["sessions_ended"] += bool(result.session_ended)
                self._event(agent.id, n, key, uid, "DONE", task, record, None, t0, result.session_ended)
                following = self._then(agent.id, record) if self._then is not None else None
                if inspect.isawaitable(following):
                    following = await following
                if following is None:
                    break
                if result.session_ended:  # it restarts no agent: nothing can take the next turn
                    raise SessionEnded(agent.id, key, uid, record, RuntimeError("ended with its last turn"))
                prompt = following
        except asyncio.CancelledError:
            cancelled = True  # a turn cannot be cancelled: stop the agent, and don't wait for it
            stop = asyncio.ensure_future(self._stop(agent.id, 0))
            self._stopping.add(stop)
            stop.add_done_callback(self._stopping.discard)
            raise
        finally:
            if not cancelled:
                await self._stop(agent.id, self._stop_timeout)
        return Finished(RemoteOutput(turns[-1].answer, tuple(turns)))

    async def resume(self, agent: Any, done: dict) -> Finished:
        raise NotImplementedError("the stand-in resumes no agent")

    def _event(self, agent_id, n, key, uid, state, task, record, exc, t0, ended) -> None:
        if self._on_turn is not None:
            self._on_turn(
                TurnEvent(
                    agent_id,
                    n,
                    key,
                    uid,
                    state,
                    task.get("return_value"),
                    record,
                    task.get("usage"),
                    exc,
                    time.monotonic() - t0,
                    ended,
                )
            )

    async def _stop(self, agent_id: str, timeout: float | None) -> None:  # noqa: ASYNC109 - stop_agents'
        self._live.discard(agent_id)  # before the await, so that aclose does not stop it again
        try:
            errors = await self._engine.stop_agents([agent_id], timeout=timeout)
        except Exception as exc:  # noqa: BLE001 - recorded as the agent's stop failure
            errors = {agent_id: exc}
        if agent_id in errors:
            self._counts["stop_failures"] += 1
            self._unstopped[agent_id] = f"{type(errors[agent_id]).__name__}: {errors[agent_id]}"
        else:
            self._counts["agents_stopped"] += 1

    async def aclose(self, timeout: float = 30.0) -> None:  # noqa: ASYNC109 - Flowgentic's interface
        if self._stopping:
            _, late = await asyncio.wait(set(self._stopping), timeout=timeout)
            if late:
                self._unstopped["(in the background)"] = f"{len(late)} stops outlasted aclose's timeout"
        for agent_id in list(self._live):
            await self._stop(agent_id, 0)

    def stats(self) -> dict:
        keys = ("agents_started", "start_failures", "agents_stopped", "stop_failures", "turns_sent")
        return {
            **{k: self._counts[k] for k in keys},
            "unstopped": dict(self._unstopped),
            "turns_done": self._counts["turns_done"],
            "turns_failed": self._counts["turns_failed"],
            "sessions_ended": self._counts["sessions_ended"],
        }
