"""Admission that keeps the contexts of the agents being served in the model servers' prefix cache.

Flowgentic's `AdmissionGate` is first come, first served. When the GPU is the bottleneck, thousands
of agents queue for admission, and an agent back from a quick tool joins the end of the queue: by
its turn the server has written hundreds of other contexts, so its own was evicted, and the call
recomputes it. With long contexts that recompute is most of the GPU's work.

`CacheAdmission` keeps a working set per replica, as an operating system keeps a process's pages:

- **Residents.** An agent becomes resident when its call is admitted from outside the working set,
  and stays resident while it keeps coming back. Its size is its last call's context estimate.
- **Residents first.** A resident's call is admitted before any other, first come first served
  among residents; it is held only by the request and token caps, as before.
- **Newcomers by the budget.** Another agent's call (its first, or one after a long absence) is
  admitted, first come first served, only when no resident's call waits and the residents'
  contexts and its own fit `resident_tokens`, a budget below the server's KV cache. A resident
  that has been away (no call waiting or in flight) for `keep_s` seconds gives up its place to
  make room; so does an agent that ended (`forget`).
- **Growth.** Contexts grow with every call, so the residents can outgrow the budget (at a
  campaign's start, every agent's first call is small). Then the newest residents not in flight
  are demoted, last in first out, until the rest fit: a demoted agent's waiting call goes to the
  front of the newcomers' queue.
- **The shared prefix.** With `shared_tokens` S known (the system prompt and tools, which the
  server caches once for all agents), each request counts its tokens less S against the token cap
  and the budget. A request releases what it took, so S can be learned during a run.

So the working set's contexts stay in the cache between their calls, newcomers wait for room as
they waited before, and the caps keep the server below the point where it preempts. The agents
outside wait longer; the time to solution is the work over a higher rate.

The gate learns whose call it is from `calling(agent)`, a context variable the fleet sets around
each call: Flowgentic's `Admission` hands a gate the request's tokens only.
"""

from __future__ import annotations

import asyncio
import contextlib
import time
from collections import OrderedDict, deque
from collections.abc import Callable, Iterator
from contextvars import ContextVar
from dataclasses import dataclass

from flowgentic.fleet import ReplicaLoad


@dataclass(slots=True)
class Call:
    """The call being admitted: its agent, and what the gate decided (for the call's record)."""

    agent: str | None
    resident: bool = False  # admitted as a resident's call
    taken: int = 0  # tokens it took


_CALL: ContextVar[Call | None] = ContextVar("rascal_fleet_call", default=None)


@contextlib.contextmanager
def calling(agent: str | None) -> Iterator[Call]:
    """Around one model call: the gate reads whose it is."""
    call = Call(agent)
    token = _CALL.set(call)
    try:
        yield call
    finally:
        _CALL.reset(token)


def current_call() -> Call | None:
    return _CALL.get()


class _Resident:
    __slots__ = ("done", "entry", "flying", "last", "seq", "size")

    def __init__(self, size: int, now: float, seq: int) -> None:
        self.size = size
        self.last = now
        self.seq = seq  # order of admission into the working set
        self.flying = 0  # calls in flight
        self.entry: tuple | None = None  # its call waiting in the residents' queue
        self.done = False  # the agent ended: drop when no call is left

    @property
    def busy(self) -> bool:
        return bool(self.flying) or self.entry is not None


class CacheGate:
    """One replica's gate; see the module's docstring. Also a Flowgentic gate: `acquire`,
    `release`, `load`, `stats`."""

    def __init__(
        self,
        tokens: int | None,
        requests: int,
        resident_tokens: int,
        keep_s: float,
        shared_tokens: int = 0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if (tokens is not None and tokens < 1) or requests < 1 or resident_tokens < 1:
            raise ValueError("the admission caps and the resident budget must be at least 1")
        if keep_s < 0:
            raise ValueError("keep_s must be 0 or more")
        self.cap_tokens = tokens
        self.cap_requests = requests
        self.resident_budget = resident_tokens
        self.keep_s = keep_s
        self.shared_tokens = shared_tokens
        self.clock = clock
        self.tokens = 0
        self.requests = 0
        self._hot: deque[tuple[int, asyncio.Future, Call | None]] = deque()  # residents' calls
        self._new: deque[tuple[int, asyncio.Future, Call | None]] = deque()  # the others'
        self._res: OrderedDict[str, _Resident] = OrderedDict()  # least recently active first
        self.res_tokens = 0
        self._seq = 0
        self._timer: asyncio.TimerHandle | None = None
        # counters
        self.admitted = 0
        self.admitted_resident = 0
        self.admitted_new = 0
        self.queued = 0
        self.tokens_max = 0
        self.requests_max = 0
        self.residents_max = 0
        self.res_tokens_max = 0
        self.dropped_away = 0
        self.dropped_done = 0
        self.demoted = 0
        self.blocked_s = 0.0  # some call waited
        self.held_s = 0.0  # a newcomer waited for room in the budget
        self._blocked_since: float | None = None
        self._held_since: float | None = None

    # --- sizes and caps ---

    def _own(self, n: int) -> int:
        return max(n - self.shared_tokens, 1) if self.shared_tokens else n

    def _fits(self, n: int) -> bool:
        if self.requests == 0:
            return True
        if self.requests >= self.cap_requests:
            return False
        return self.cap_tokens is None or self.tokens + n <= self.cap_tokens

    def _take(self, n: int, call: Call | None) -> None:
        self.tokens += n
        self.requests += 1
        self.admitted += 1
        self.tokens_max = max(self.tokens_max, self.tokens)
        self.requests_max = max(self.requests_max, self.requests)
        if call is not None:
            call.taken = n

    def _resize(self, r: _Resident, n: int) -> None:
        self.res_tokens += n - r.size
        r.size = n
        self.res_tokens_max = max(self.res_tokens_max, self.res_tokens)

    def _drop(self, agent: str) -> _Resident:
        r = self._res.pop(agent)
        self.res_tokens -= r.size
        return r

    def _shrink(self) -> None:
        """Demote the newest residents not in flight while the residents outgrow the budget."""
        while self.res_tokens > self.resident_budget:
            idle = [(r.seq, a) for a, r in self._res.items() if not r.flying]
            if not idle:
                return
            r = self._drop(max(idle)[1])
            self.demoted += 1
            if r.entry is not None:  # its waiting call goes first among the newcomers
                with contextlib.suppress(ValueError):
                    self._hot.remove(r.entry)
                    self._new.appendleft(r.entry)

    def _room(self, n: int, now: float) -> bool:
        """Whether a newcomer of `n` tokens fits the budget, after dropping residents that left."""
        if self.res_tokens + n <= self.resident_budget or not self._res:
            return True
        for agent in [a for a, r in self._res.items() if not r.busy and now - r.last >= self.keep_s]:
            self._drop(agent)
            self.dropped_away += 1
            if self.res_tokens + n <= self.resident_budget:
                return True
        return not self._res

    def _next_leave(self) -> float | None:
        """When the first resident that is away will have been away `keep_s`."""
        times = [r.last for r in self._res.values() if not r.busy]
        return min(times) + self.keep_s if times else None

    # --- the gate ---

    async def acquire(self, n: int) -> None:
        """Wait until a request of `n` tokens is admitted."""
        call = _CALL.get()
        agent = call.agent if call is not None else None
        own = self._own(n)
        r = self._res.get(agent) if agent is not None else None
        now = self.clock()
        if r is not None:
            self._res.move_to_end(agent)
            self._resize(r, own)
            self._shrink()  # its context grew: it may be demoted itself
            r = self._res.get(agent)
        if r is not None:
            if not self._hot and self._fits(own):
                self._admit(own, call, resident=True)
                return
            queue = self._hot
        else:
            if not self._hot and not self._new and self._fits(own) and self._room(own, now):
                self._admit(own, call, resident=False)
                return
            queue = self._new
        future = asyncio.get_running_loop().create_future()
        if self._blocked_since is None:
            self._blocked_since = now
        entry = (own, future, call)
        queue.append(entry)
        if r is not None:
            r.entry = entry
        self.queued += 1
        self._wake()  # a newcomer held by the budget sets the timer for the next resident to leave
        try:
            await future
        except asyncio.CancelledError:
            if future.done() and not future.cancelled():
                self.release(n)  # admitted, then cancelled before it ran
            else:
                for q in (self._hot, self._new):  # a demotion may have moved it
                    with contextlib.suppress(ValueError):
                        q.remove(entry)
                r = self._res.get(agent) if agent is not None else None
                if r is not None and r.entry is entry:
                    r.entry = None
                self._wake()
            raise

    def _admit(self, own: int, call: Call | None, resident: bool) -> None:
        self._take(own, call)
        agent = call.agent if call is not None else None
        if resident:
            self.admitted_resident += 1
            if call is not None:
                call.resident = True
            r = self._res.get(agent)
            if r is not None:
                r.entry = None
                r.flying += 1
            return
        self.admitted_new += 1
        if agent is not None:
            if agent in self._res:  # not expected: an agent makes one call at a time
                self._drop(agent)
            self._seq += 1
            r = self._res[agent] = _Resident(0, self.clock(), self._seq)
            r.flying = 1
            self._resize(r, own)
            self.residents_max = max(self.residents_max, len(self._res))

    def release(self, n: int) -> None:
        """Release an admitted request of `n` tokens."""
        call = _CALL.get()
        taken = call.taken if call is not None and call.taken else self._own(n)
        self.tokens -= taken
        self.requests -= 1
        if call is not None and call.agent is not None:
            r = self._res.get(call.agent)
            if r is not None and r.flying:
                r.flying -= 1
                r.last = self.clock()
                self._res.move_to_end(call.agent)
                if r.done and not r.busy:
                    self._drop(call.agent)
                    self.dropped_done += 1
        self._wake()

    def forget(self, agent: str) -> None:
        """The agent ended: its place goes to others once its last call is done."""
        r = self._res.get(agent)
        if r is None:
            return
        if r.busy:
            r.done = True
            return
        self._drop(agent)
        self.dropped_done += 1
        self._wake()

    def _wake(self) -> None:
        now = self.clock()
        while self._hot and self._fits(self._hot[0][0]):
            own, future, call = self._hot.popleft()
            if not future.done():
                self._admit(own, call, resident=True)
                future.set_result(None)
        held = False
        if not self._hot:
            while self._new and self._fits(self._new[0][0]):
                own, future, call = self._new[0]
                if future.done():
                    self._new.popleft()
                    continue
                if not self._room(own, now):
                    held = True
                    break
                self._new.popleft()
                self._admit(own, call, resident=False)
                future.set_result(None)
        self._mark(now, held)

    def _mark(self, now: float, held: bool) -> None:
        """Time accounting, and a timer for the next resident to leave when a newcomer is held."""
        if not self._hot and not self._new and self._blocked_since is not None:
            self.blocked_s += now - self._blocked_since
            self._blocked_since = None
        if held and self._held_since is None:
            self._held_since = now
        elif not held and self._held_since is not None:
            self.held_s += now - self._held_since
            self._held_since = None
        if self._timer is not None:
            self._timer.cancel()
            self._timer = None
        if held:
            at = self._next_leave()
            if at is not None:
                loop = asyncio.get_running_loop()
                self._timer = loop.call_later(max(at - now, 0.0) + 0.001, self._wake)

    def load(self) -> ReplicaLoad:
        """Tokens and requests in flight, and requests waiting."""
        return ReplicaLoad(self.tokens, self.requests, len(self._hot) + len(self._new))

    def stats(self) -> dict:
        now = self.clock()
        blocked = self.blocked_s + (now - self._blocked_since if self._blocked_since is not None else 0.0)
        held = self.held_s + (now - self._held_since if self._held_since is not None else 0.0)
        return {
            "policy": "cache",
            "cap_tokens": self.cap_tokens,
            "cap_requests": self.cap_requests,
            "resident_budget_tokens": self.resident_budget,
            "keep_s": self.keep_s,
            "shared_tokens": self.shared_tokens,
            "admitted": self.admitted,
            "admitted_resident": self.admitted_resident,
            "admitted_new": self.admitted_new,
            "queued": self.queued,
            "tokens_in_flight_max": self.tokens_max,
            "requests_in_flight_max": self.requests_max,
            "residents": len(self._res),
            "residents_max": self.residents_max,
            "resident_tokens": self.res_tokens,
            "resident_tokens_max": self.res_tokens_max,
            "dropped_away": self.dropped_away,
            "dropped_done": self.dropped_done,
            "demoted": self.demoted,
            "blocked_s": round(blocked, 3),
            "newcomers_held_s": round(held, 3),
        }


class CacheAdmission:
    """Flowgentic's `Admission` for `CacheGate`: caps per replica across all agent processes (each
    process gets `share`), and the gates it made, so the shared prefix can be set once learned."""

    counts_tokens = True

    def __init__(
        self,
        tokens: int | None,
        requests: int,
        resident_tokens: int,
        keep_s: float = 30.0,
        shared_tokens: int = 0,
    ) -> None:
        self.tokens = tokens
        self.requests = requests
        self.resident_tokens = resident_tokens
        self.keep_s = keep_s
        self.shared_tokens = shared_tokens
        self.gates: list[CacheGate] = []

    def gate(self, share: float) -> CacheGate:
        def part(cap: int) -> int:
            return max(1, int(cap * share))

        g = CacheGate(
            part(self.tokens) if self.tokens else None,
            part(self.requests),
            part(self.resident_tokens),
            self.keep_s,
            self.shared_tokens,
        )
        self.gates.append(g)
        return g

    def set_shared(self, tokens: int) -> None:
        self.shared_tokens = tokens
        for g in self.gates:
            g.shared_tokens = tokens

    def forget(self, agent: str) -> None:
        for g in self.gates:
            g.forget(agent)
