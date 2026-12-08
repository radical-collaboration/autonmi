# Calls between agents

!!! warning "Experimental"
    Calls are opt-in and outside the stability promise of AUTONMI's releases: their interface
    (`autonmi.calls`) may change in any release. A run that does not ask for them runs as before.

With `CampaignConfig.calls` set, a campaign's agents can call each other: an agent sends another agent
of the same campaign a message, and waits for its reply. Calls go over
[a2a-hpc](https://github.com/radical-collaboration/a2a-hpc), an A2A transport for HPC.

Calls are short and go one level deep: the caller waits in memory, holding its slot among the
population's live agents, and a called run cannot call in turn.

## Install a2a-hpc

a2a-hpc is not on PyPI, and AUTONMI does not depend on it: install it where calls are on. From a clone
of AUTONMI, with access to a2a-hpc's repository:

```bash
uv pip install -r requirements-calls.txt
```

`requirements-calls.txt` pins the a2a-hpc commit AUTONMI is tested with. AUTONMI imports a2a-hpc only
when calls are on, from its stable API, `a2a_hpc.api`, and checks its version then. The tests of calls
(`tests/test_calls.py`) skip without it.

## Turn calls on

```python
from autonmi import Calls, CampaignConfig

config = CampaignConfig(run_dir="runs/calls", populations=4, calls=Calls())
```

The definition then needs one more member, and may have a second:

- **`can_be_called(agent_id) -> bool`**, required: which ids other agents may call. It gives the same
  answer for an id every time, in every process (C28). The caller asks it before sending, so a call to
  an id it refuses is refused at once, with no round trip.
- **`called_input(agent_id, message)`**, optional: a called run's first input. Without it, the message.

`Calls`' settings are in [Settings](../reference/settings.md#calls).

## Make a call

A **tool-calling agent** gets a tool from its population: `pop.call_tool()` returns an inline tool,
`call_agent(agent_id, message)`, that waits for the reply and returns its text, or a sentence that says
why there is none (`calling a7: failed: no reply before the deadline`). Put it in the agent's tools:

```python
def build(self, pop):
    return ToolAgent(system_prompt=..., tools=[pop.call_tool(), report])
```

`call_tool(name, description, deadline_s)` changes the tool's name, its description as the model sees
it, and its calls' deadline. The call's message id is the caller's id and the model's tool call id.

A **scripted agent** returns the action `Call(agent_id, message)`, with an optional `call_id` and
`deadline_s`. Its next event is a `CallReply`: `outcome` (`"reply"`, `"failed"` or `"refused"`),
`text` (the reply) and `why`. A call that fails never fails the agent: the agent reads why, and goes on.

With calls off, `pop.call_tool()` raises, and an agent that returns `Call` fails.

## Answer a call

A call runs as a fresh run of the population's agent, under its own id: `<agent id>@<32 hex digits>`.
`autonmi.calls.called(run_id)` returns the id that was called, or None for one of the population's
own agents. The stub, the agent's tools and its callbacks but `on_done` serve called runs too (C29):

- the stub answers a called run like any run, from the agent and its messages;
- `on_call`, `on_task`, and a scripted agent's `lookup`, `remember` and `report` see the run's id;
- `on_done` and `rows(pop)` see only the agents of `agents()`.

The reply is the run's output, as text: a `ToolAgent`'s structured answer as JSON, or else its last
message's content; a scripted agent's `Done` output, as text when it is not a string. A run that ends
otherwise than done answers with a failure.

## How a run goes

Each population both makes calls and answers them:

- **Two hosts.** The population's agents run on their host as before, at most `max_live` at once.
  Called runs run on a second host, the serving host, with `Calls.serving` slots, behind an a2a-hpc
  endpoint in the population's process. A called run never waits behind the population's agents, and
  takes none of `max_live`'s slots (C30).
  With one host, agents waiting on their calls held every slot, and the runs that would answer them
  queued behind them, in every population at once. In a prototype under Dragon, with 4 populations of
  300 agents, `max_live` 100 and one call each, one host answered 18 of 1,200 calls on one node and 38
  on two; two hosts answered all 1,200, in under 10 s.
- **One client per population** makes its agents' calls. a2a-hpc's hash of the called id names the
  population that answers it; the agents' own split stays AUTONMI's, in `agents()` order.
- **The campaign meets its populations through the store.** Each population puts its endpoint under
  `calls/ready/p<index>`. Once all are in, the campaign puts the table of endpoints under `calls/table`.
  Each population puts `calls/done/p<index>` when its agents have ended, and answers calls until the
  campaign puts `calls/stop`, once every population is done (C33). The store's `calls/` keys are
  AUTONMI's (C11).
- **Stopping.** A population closes its client, stops its endpoint, which cancels the calls still
  running, then stops its serving host.
- **Failure.** All or none, as without calls: a population that fails cancels the others, so none waits
  on it. A population that puts no endpoint within `Calls.ready_timeout_s` fails the run the same way.
- **Security.** TLS and a token minted for the run are on by default. The campaign mints them once into
  `RUN/calls/sec`, and deletes them once the populations have ended, whatever happened.

## How a call ends

Every call ends in one of three outcomes, recorded on the caller's side (C31):

| Outcome | When |
|---|---|
| `reply` | the called run ended done |
| `failed` | the called run failed or was cancelled; no reply before the deadline (the run is cancelled then); the endpoint was lost; the caller was cancelled; any other error |
| `refused` | the run never started: `can_be_called` refused the id; the endpoint stayed busy until the deadline; or the caller is itself a called run (C34) |

**Busy.** Once `Calls.max_waiting` called runs wait for a slot in a population, its endpoint refuses
new calls as busy, and the callers' clients send them again after a backoff, until their deadlines.

**Deadlines.** A call's deadline is `Calls.deadline_s` (60 s), or the one its tool or action gives.
A call that reaches its endpoint after its deadline never starts a run.

## Records and checks

| File | What it holds |
|---|---|
| `app/calls-p<index>.jsonl` | one row per called run the population answered: `run_id`, `agent_id` (the id called), `message_id`, `task_id`, and AUTONMI's fields (C32) |
| `populations/p<index>/calls-made.jsonl` | one record per call its agents made: `caller`, `callee`, `message_id` (`<caller>#<call id>`, which joins a call to the run that answered it), `endpoint` (the population it was sent to), `task_id`, `t_sent`, `t_end`, `outcome` and `why` |
| `populations/p<index>/population.json` | its `calls` section: the endpoint, what it served, its serving host's outcomes, the endpoint's summary, the client's counters, the calls made, and when each step was taken |
| `app/calls.json` | the campaign's coordinator: the endpoints, when the table and the stop were put, and when each population's agents ended |

Every agent's row gets `calls_answered`, `calls_failed` and `calls_refused`, which an application's
rows must not set (C16).

The campaign adds three checks to the run's (`autonmi.calls.checks`):

- `every_call_ended`: every call made has a record with one of the three outcomes, and each population
  wrote as many records as calls its agents started;
- `calls_made_match_calls_served`: every reply matches a called run that ended done, by message id;
  every called run matches a call made, and ran in the population the call was sent to;
- `every_called_run_has_a_row`: each population wrote one row per run its endpoint started, and the
  rows' statuses are its serving host's outcomes.

The run's checks of model calls and tasks count the called runs' rows with the agents'.

The [conformance kit](../guides/write-an-application.md#calls) runs a definition with `can_be_called`
with calls on, and checks C28 to C33.

## Not yet

- Long calls, which a caller would wait for suspended, out of memory, and calls more than one level
  deep.
- A typed error from a2a-hpc for a call to an id no endpoint serves: AUTONMI's caller asks
  `can_be_called` first instead.
- a2a-hpc on PyPI.
