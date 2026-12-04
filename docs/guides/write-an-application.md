# Write an application

An application is an [agent definition](../concepts/agents.md) and a [mini-app](../concepts/miniapp.md)
that runs it. This guide writes the definition, checks it with the conformance kit, and runs it. Its
worked examples are the kit's two toys, in `autonmi.conformance.toy`: a scripted application and a
tool-calling one, both conforming.

## 1. The definition

Both toys' agents double a few numbers as simulations and report their sum. The scripted toy, `Toy`,
asks the model how many simulations to run and runs them at once; the tool-calling toy, `ToolToy`,
lets the model call an MCP tool, a task tool and an inline tool:

<!-- fmt: off -->
```python
--8<-- "src/autonmi/conformance/toy.py"
```
<!-- fmt: on -->

What to copy from it, with the clauses of [the contract](../concepts/agents.md#the-contract) it keeps:

- **Everything at a module's top level:** the definition's class, its factory, the task function, its
  argument schema and the stub. Under Dragon each population's process receives the definition
  pickled, and imports these by name (C3).
- **`agents()`** yields the same `AgentSpec`s, with unique string ids, in the same order, every time
  (C4).
- **`build(pop)`** only sets up: it declares the task tool (`flowgentic.tools.task_tool`, with
  `suspend` saying which calls suspend their agent) and returns the agent. Per-population state, here
  the results and the completed tasks, lives in `pop.state` (C5).
- **The scripted agent's state** is a plain dict, and only what `step` returns changes it (C8).
- **The stub** is a Flowgentic transport whose reply depends only on the agent
  (`flowgentic.host.current_agent()`) and its messages (C6).
- **`rows(pop)`** gives one row per id in `pop.agent_ids`, finished or not, with `agent_id`,
  `finished`, and here `simulations`, counted from the task records as each task ends, so that an
  agent that fails has its count too; no field AUTONMI adds (C13 to C16).
- **`verify`** returns checks; it does not raise (C17).

A tool-calling application returns a `ToolAgent` from `build` instead, as `ToolToy` does:

- **Its tools** are a list: an MCP tool (`flowgentic.tools.mcp_tool`), answered by the MCP servers that
  `services(run_dir, servers)` starts; task tools, run on the population's engine; and inline
  functions, run in the agent's process.
- **A task reaches the population's store** by its spec: `prepare` adds `pop.store_spec` and a key to
  the task's arguments, and the task opens the store with `autonmi.store.open_store`. Under Dragon the
  task runs in another process, and the store is RaDEX.
- **Its stub** answers from the messages alone, so that a fake model server can serve it too.

## 2. A factory for the kit

The kit imports a factory by its name, `module:function`, a function of a number of agents and a run
directory that returns the definition set up for its stub model. The toy's is `definition(agents,
run_dir)`, at the end of the file above.

## 3. Run the conformance kit

From Python, in a test:

```python
from autonmi.conformance import conform

report = conform("autonmi.conformance.toy:definition", run_dir="runs/kit-toy", stable=("result",))
assert report.ok, report.text()
```

From a shell:

```bash
python -m autonmi.conformance autonmi.conformance.toy:definition --stable result
```

`stable` names row fields that must be the same in every run, beside the kit's own. The kit prints
one line per check, failures first. For the toy:

```text
AUTONMI conformance: autonmi.conformance.toy:definition, 24 agents: ok
ok    static               the factory imports by its name
ok    static               the definition has every member the kit needs
ok    static               agents() gives the same unique ids every time
...
skip  dragon               the run under Dragon
      skipped: no Dragon here
ok    two vs one           each agent's end and result are the same as in one
ok    suspended vs one     each agent's end and result are the same as in one
skip  contract             an agent can resume in another process                                                [C12]
      not checked: not required until a population's agents can resume elsewhere
```

Each step runs in a process of its own that imports the factory by its name, as Dragon's processes do:

| Step | What it does |
|---|---|
| static | the definition's members; `agents()` gives the same unique ids on every call; the definition pickles and unpickles in a spawned process; `build` returns a `ToolAgent` or a `ScriptedAgent`; task functions live at a module's top level; the stub is a transport |
| one | the application as a mini-app, one population, with its stub |
| two | the same in two populations |
| suspended | one population; every task tool made to suspend its agent; at most a quarter of the agents live at once |
| dragon | two populations under Dragon, where Dragon is (`AUTONMI_DRAGON_TEST=1` on a node) |

Each run's directory is then checked: one row per agent with `agent_id` and `finished`; no field
AUTONMI adds set by the application; under the stub, every agent ends done and finished; `simulations`
equal to the agent's completed tasks; each population's engine ran exactly its agents' tasks;
Flowgentic's export complete, its successful calls equal to the rows'; no agent in flight at the end;
the run's `MiniApp` report complete, and Workflow Mini-Apps' offline verifier agreeing; the
application's checks and AUTONMI's; a completed task runs again with the same arguments; nothing of an
ended agent left in the store; and each agent's end and result the same in every run.

A failure says what was found, the clause of [the contract](../concepts/agents.md#the-contract) it
checks, by its number and its text, and who fixes it: the application, the framework, or either. A
definition whose `rows` leaves an agent out, the test suite's `broken_toys:missing_row`, fails first
with (`python -m autonmi.conformance broken_toys:missing_row --agents 8 --runs one`, with `tests/` on
`PYTHONPATH`):

```text
AUTONMI conformance: broken_toys:missing_row, 8 agents: FAIL (4 of 28 checks)
FAIL  one                  one row per agent, in its population's file                                           [C13, application]
      p000 has 7 rows for 8 agents; missing: a7
      C13: `rows(pop)` returns one row per id in `pop.agent_ids`, whatever the agent's end.
...
```

The other three failures follow from it, so they say `either`.

A step that outlasts its time is stopped with every process it started: `--timeout` (600 s) for the
static checks, and 120 s more for each run. `python -m autonmi.conformance --help` lists the options,
such as `--agents` (24) and `--runs`.

The kit does not check real models, scale, resuming in another process, a worker that dies, or several
nodes; nor the rows of agents that fail or are cancelled, since under the stub every agent ends done.

## Calls

An application whose agents call each other ([Calls between agents](../concepts/calls.md)) gives its
definition `can_be_called`. The kit then runs it with calls on, in every run, and adds:

| Step | What it does |
|---|---|
| static | `can_be_called` gives the same answer for every agent, twice, and again in a spawned process from the pickled definition (C28) |
| calls | two populations, at most a quarter of the agents live at once, and two serving slots per population, so that calls wait and endpoints refuse some as busy |

In each run, it checks that every called run ends done under the stub (C29), that each row's call
counts equal the calls' records (C31), that every population answered calls until the campaign's stop
(C33), and the campaign's checks of the calls (C30 to C32). If the stub's agents made no call, it says
so, as a skip. The kit's two calling toys, `calling_definition` (scripted, with `Call`) and
`calling_tool_definition` (tool-calling, with `pop.call_tool()`), conform:

```bash
python -m autonmi.conformance autonmi.conformance.toy:calling_definition --stable result
```

## 4. Run it

A mini-app script that runs the toy is in [The mini-app](../concepts/miniapp.md). For your
application, replace `Toy(agents=100)` with your definition, and add your own tasks to the workflow
after `campaign.run()`.

The tool-calling toy's factory starts its MCP servers, and the kit's runs then use the tool services:

```bash
python -m autonmi.conformance autonmi.conformance.toy:tool_definition --stable result
```

To run any application with the runtime, model-server and telemetry options, give its factory to the
example mini-app: `python examples/miniapp.py --definition my_app.autonmi:conformance_definition`
(see [the command line](../reference/cli.md)).
