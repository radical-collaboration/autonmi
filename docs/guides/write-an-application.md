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

What to copy from it:

- **Everything at a module's top level:** the definition's class, its factory, the task function, its
  argument schema and the stub. Under Dragon each population's process receives the definition
  pickled, and imports these by name.
- **`agents()`** yields the same `AgentSpec`s, with unique string ids, in the same order, every time.
- **`build(pop)`** only sets up: it declares the task tool (`flowgentic.tools.task_tool`, with
  `suspend` saying which calls suspend their agent) and returns the agent. Per-population state, here
  the results and the completed tasks, lives in `pop.state`.
- **The stub** is a Flowgentic transport whose reply depends only on the agent
  (`flowgentic.host.current_agent()`) and its messages.
- **`rows(pop)`** gives one row per id in `pop.agent_ids`, finished or not, with `agent_id`,
  `finished`, and here `simulations`, counted from the task records as each task ends.
- **`verify`** returns checks; it does not raise.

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
skip  contract             an agent can resume in another process
      not checked: a should until populations are recovered elsewhere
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
the run's `MiniApp` report complete, and workflow-mini-apps' offline verifier agreeing; the
application's checks and AUTONMI's; a completed task runs again with the same arguments; nothing of an
ended agent left in the store; and each agent's end and result the same in every run.

A failure says what was found, which clause of the contract it checks, and who fixes it: the
application, the framework, or either. A step that outlasts its time is stopped with every process it
started: `--timeout` (600 s) for the static checks, and 120 s more for each run.
`python -m autonmi.conformance --help` lists the options, such as `--agents` (24) and `--runs`.

The kit does not check real models, scale, resuming in another process, a worker that dies, or several
nodes; nor the rows of agents that fail or are cancelled, since under the stub every agent ends done.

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
