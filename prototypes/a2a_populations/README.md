# PROTOTYPE: a2a-hpc inside AUTONMI's populations

Throwaway code on a throwaway branch. Never merge it. It answers one question: can an a2a-hpc endpoint
and client run inside AUTONMI's population processes, under Dragon, so that a campaign's agents call
each other and answer calls?

## What it changes

- `src/autonmi/_a2a_proto.py`: the population side, `serve_and_run`, and the campaign side, `prepare`.
- `src/autonmi/population.py`: `PopulationConfig.a2a`; with it the host is a server
  (`_a2a_proto.serve_and_run`) instead of a batch (`host.run`); runs that answered calls are kept out of
  the rows and the outcomes.
- `src/autonmi/campaign.py`: with `a2a`, `run()` calls `_a2a_proto.prepare` before the populations start.
- `prototypes/a2a_populations/a2a_toy.py`: a tool-calling application with a stub model, whose agents
  call agents of other populations through a2a-hpc's `call_agent_tool`.
- `prototypes/a2a_populations/run.py`: the driver; it writes `RUN/report.json`.

It needs a2a-hpc at `01a0abf` (its `flowgentic-incoming` branch) and Flowgentic 0.7.0 in the
environment.

## Run it

```bash
python prototypes/a2a_populations/run.py --run-dir /tmp/a2a-run --agents 16 --populations 2
python -m dragon -s prototypes/a2a_populations/run.py --runtime dragon --run-dir RUN --agents 64 --populations 4
```

`--a2a table|hash|off`, `--calls K`, `--callers SHARE`, `--quiet P...`, `--shift S`, `--delay-s S`,
`--no-tls`, `--no-linger`, `--serve-slots N` and `--deadline-s S`: see `run.py --help`.
