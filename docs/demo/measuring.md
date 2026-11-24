# Measuring a run

The demo measures where a campaign's time goes, what the model servers sustain, and how many GPUs and
cores a setting needs. These tools are the demo's; the framework's run report is in
[Telemetry and checks](../concepts/telemetry.md).

## The characterization

Every `summary.json` of `autonmi-launch` has a `characterization` section:

- time to solution and its lower bounds: simulation core-seconds over workers, model calls over the
  fleet's rate (give it with `--replica-rate`, calls/s per replica), the longest agent's own
  simulations;
- throughput over time: agents finished, model calls, simulations per second;
- each agent's time split into model queue, model service, tool queue, tool run and host, with the
  collector's pauses;
- the model servers' counters over time (requests running and waiting, KV cache, prompt, computed and
  generated tokens, prefix hits), sampled from vLLM's `/metrics`;
- the admission gates over time;
- the prefix cache per call: how often an agent's context was still cached after a simulation and after
  a quick tool, what an evicted context cost, and how many agents' contexts a replica holds;
- what ran out first.

## Rates and sizing

How many GPUs a setting needs depends on what one GPU sustains for its calls: their context lengths,
reply lengths and thinking. Three steps measure that and size a run:

1. `autonmi-launch --keep-conversations k` writes the conversations of agents 0 to k-1 to the run's
   `raw/` directory.
2. The rate probe replays them against one model server at N requests in flight, with the run's tools
   and a thinking budget on the decision calls, and reports calls/s and generated tokens/s over a
   steady-state window, with tokens per call, prefix-cache hits, latencies and the server's counters:

    ```bash
    python -m autonmi.demo.launch.rate --run RUN --endpoints-file FLEET/endpoints --api-key-file FLEET/api-key \
        --ns 64,128 --modes cached,evicted --think-budgets 0,256
    ```

    `cached` walks each conversation call by call, so the N agents' contexts can stay in the prefix
    cache; `evicted` takes many conversations in first-come first-served order, so every call recomputes
    its context, as in a campaign where thousands of agents wait.

3. `python -m autonmi.demo.launch.size sizing.json` gives, for A agents and target times, the GPUs
   (model calls over T times a replica's rate, times its GPUs) and the cores (simulation core-seconds
   over T), from settings measured by campaigns and rates measured by the probe or by campaigns. A new
   machine's rates drop in as new entries.

These need a model server and a campaign's kept conversations; they were not run for this page.

## Reference lookups at scale

Every agent's first tool call is a reference lookup, so a campaign's start sends one per agent within a
minute or two: 100,000 for 100,000 agents. They go from the agent processes to tool-service processes,
and from those, over MCP, to the reference-data servers:

- `--toolservices S`: agent process `i` sends its lookups to service `i mod S`;
- `--mcp-servers N`: each service's supervised pool has `--mcp-clients` clients (at least one per
  server), which take the servers in turn, `--mcp-per-client` calls in flight on each;
- the summary's `toolservice.lookups` records when the first lookup was asked and the last answered,
  each lookup's time at its service, the peak rate, and lookups asked and answered over time.

The lookup benchmark hands a burst of lookups to the services at once, for each count of servers and
services it is given; `--spin` adds processes that spin a CPU each, as busy workers:

```bash
python -m autonmi.demo.toolservice.bench --servers 1 --services 1 2 --calls 2000
```

What they got through on AMD EPYC 9745 (Zen 5c) cores: 20,000 lookups in a 48-CPU job on an otherwise
idle node, and 100,000 in a 104-CPU job beside 80 processes that spin a CPU each, as a 100,000-agent
run's simulation workers do:

| MCP servers | Tool services | Idle node: lookups/s | 80 busy processes: lookups/s | 100,000 at once, 80 busy: last answered (s) | Timed out (120 s) |
|---|---|---|---|---|---|
| 1 | 1 | 1,233 | 792 | 123 | 2,821 |
| 1 | 2 | 2,313 | 1,514 | 66 | 0 |
| 1 | 4 | 2,997 | 1,907 | 52 | 0 |
| 1 | 8 | 3,113 | 2,024 | 49 | 0 |
| 2 | 1 | 1,319 | 856 | 117 | 0 |
| 2 | 2 | 2,443 | 1,574 | 64 | 0 |
| 2 | 4 | 4,638 | 2,680 | 37 | 0 |
| 2 | 8 | 4,928 | 2,755 | 36 | 0 |
| 4 | 1 | 1,319 | 863 | 116 | 0 |
| 4 | 2 | 2,546 | 1,657 | 60 | 0 |
| 4 | 4 | 4,434 | 2,592 | 39 | 0 |
| 4 | 8 | 8,092 | 4,790 | 21 | 0 |

- **A tool service is the first limit.** Its MCP clients spend about three times the server's CPU per
  lookup (0.8 ms against 0.25 ms on an idle core), so one service gets through about 1,300 lookups/s on
  an idle node and 600 to 850/s on a busy one, whatever the number of servers. With one service,
  100,000 lookups at once take 116 s or more, at or past the tool service's 120 s timeout.
- **A server saturates at about 3,000 lookups/s idle, and at 1,200 to 2,000/s on a busy node**, so more
  services need more servers: 8 services got 2,000/s from one server, 2,750/s from two and 4,800/s
  from four.
- **The defaults are 4 servers and 8 services**, at most one service per agent process: on the busy
  node they answered 100,000 lookups at once in 21 s. The extra processes are idle once the start is
  over: the lookups cost about 1 ms of CPU each in all.
- **A 100,000-agent campaign with the defaults** (stub model, 20 agent processes, 80 workers in 104
  CPUs) verified 100,000 of 100,000 agents: the lookups arrived at up to 1,200/s over the first two
  minutes, and each took at most 1.2 s at its service (0.12 s at the median); all were answered 149 s
  after the start. With one server and one service, 12,457 had timed out.

On a 14-core laptop, the command above got through 1,323 and 2,104 lookups/s.
