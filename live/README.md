# The live dashboard

A campaign, live: the agents working, waiting and making model requests, model calls per second, the
simulations in flight and the model servers, in Grafana. The repository's README, "The live
dashboard", says how to start it locally and on a cluster, and how it stays private on a shared node.

```bash
live/stack.sh up                  # Grafana's address; log in as admin
live/stack.sh scrape FLEET        # Prometheus scrapes the model servers in FLEET/endpoints
source <(live/stack.sh env)       # then rascal-launch ... --otlp
live/stack.sh down
```

| File | What it is |
| --- | --- |
| `stack.sh` | Starts and stops this user's stack, with Docker or Apptainer; makes and keeps its secrets; points Prometheus at a fleet |
| `compose.yaml` | The services under Docker: the collector, Prometheus, Jaeger, Grafana |
| `collector.yaml` | OTLP in, with a token; metrics to Prometheus, with its password |
| `collector-traces.yaml` | With Docker only: the sampled spans, to Jaeger |
| `prometheus.yaml` | The OTLP receiver's settings, and the scrape of the model servers |
| `grafana/` | The data sources and the dashboards' folders |
| `dashboards/AUTONMI/autonmi.json` | AUTONMI's dashboard, Grafana's home page |

Flowgentic's and RHAPSODY's own dashboards, from Flowgentic's `examples/live-dashboard/dashboards`,
appear beside it with `COMPONENT_DASHBOARDS=<that directory> live/stack.sh up`. On Flowgentic 0.5.1,
which the demo pins, the Flowgentic dashboard's panels on whole calls, tokens and retries stay empty:
those metrics came with 0.6.0.
