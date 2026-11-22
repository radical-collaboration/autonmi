#!/bin/bash
# A campaign under one Dragon runtime on one node. The model servers come from the model job,
# through FLEET_DIR's `endpoints` and `api-key`; its `gpu.csv` gives the GPU's use. Arguments after
# FLEET_DIR go to rascal-launch (add `--stop-file FLEET_DIR/stop` to end the model job afterwards).
# Submit with `jobs/submit campaign RUN_DIR FLEET_DIR [sbatch options] -- [rascal-launch options]`.
# With RASCAL_LIVE=LIVE_DIR (a live dashboard's job, `jobs/submit live`), it streams there with
# --otlp, and points the dashboard's Prometheus at FLEET_DIR's servers, again if they move.
set -u
run=${1:?run directory}
fleet=${2:?fleet directory}
shift 2
# shellcheck source=/dev/null
source "$RASCAL_REPO/jobs/env.sh"
dragon_guard
echo "campaign job $SLURM_JOB_ID on $(hostname -s), $(date -Is), commit $RASCAL_COMMIT, $(nproc) CPUs"
started=$(mktemp); touch "$started"
live=()
if [ -n "${RASCAL_LIVE:-}" ]; then
	for _ in $(seq 60); do [ -s "$RASCAL_LIVE/agents.env" ] && break; sleep 10; done
	# shellcheck source=/dev/null
	source "$RASCAL_LIVE/agents.env" || { echo "no live dashboard in $RASCAL_LIVE"; exit 1; }
	live=(--otlp)
	( # the dashboard scrapes the fleet's servers, once they are up and whenever their ports change
		last=
		while sleep 10; do
			now=$(cat "$fleet/endpoints" 2> /dev/null) || continue
			[ -n "$now" ] && [ "$now" != "$last" ] || continue
			AUTONMI_LIVE_STATE=$RASCAL_LIVE "$RASCAL_REPO/live/stack.sh" scrape "$fleet" && last=$now
		done
	) &
	scraper=$!
fi
dragon -s "$RASCAL_REPO/jobs/rascal_launch.py" --runtime dragon --runs-dir "$(dirname "$run")" --run-id "$(basename "$run")" \
	--endpoints-file "$fleet/endpoints" --api-key-file "$fleet/api-key" --gpu-log "$fleet/gpu.csv" "${live[@]}" "$@"
status=$?
[ -n "${scraper:-}" ] && kill "$scraper" 2> /dev/null
echo "dragon exited $status at $(date -Is)"
shm_cleanup "$started"
rm -f "$started"
# `dragon` can exit 0 when its head process failed: the summary decides.
python -c "import json, sys; sys.exit(0 if json.load(open('$run/summary.json'))['ok'] else 1)" 2>/dev/null
