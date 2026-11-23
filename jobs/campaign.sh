#!/bin/bash
# A campaign under one Dragon runtime on one node. The model servers come from the model job,
# through FLEET_DIR's `endpoints` and `api-key`; its `gpu.csv` gives the GPU's use. Arguments after
# FLEET_DIR go to rascal-launch (add `--stop-file FLEET_DIR/stop` to end the model job afterwards).
# Submit with `jobs/submit campaign RUN_DIR FLEET_DIR [sbatch options] -- [rascal-launch options]`.
set -u
run=${1:?run directory}
fleet=${2:?fleet directory}
shift 2
# shellcheck source=/dev/null
source "$RASCAL_REPO/jobs/env.sh"
dragon_guard
echo "campaign job $SLURM_JOB_ID on $(hostname -s), $(date -Is), commit $RASCAL_COMMIT, $(nproc) CPUs"
started=$(mktemp); touch "$started"
#dragon -s "$RASCAL_REPO/jobs/rascal_launch.py" --runtime dragon --runs-dir "$(dirname "$run")" --run-id "$(basename "$run")" \
dragon "$RASCAL_REPO/jobs/rascal_launch.py" --runtime dragon --runs-dir "$(dirname "$run")" --run-id "$(basename "$run")" \
	--endpoints-file "$fleet/endpoints" --api-key-file "$fleet/api-key" --gpu-log "$fleet/gpu.csv" "$@"
status=$?
echo "dragon exited $status at $(date -Is)"
shm_cleanup "$started"
rm -f "$started"
# `dragon` can exit 0 when its head process failed: the summary decides.
python -c "import json, sys; sys.exit(0 if json.load(open('$run/summary.json'))['ok'] else 1)" 2>/dev/null
