#!/bin/bash
# A campaign under one Dragon runtime, on the job's node or nodes. The model servers come from the
# model job, through FLEET_DIR's `endpoints` and `api-key`; its `gpu.csv` gives the GPU's use.
# Arguments after FLEET_DIR go to autonmi-launch (add `--stop-file FLEET_DIR/stop` to end the model job
# afterwards). Submit with `jobs/submit campaign RUN_DIR FLEET_DIR [sbatch options] -- [autonmi-launch options]`.
#
# One node runs `dragon -s`. Several nodes (`-N` with `--exclusive --ntasks-per-node=1` among the
# sbatch options) run `dragon` with AUTONMI_DRAGON_ARGS from jobs/local.env, a bash array with the
# cluster's transport and network, for example (-t tcp --network-prefix '<regex of the interfaces>').
set -u
run=${1:?run directory}
fleet=${2:?fleet directory}
shift 2
# shellcheck source=/dev/null
source "$AUTONMI_REPO/jobs/env.sh"
dragon_guard
nodes=${SLURM_JOB_NUM_NODES:-1}
if [ "$nodes" -gt 1 ]; then
	dragon_args=(${AUTONMI_DRAGON_ARGS[@]+"${AUTONMI_DRAGON_ARGS[@]}"})
else
	dragon_args=(-s)
fi
echo "campaign job $SLURM_JOB_ID on $nodes node(s) ($(hostname -s) first), $(date -Is), commit $AUTONMI_COMMIT, $(nproc) CPUs per node"
echo "dragon ${dragon_args[*]}"
mkdir -p "$run"
started=$run/.campaign-started # on the shared file system, so every node's cleanup can read it
touch "$started"
dragon "${dragon_args[@]}" "$AUTONMI_REPO/jobs/autonmi_launch.py" --runtime dragon --runs-dir "$(dirname "$run")" \
	--run-id "$(basename "$run")" --endpoints-file "$fleet/endpoints" --api-key-file "$fleet/api-key" \
	--gpu-log "$fleet/gpu.csv" "$@"
status=$?
echo "dragon exited $status at $(date -Is)"
if [ "$nodes" -gt 1 ]; then
	srun -N "$nodes" --ntasks-per-node=1 bash -c 'source "$AUTONMI_REPO/jobs/env.sh"; shm_cleanup "$1"' _ "$started"
else
	shm_cleanup "$started"
fi
rm -f "$started"
# `dragon` can exit 0 when its head process failed: the summary decides.
python -c "import json, sys; sys.exit(0 if json.load(open('$run/summary.json'))['ok'] else 1)" 2>/dev/null
