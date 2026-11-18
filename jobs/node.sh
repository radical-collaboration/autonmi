#!/bin/bash
# The model servers and a campaign in one job, which holds the GPUs and the cores together: for
# machines that give cores with GPUs, and wherever a separate GPU job and CPU job would start apart
# (the GPU job then idles until the campaign gets its cores). Submit with
# `jobs/submit node RUN_DIR FLEET_DIR [sbatch options] -- [rascal-launch options]`.
#
# jobs/model.sh runs in the background, with one vLLM server per GPU of the job, and the campaign
# runs under Dragon on the same node (jobs/campaign.sh). When the campaign ends, the servers stop.
set -u
run=${1:?run directory}
fleet=${2:?fleet directory}
shift 2
mkdir -p "$run" "$fleet"
echo "node job $SLURM_JOB_ID on $(hostname -s), $(date -Is), $(nproc) CPUs"
bash "$RASCAL_REPO/jobs/model.sh" "$fleet" >> "$fleet/model-$SLURM_JOB_ID.out" 2>&1 &
model=$!
bash "$RASCAL_REPO/jobs/campaign.sh" "$run" "$fleet" "$@"
status=$?
echo "campaign exited $status at $(date -Is); stopping the model servers"
touch "$fleet/stop"
wait $model
exit $status
