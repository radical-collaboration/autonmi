#!/bin/bash
# The MCP lookup benchmark (`python -m autonmi.demo.toolservice.bench`): lookups per second by MCP server
# count and tool-service process count, on one node, without Dragon. Arguments after RUN_DIR go to
# the benchmark. Submit with `jobs/submit bench RUN_DIR [sbatch options] -- [benchmark options]`.
set -u
run=${1:?run directory}
shift
# shellcheck source=/dev/null
source "$AUTONMI_REPO/jobs/env.sh"
echo "bench job $SLURM_JOB_ID on $(hostname -s), $(date -Is), commit $AUTONMI_COMMIT, $(nproc) CPUs"
python -m autonmi.demo.toolservice.bench --out "$run/bench.jsonl" "$@"
status=$?
echo "bench exited $status at $(date -Is)"
exit $status
