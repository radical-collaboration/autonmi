#!/bin/bash
# Stub model servers in place of the model job, without a GPU: `autonmi.demo.workflow.stub_server`, which
# answers vLLM's routes (chat completions, /health, /metrics) with the stub model. It writes FLEET_DIR's
# `endpoints` and `api-key` as the model job does, and ends when FLEET_DIR/stop appears. For trying
# the live dashboard, or a campaign's openai path, on CPUs. Submit with
# `jobs/submit stub-model FLEET_DIR [sbatch options] -- [stub_server options]`; for a campaign whose
# workflow options are not autonmi-launch's defaults, give the stub them: `--campaign-args "--plan-calls 1"`.
set -u
fleet=${1:?fleet directory}
shift
# shellcheck source=/dev/null
source "$AUTONMI_REPO/jobs/env.sh"
echo "stub model job $SLURM_JOB_ID on $(hostname -s), $(date -Is), commit $AUTONMI_COMMIT"
python -m autonmi.demo.workflow.stub_server --fleet "$fleet" --host 0.0.0.0 "$@"
