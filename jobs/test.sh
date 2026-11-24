#!/bin/bash
# The end-to-end test under Dragon, with the stub model: M1 step 1. Submit with `jobs/submit test`.
set -u
# shellcheck source=/dev/null
source "$AUTONMI_REPO/jobs/env.sh"
dragon_guard
echo "test job $SLURM_JOB_ID on $(hostname -s), $(date -Is), commit $AUTONMI_COMMIT, $(nproc) CPUs"
started=$(mktemp); touch "$started"
cd "$AUTONMI_REPO"
AUTONMI_DRAGON_TEST=1 dragon -s jobs/pytest_dragon.py -v -m dragon -p no:cacheprovider tests/test_end_to_end.py
status=$?
echo "pytest under dragon exited $status at $(date -Is)"
shm_cleanup "$started"
rm -f "$started"
exit $status
