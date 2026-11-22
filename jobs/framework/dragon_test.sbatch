#!/bin/bash
# The framework's Dragon test (tests/test_autonmi.py -m dragon) on one node, CPU only. The test starts
# its own `dragon -s` runtime, so pytest itself runs outside Dragon.
#   FW_CODE=<the framework's code> sbatch dragon_test.sbatch
#SBATCH -J rascal-julia-dragon
#SBATCH -d singleton
#SBATCH -A stride
#SBATCH -p cpu
#SBATCH -w julia
#SBATCH -c 16
#SBATCH --mem=32G
#SBATCH -t 00:20:00
#SBATCH -o /home/%u/rascal-demo/mtu188/dragon/logs/%x-%j.out
set -u
source $HOME/rascal-demo/mtu188/dragon/env.sh
dragon_guard
since=$(mktemp); touch "$since"
echo "dragon test job $SLURM_JOB_ID on $(hostname -s), $(date -Is), code $(cat $FW_CODE/.git-commit)"
cd "$FW_CODE"
AUTONMI_DRAGON_TEST=1 timeout 1100 $PY -m pytest -m dragon -q -p no:cacheprovider -rs tests/test_autonmi.py
status=$?
echo "pytest exited $status at $(date -Is)"
if [ -z "$(squeue -u "$USER" -w "$(hostname -s)" -h -o %i | grep -v "^$SLURM_JOB_ID$")" ]; then
  find /dev/shm -maxdepth 1 -user "$USER" -newer "$since" -delete 2>/dev/null
fi
rm -f "$since"
exit $status
