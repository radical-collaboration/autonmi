#!/bin/bash
# MTU-188: the framework's screening mini-app under `dragon -s` on one node, CPU only (the stub).
#   RUN=<run dir> sbatch [options] framework_dragon.sbatch [miniapp options]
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
RUN=${RUN:?run directory}
mkdir -p "$(dirname "$RUN")"
echo "framework (dragon) job $SLURM_JOB_ID on $(hostname -s), $(date -Is), $(nproc) CPUs, code $(cat $FW_CODE/.git-commit)"
echo "node jobs: $(squeue -w $(hostname -s) -h -o "%u:%C" | tr "\n" " ")"
started=$(date +%s)
/usr/bin/time -v -o "$RUN.time" timeout 1100 $PY -m dragon -s $FW_CODE/examples/screening/miniapp.py --runtime dragon --run-dir "$RUN" "$@"
status=$?
tail -25 "$RUN.time" 2>/dev/null | head -12
echo "exited $status at $(date -Is)"
if [ -z "$(squeue -u "$USER" -w "$(hostname -s)" -h -o %i | grep -v "^$SLURM_JOB_ID$")" ]; then
  find /dev/shm -maxdepth 1 -user "$USER" -newermt "@$started" -name 'DD*' -delete 2>/dev/null
fi
exit $status
