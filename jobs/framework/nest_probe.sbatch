#!/bin/bash
# MTU-188: the nesting probe under `dragon -s` on one node (CPU only).
#SBATCH -J rascal-julia-dragon
#SBATCH -d singleton
#SBATCH -A stride
#SBATCH -p cpu
#SBATCH -w julia
#SBATCH -c 16
#SBATCH --mem=32G
#SBATCH -t 00:15:00
#SBATCH -o /home/%u/rascal-demo/mtu188/dragon/logs/%x-%j.out
set -u
source $HOME/rascal-demo/mtu188/dragon/env.sh
dragon_guard
RUN=${RUN:-$HOME/rascal-demo/runs/mtu188/nest-probe-$SLURM_JOB_ID}
echo "nest probe job $SLURM_JOB_ID on $(hostname -s), $(date -Is), $(nproc) CPUs, code $(cat $FW_CODE/.git-commit 2>/dev/null)"
echo "node jobs: $(squeue -w $(hostname -s) -h -o "%u:%C" | tr "\n" " ")"
started=$(date +%s)
timeout 600 $PY -m dragon -s $HOME/rascal-demo/mtu188/dragon/nest_probe.py "$RUN" ${PROBE_ARGS:-2 200 4}
status=$?
echo "probe exited $status at $(date -Is)"
# Dragon's leftovers of this job only, when no other job of ours runs here
if [ -z "$(squeue -u "$USER" -w "$(hostname -s)" -h -o %i | grep -v "^$SLURM_JOB_ID$")" ]; then
  find /dev/shm -maxdepth 1 -user "$USER" -newermt "@$started" -name 'DD*' -delete 2>/dev/null
fi
exit $status
