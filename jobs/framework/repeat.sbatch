#!/bin/bash
# MTU-188: the framework's Dragon smoke K times in one job, to catch an intermittent hang at the end
# (job 34312). Each run under its own `dragon -s`, killed after 150 s; stacks dumped from 40 s on.
#SBATCH -J rascal-julia-dragon
#SBATCH -d singleton
#SBATCH -A stride
#SBATCH -p cpu
#SBATCH -w julia
#SBATCH -c 16
#SBATCH --mem=32G
#SBATCH -t 00:30:00
#SBATCH -o /home/%u/rascal-demo/mtu188/dragon/logs/%x-%j.out
set -u
source $HOME/rascal-demo/mtu188/dragon/env.sh
dragon_guard
export AUTONMI_STACKS=40
R=$HOME/rascal-demo/runs/mtu188/repeat-$SLURM_JOB_ID
mkdir -p "$R"
echo "repeat job $SLURM_JOB_ID on $(hostname -s), $(date -Is), code $(cat $FW_CODE/.git-commit)"
for k in $(seq 1 ${K:-5}); do
	since=$(mktemp); touch "$since"
	t0=$(date +%s)
	timeout -s KILL 150 $PY -m dragon -s $FW_CODE/examples/screening/miniapp.py --runtime dragon --run-dir "$R/run-$k" \
		--agents 200 --populations 2 --workers 8 --sim-median 0.05 --no-burn --stagger-interval 0.01 > "$R/run-$k.out" 2>&1
	rc=$?
	echo "run $k exited $rc after $(( $(date +%s) - t0 )) s: $(grep -h '^\[screening\] assembled' "$R/run-$k.out" | cut -c1-120)"
	pkill -KILL -u "$USER" -f "dragon" 2>/dev/null; sleep 3
	find /dev/shm -maxdepth 1 -user "$USER" -newer "$since" -delete 2>/dev/null
	rm -f "$since"
done
echo "done $(date -Is)"
