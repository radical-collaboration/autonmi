#!/bin/bash
# MTU-188: the demo and the framework end to end on one node, both GPUs: the demo's 1K setting (M2's
# two-GPU run, AUTONMI main's defaults): 1,000 agents, 2 agent processes or populations of 52
# simulation workers each, Qwen3-8B with one vLLM server per GPU. Each side gets fresh servers.
#   N=1000 sbatch compare.sbatch           (ORDER="framework demo" to run the framework first)
#SBATCH -J rascal-fortran-dragon
#SBATCH -d singleton
#SBATCH -A stride
#SBATCH -p gpu
#SBATCH -w fortran
#SBATCH --gres=gpu:rtx6000bb:2
#SBATCH -c 128
#SBATCH --mem=320G
#SBATCH -t 01:30:00
#SBATCH -o /home/%u/rascal-demo/mtu188/dragon/logs/%x-%j.out
set -u
source $HOME/rascal-demo/mtu188/dragon/env.sh
dragon_guard
source $HOME/rascal-demo/mtu188/dragon/gpu_lib.sh
N=${N:-1000}; P=${P:-2}; W=${W:-52}
R=$HOME/rascal-demo/runs/mtu188
since=$(mktemp); touch "$since"
echo "compare job $SLURM_JOB_ID on $(hostname -s), $(date -Is), $SLURM_CPUS_PER_TASK CPUs, GPUs $CUDA_VISIBLE_DEVICES; N=$N P=$P W=$W"
echo "node jobs: $(squeue -w $(hostname -s) -h -o "%u:%C:%b" | tr "\n" " ")"
status=0
for side in ${ORDER:-demo framework}; do
	F=$R/fleet-$side-$N-$SLURM_JOB_ID
	RUN=$R/e2e-$side-$N-$SLURM_JOB_ID
	start_fleet "$F"
	if ! wait_fleet "$F" 900; then stop_fleet "$F"; status=9; break; fi
	for try in 1 2; do  # fortran's first Dragon start in a job has failed before (MTU-30): one retry
		t0=$(date +%s)
		if [ "$side" = demo ]; then
			run_demo "$RUN" "$F" --agents "$N" --processes "$P" --workers "$W" --model openai; rc=$?
		else
			run_framework "$RUN" --agents "$N" --populations "$P" --workers "$W" \
				--model openai --endpoints-file "$F/endpoints" --api-key-file "$F/api-key"; rc=$?
		fi
		echo "$side try $try exited $rc after $(( $(date +%s) - t0 )) s"
		if [ -s "$RUN/summary.json" ] || [ $(( $(date +%s) - t0 )) -gt 120 ]; then break; fi
		echo "no summary within 120 s: starting Dragon again"; mv "$RUN" "$RUN.failed-start-$try" 2>/dev/null
		mv "$RUN.out" "$RUN.failed-start-$try.out" 2>/dev/null
		sleep 10
	done
	[ "$rc" -ne 0 ] && status=$rc
	stop_fleet "$F"
done
shm_clean "$since"
rm -f "$since"
echo "compare exited $status at $(date -Is)"
exit $status
