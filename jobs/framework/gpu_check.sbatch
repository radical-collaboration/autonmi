#!/bin/bash
# MTU-188: a short check of the framework's vLLM path before the comparison: one Qwen3-8B server on
# one GPU, the framework under Dragon with 100 agents (fast simulations), every check, then stop.
#SBATCH -J rascal-haskell-dragon
#SBATCH -d singleton
#SBATCH -A stride
#SBATCH -p gpu
#SBATCH -w haskell
#SBATCH --gres=gpu:rtx6000ada:1
#SBATCH -c 16
#SBATCH --mem=64G
#SBATCH -t 00:30:00
#SBATCH -o /home/%u/rascal-demo/mtu188/dragon/logs/%x-%j.out
set -u
source $HOME/rascal-demo/mtu188/dragon/env.sh
dragon_guard
source $HOME/rascal-demo/mtu188/dragon/gpu_lib.sh
R=$HOME/rascal-demo/runs/mtu188
F=$R/fleet-check-$SLURM_JOB_ID
RUN=$R/gpu-check-fw-100-$SLURM_JOB_ID
since=$(mktemp); touch "$since"
echo "gpu check job $SLURM_JOB_ID on $(hostname -s), $(date -Is), GPUs $CUDA_VISIBLE_DEVICES"
start_fleet "$F"
if wait_fleet "$F" 900; then
	run_framework "$RUN" --agents 100 --populations 2 --workers 8 --sim-median 0.5 --no-burn \
		--model openai --endpoints-file "$F/endpoints" --api-key-file "$F/api-key"
	status=$?
else
	status=9
fi
stop_fleet "$F"
shm_clean "$since"
rm -f "$since"
echo "check exited $status at $(date -Is)"
exit $status
