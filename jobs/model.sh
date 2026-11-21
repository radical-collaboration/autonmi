#!/bin/bash
# The model fleet's GPU job: one vLLM server (Qwen3-8B, spike part 2's G0 settings) per GPU of the job,
# or with RASCAL_TP=k one server per k GPUs (tensor parallel), for a model larger than one GPU.
# Writes into FLEET_DIR: `endpoints` (one base URL per server, once all are healthy), `api-key`
# (readable by the owner only), `gpu.csv` (the GPUs' use every second) and `vllm-<i>.log`. Ends when
# `FLEET_DIR/stop` appears. Submit with `jobs/submit model FLEET_DIR`; for two GPUs, give `--gres`
# with a count of 2 among the sbatch options.
#
# Outages, which campaigns wait out (rascal-launch `--model-outage`):
# - a server that dies is started again on its own port, up to RASCAL_VLLM_RESTARTS times each
#   (default 3); past that the job ends;
# - a job that is preempted and requeued starts over with the same key, on new ports, appending to
#   its logs; campaigns reread `endpoints` while they wait. `jobs/submit model` makes it requeueable.
#
# The servers report per request how many prompt tokens they found in their prefix cache
# (`--enable-prompt-tokens-details`), which the fleet client records to measure evictions.
#
# The model's settings, from jobs/local.env or the environment, Qwen3-8B's by default:
# RASCAL_MODEL_NAME (the served name, Qwen3-8B) and RASCAL_TOOL_PARSER (hermes).
#
# The reasoning knob: with RASCAL_REASONING set to a reasoning parser (`qwen3` for Qwen3-8B,
# `nemotron_v3` for Nemotron 3), the servers split the model's thinking from its answer and honour a
# per-request thinking budget (`thinking_token_budget`, vLLM 0.19), counted from
# RASCAL_REASONING_START to RASCAL_REASONING_END (`<think>` and `</think>`). Without it they serve as
# before, and requests with a budget fail.
#
# NVIDIA or AMD GPUs: jobs/gpu.sh finds the vendor's tools (nvidia-smi, or amd-smi or rocm-smi with
# vLLM's ROCm build), the job's GPUs and how to give each server its own; RASCAL_GPU_VENDOR (nvidia
# or amd) overrides what it finds. RASCAL_VLLM is the vLLM command, `vllm` by default; for vLLM in a
# container, the command that runs it there, such as `apptainer exec --rocm IMAGE vllm`.
set -u
run=${1:?fleet directory}
# shellcheck source=/dev/null
source "$RASCAL_REPO/jobs/env.sh"
# shellcheck source=/dev/null
source "$RASCAL_REPO/jobs/gpu.sh"
echo "model job $SLURM_JOB_ID on $(hostname -s), $(date -Is), commit $RASCAL_COMMIT, start ${SLURM_RESTART_COUNT:-0}"
echo "GPUs: $RASCAL_GPU_VENDOR${RASCAL_GPU_SMI:+ ($RASCAL_GPU_SMI)}, the job's $(gpu_devices)"
gpu_inventory
IFS=, read -ra gpus <<< "$(gpu_devices)"
# Tensor parallelism: the job's GPUs in groups of RASCAL_TP, one server per group.
tp=${RASCAL_TP:-1}
if [ "$tp" -lt 1 ] || [ $(( ${#gpus[@]} % tp )) -ne 0 ]; then
	echo "RASCAL_TP=$tp does not divide the job's ${#gpus[@]} GPUs"; exit 1
fi
devices=()
for (( g = 0; g < ${#gpus[@]} / tp; g++ )); do
	devices[$g]=$(IFS=,; echo "${gpus[*]:$(( g * tp )):$tp}")
done
parallel=()
[ "$tp" -gt 1 ] && parallel=(--tensor-parallel-size "$tp")
echo "servers: ${#devices[@]}, GPUs per server: $tp (${devices[*]})"
[ -s "$run/api-key" ] || (umask 077 && python -c 'import secrets; print(secrets.token_hex(24))' > "$run/api-key")
VLLM_API_KEY=$(cat "$run/api-key")
export VLLM_API_KEY
rm -f "$run/stop" "$run/endpoints" "$run/endpoints.tmp"
gpu_sampler >> "$run/gpu.csv" &
smi=$!
read -ra vllm <<< "${RASCAL_VLLM:-vllm}" # the vLLM command: the environment's, or one in a container
reasoning=()
if [ -n "${RASCAL_REASONING:-}" ]; then
	reasoning=(--reasoning-parser "$RASCAL_REASONING" --reasoning-config
		"{\"reasoning_start_str\": \"${RASCAL_REASONING_START:-<think>}\", \"reasoning_end_str\": \"${RASCAL_REASONING_END:-</think>}\"}")
	echo "reasoning: ${reasoning[*]}"
fi
pids=()
ports=()
deaths=()
stop_all() {
	for p in "${pids[@]}"; do kill "$p" 2>/dev/null; done
	for p in "${pids[@]}"; do wait "$p" 2>/dev/null; done
	pkill -P $smi 2>/dev/null
	kill $smi 2>/dev/null
}
start_server() { # index
	local i=$1
	echo "=== start $(date -Is), job $SLURM_JOB_ID, start ${SLURM_RESTART_COUNT:-0}" >> "$run/vllm-$i.log"
	local visible
	read -ra visible <<< "$(gpu_visible "${devices[$i]}")"
	env "${visible[@]}" "${vllm[@]}" serve "$RASCAL_MODEL" --served-model-name "${RASCAL_MODEL_NAME:-Qwen3-8B}" \
		--host 0.0.0.0 --port "${ports[$i]}" --enable-prefix-caching --enable-auto-tool-choice \
		--tool-call-parser "${RASCAL_TOOL_PARSER:-hermes}" --enable-prompt-tokens-details \
		--gpu-memory-utilization 0.9 --max-model-len 32768 "${parallel[@]}" "${reasoning[@]}" ${RASCAL_VLLM_ARGS:-} \
		>> "$run/vllm-$i.log" 2>&1 &
	pids[$i]=$!
}
wait_ready() { # index; fails if the server exits first
	local i=$1
	until curl -sf "http://127.0.0.1:${ports[$i]}/health" > /dev/null; do
		kill -0 "${pids[$i]}" 2>/dev/null || return 1
		sleep 2
	done
}
# One server at a time, so they do not race on vLLM's compile cache.
for i in "${!devices[@]}"; do
	ports[$i]=$(python -c 'import socket; s = socket.socket(); s.bind(("", 0)); print(s.getsockname()[1])')
	deaths[$i]=0
	t0=$(date +%s)
	start_server "$i"
	if ! wait_ready "$i"; then
		echo "vLLM $i exited before it was ready"; tail -30 "$run/vllm-$i.log"; stop_all; exit 1
	fi
	echo "http://$(hostname -s):${ports[$i]}" >> "$run/endpoints.tmp"
	echo "vLLM $i (devices ${devices[$i]}) ready in $(( $(date +%s) - t0 )) s on port ${ports[$i]}"
	grep "GPU KV cache size" "$run/vllm-$i.log" | tail -1 || true
done
mv "$run/endpoints.tmp" "$run/endpoints"
while [ ! -e "$run/stop" ]; do
	for i in "${!pids[@]}"; do
		kill -0 "${pids[$i]}" 2>/dev/null && continue
		wait "${pids[$i]}"
		code=$?
		deaths[$i]=$(( deaths[i] + 1 ))
		echo "vLLM $i exited with $code at $(date -Is) (${deaths[$i]} of ${RASCAL_VLLM_RESTARTS:-3} restarts)"
		tail -20 "$run/vllm-$i.log"
		if [ "${deaths[$i]}" -gt "${RASCAL_VLLM_RESTARTS:-3}" ]; then
			echo "vLLM $i died too often; stopping"; stop_all; exit 1
		fi
		t0=$(date +%s)
		start_server "$i"
		wait_ready "$i" && echo "vLLM $i back in $(( $(date +%s) - t0 )) s on port ${ports[$i]}"
	done
	sleep 5
done
echo "stopping at $(date -Is)"
stop_all
