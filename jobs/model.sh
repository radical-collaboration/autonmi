#!/bin/bash
# The model fleet's GPU job: one vLLM server (Qwen3-8B, spike part 2's G0 settings) per GPU of the job,
# or with AUTONMI_TP=k one server per k GPUs (tensor parallel), for a model larger than one GPU.
# Writes into FLEET_DIR: `endpoints` (one base URL per server, once all are healthy), `api-key`
# (readable by the owner only), `gpu.csv` (nvidia-smi every second) and `vllm-<i>.log`. Ends when
# `FLEET_DIR/stop` appears. Submit with `jobs/submit model FLEET_DIR`; for two GPUs, give `--gres`
# with a count of 2 among the sbatch options.
#
# Outages, which campaigns wait out (the model settings' `outage_s`):
# - a server that dies is started again on its own port, up to AUTONMI_VLLM_RESTARTS times each
#   (default 3); past that the job ends;
# - a job that is preempted and requeued starts over with the same key, on new ports, appending to
#   its logs; campaigns reread `endpoints` while they wait. `jobs/submit model` makes it requeueable.
#
# The servers report per request how many prompt tokens they found in their prefix cache
# (`--enable-prompt-tokens-details`), which the fleet client records to measure evictions.
#
# The model's settings, from jobs/local.env or the environment, Qwen3-8B's by default:
# AUTONMI_MODEL_NAME (the served name, Qwen3-8B) and AUTONMI_TOOL_PARSER (hermes).
#
# More of vLLM's settings: AUTONMI_VLLM_ARGS, options added to every `vllm serve` (a later
# `--max-model-len` replaces the 32,768 below), and AUTONMI_VLLM_ENV, NAME=VALUE pairs separated by
# spaces, put in every server's environment (a value cannot hold a space). vLLM's defaults are not the fastest settings on every GPU;
# the job prints the attention backend each server chose. For AMD GPUs see jobs/model-rocm.sh.
#
# The reasoning knob: with AUTONMI_REASONING set to a reasoning parser (`qwen3` for Qwen3-8B,
# `nemotron_v3` for Nemotron 3), the servers split the model's thinking from its answer and honour a
# per-request thinking budget (`thinking_token_budget`, vLLM 0.19), counted from
# AUTONMI_REASONING_START to AUTONMI_REASONING_END (`<think>` and `</think>`). Without it they serve as
# before, and requests with a budget fail.
set -u
run=${1:?fleet directory}
# shellcheck source=/dev/null
source "$AUTONMI_REPO/jobs/env.sh"
echo "model job $SLURM_JOB_ID on $(hostname -s), $(date -Is), commit $AUTONMI_COMMIT, start ${SLURM_RESTART_COUNT:-0}"
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader
IFS=, read -ra gpus <<< "${CUDA_VISIBLE_DEVICES:-0}"
# Tensor parallelism: the job's GPUs in groups of AUTONMI_TP, one server per group.
tp=${AUTONMI_TP:-1}
if [ "$tp" -lt 1 ] || [ $(( ${#gpus[@]} % tp )) -ne 0 ]; then
	echo "AUTONMI_TP=$tp does not divide the job's ${#gpus[@]} GPUs"; exit 1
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
nvidia-smi --query-gpu=timestamp,index,utilization.gpu,memory.used --format=csv,noheader,nounits -l 1 >> "$run/gpu.csv" &
smi=$!
# NAME=VALUE words for the servers' environment. `read` splits on spaces without expanding a `*`; a word
# without `=` would be taken by `env` as the command to run.
read -ra envs <<< "${AUTONMI_VLLM_ENV:-}"
for e in "${envs[@]}"; do
	[[ $e =~ ^[A-Za-z_][A-Za-z0-9_]*= ]] || { echo "AUTONMI_VLLM_ENV: $e is not NAME=VALUE"; kill $smi; exit 1; }
done
reasoning=()
if [ -n "${AUTONMI_REASONING:-}" ]; then
	reasoning=(--reasoning-parser "$AUTONMI_REASONING" --reasoning-config
		"{\"reasoning_start_str\": \"${AUTONMI_REASONING_START:-<think>}\", \"reasoning_end_str\": \"${AUTONMI_REASONING_END:-</think>}\"}")
	echo "reasoning: ${reasoning[*]}"
fi
pids=()
ports=()
deaths=()
stop_all() {
	for p in "${pids[@]}"; do kill "$p" 2>/dev/null; done
	for p in "${pids[@]}"; do wait "$p" 2>/dev/null; done
	kill $smi 2>/dev/null
}
start_server() { # index
	local i=$1
	echo "=== start $(date -Is), job $SLURM_JOB_ID, start ${SLURM_RESTART_COUNT:-0}" >> "$run/vllm-$i.log"
	# shellcheck disable=SC2086
	env "${envs[@]}" CUDA_VISIBLE_DEVICES="${devices[$i]}" vllm serve "$AUTONMI_MODEL" --served-model-name "${AUTONMI_MODEL_NAME:-Qwen3-8B}" \
		--host 0.0.0.0 --port "${ports[$i]}" --enable-prefix-caching --enable-auto-tool-choice \
		--tool-call-parser "${AUTONMI_TOOL_PARSER:-hermes}" --enable-prompt-tokens-details \
		--gpu-memory-utilization 0.9 --max-model-len 32768 "${parallel[@]}" "${reasoning[@]}" ${AUTONMI_VLLM_ARGS:-} \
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
	backend=$(grep -oE "Using [A-Z0-9_]+ (attention )?backend|Overriding with [A-Z0-9_]+" "$run/vllm-$i.log" | tail -1)
	echo "vLLM $i: ${backend:-attention backend not reported in vllm-$i.log}"
done
mv "$run/endpoints.tmp" "$run/endpoints"
while [ ! -e "$run/stop" ]; do
	for i in "${!pids[@]}"; do
		kill -0 "${pids[$i]}" 2>/dev/null && continue
		wait "${pids[$i]}"
		code=$?
		deaths[$i]=$(( deaths[i] + 1 ))
		echo "vLLM $i exited with $code at $(date -Is) (${deaths[$i]} of ${AUTONMI_VLLM_RESTARTS:-3} restarts)"
		tail -20 "$run/vllm-$i.log"
		if [ "${deaths[$i]}" -gt "${AUTONMI_VLLM_RESTARTS:-3}" ]; then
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
