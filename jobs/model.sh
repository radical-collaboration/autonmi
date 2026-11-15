#!/bin/bash
# The model fleet's GPU job: one vLLM server (Qwen3-8B, spike part 2's G0 settings) per GPU of the job.
# Writes into FLEET_DIR: `endpoints` (one base URL per server, once all are healthy), `api-key`
# (readable by the owner only), `gpu.csv` (nvidia-smi every second) and `vllm-<i>.log`. Ends when
# `FLEET_DIR/stop` appears or a server dies. Submit with `jobs/submit model FLEET_DIR`; for two GPUs,
# give `--gres` with a count of 2 among the sbatch options.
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
set -u
run=${1:?fleet directory}
# shellcheck source=/dev/null
source "$RASCAL_REPO/jobs/env.sh"
echo "model job $SLURM_JOB_ID on $(hostname -s), $(date -Is), commit $RASCAL_COMMIT"
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader
IFS=, read -ra devices <<< "${CUDA_VISIBLE_DEVICES:-0}"
(umask 077 && python -c 'import secrets; print(secrets.token_hex(24))' > "$run/api-key")
VLLM_API_KEY=$(cat "$run/api-key")
export VLLM_API_KEY
rm -f "$run/stop" "$run/endpoints" "$run/endpoints.tmp"
nvidia-smi --query-gpu=timestamp,index,utilization.gpu,memory.used --format=csv,noheader,nounits -l 1 > "$run/gpu.csv" &
smi=$!
reasoning=()
if [ -n "${RASCAL_REASONING:-}" ]; then
	reasoning=(--reasoning-parser "$RASCAL_REASONING" --reasoning-config
		"{\"reasoning_start_str\": \"${RASCAL_REASONING_START:-<think>}\", \"reasoning_end_str\": \"${RASCAL_REASONING_END:-</think>}\"}")
	echo "reasoning: ${reasoning[*]}"
fi
pids=()
stop_all() {
	for p in "${pids[@]}"; do kill "$p" 2>/dev/null; done
	for p in "${pids[@]}"; do wait "$p" 2>/dev/null; done
	kill $smi 2>/dev/null
}
# One server at a time, so they do not race on vLLM's compile cache.
for i in "${!devices[@]}"; do
	port=$(python -c 'import socket; s = socket.socket(); s.bind(("", 0)); print(s.getsockname()[1])')
	CUDA_VISIBLE_DEVICES=${devices[$i]} vllm serve "$RASCAL_MODEL" --served-model-name "${RASCAL_MODEL_NAME:-Qwen3-8B}" \
		--host 0.0.0.0 --port "$port" --enable-prefix-caching --enable-auto-tool-choice \
		--tool-call-parser "${RASCAL_TOOL_PARSER:-hermes}" --enable-prompt-tokens-details \
		--gpu-memory-utilization 0.9 --max-model-len 32768 "${reasoning[@]}" ${RASCAL_VLLM_ARGS:-} > "$run/vllm-$i.log" 2>&1 &
	pids+=($!)
	t0=$(date +%s)
	until curl -sf "http://127.0.0.1:$port/health" > /dev/null; do
		if ! kill -0 "${pids[$i]}" 2>/dev/null; then
			echo "vLLM $i exited before it was ready"; tail -30 "$run/vllm-$i.log"; stop_all; exit 1
		fi
		sleep 2
	done
	echo "http://$(hostname -s):$port" >> "$run/endpoints.tmp"
	echo "vLLM $i (device ${devices[$i]}) ready in $(( $(date +%s) - t0 )) s on port $port"
	grep -m1 "GPU KV cache size" "$run/vllm-$i.log" || true
done
mv "$run/endpoints.tmp" "$run/endpoints"
alive() { for p in "${pids[@]}"; do kill -0 "$p" 2>/dev/null || return 1; done; }
while [ ! -e "$run/stop" ] && alive; do sleep 5; done
echo "stopping at $(date -Is)"
stop_all
