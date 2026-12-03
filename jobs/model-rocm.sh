#!/bin/bash
# The model fleet's GPU job on AMD GPUs: jobs/model.sh for a node of AMD Instinct GPUs, with vLLM (a
# ROCm build) run from an apptainer image. One vLLM server per GPU of the node, each pinned with
# HIP_VISIBLE_DEVICES. Writes into FLEET_DIR what jobs/model.sh writes: `endpoints`, `api-key`,
# `gpu.csv` (rocm-smi every two seconds) and `vllm-<i>.log`. Ends when `FLEET_DIR/stop` appears.
# Submit with `jobs/submit model-rocm FLEET_DIR`. Outages and restarts are as in jobs/model.sh.
#
# vLLM's defaults are slow on these GPUs: without a named attention backend a ROCm build can fall back
# to its Triton attention, which on one MI355X took 59 s to answer one 100,000-token prompt that AITER's
# unified attention answers in 6 s. So this job sets, unless told otherwise:
#   VLLM_ROCM_USE_AITER=1                         in the servers' environment (AUTONMI_VLLM_ENV replaces it)
#   --attention-backend ROCM_AITER_UNIFIED_ATTN   (AUTONMI_ATTENTION names another; empty: vLLM's choice)
# The variable alone does not change the backend: it has to be named. Leave `--max-num-batched-tokens`
# at vLLM's default: a larger one takes its memory from the KV cache. The job prints the backend each
# server chose.
#
# Settings, from jobs/local.env or the environment, besides jobs/model.sh's (AUTONMI_MODEL,
# AUTONMI_MODEL_NAME, AUTONMI_TOOL_PARSER, AUTONMI_REASONING*, AUTONMI_VLLM_ARGS, AUTONMI_VLLM_RESTARTS):
#   AUTONMI_SIF        the apptainer image with vLLM (required)
#   AUTONMI_BIND       directories bound into the container, separated by commas: where the model and
#                      FLEET_DIR are, if apptainer does not bind them by default
#   AUTONMI_SERVERS    servers, one per GPU from GPU 0 (default: SLURM_GPUS_ON_NODE, else 8)
#   AUTONMI_VLLM_ENV   NAME=VALUE pairs separated by spaces, for the servers' environment
#   AUTONMI_AITER_DIR  a writable directory on a shared file system. AITER compiles kernels on first use
#                      into its own package directory, which is read-only in an image; with this set,
#                      the job copies the package there once and binds the copy over the original, so
#                      later jobs reuse the builds
#                      Without it, an image whose AITER kernels are not compiled yet fails at start
#                      (No module named 'aiter.jit.module_aiter_core')
set -u
run=${1:?fleet directory}
# shellcheck source=/dev/null
source "$AUTONMI_REPO/jobs/env.sh"
sif=${AUTONMI_SIF:?the apptainer image with vLLM}
n=${AUTONMI_SERVERS:-${SLURM_GPUS_ON_NODE:-8}}
echo "model job $SLURM_JOB_ID on $(hostname -s), $(date -Is), commit $AUTONMI_COMMIT, start ${SLURM_RESTART_COUNT:-0}, image $sif"
rocm-smi --showproductname --csv 2> /dev/null | head -12
echo "servers: $n, GPUs per server: 1"
[ -s "$run/api-key" ] || (umask 077 && python -c 'import secrets; print(secrets.token_hex(24))' > "$run/api-key")
VLLM_API_KEY=$(cat "$run/api-key")
rm -f "$run/stop" "$run/endpoints" "$run/endpoints.tmp"
(while :; do
	rocm-smi --showuse --showmeminfo vram --csv 2> /dev/null | awk -F, -v t="$(date +%s)" 'NR > 1 && $1 ~ /^card/ {print t "," $0}'
	sleep 2
done >> "$run/gpu.csv") &
smi=$!
# Each server's home and caches go to the node's local disk, not to a shared file system.
scratch=${TMPDIR:-/tmp}/autonmi-model-$SLURM_JOB_ID
mkdir -p "$scratch"
binds=()
[ -n "${AUTONMI_BIND:-}" ] && binds=(--bind "$AUTONMI_BIND")
if [ -n "${AUTONMI_AITER_DIR:-}" ]; then
	aiter=$(apptainer exec --cleanenv "$sif" python -c 'import importlib.util as u; print(u.find_spec("aiter").submodule_search_locations[0])')
	if [ -z "$aiter" ]; then
		echo "AUTONMI_AITER_DIR is set, but the image has no aiter package"; kill $smi; exit 1
	fi
	if [ ! -d "$AUTONMI_AITER_DIR" ]; then
		apptainer exec --cleanenv "${binds[@]}" "$sif" cp -a "$aiter" "$AUTONMI_AITER_DIR.tmp" && mv "$AUTONMI_AITER_DIR.tmp" "$AUTONMI_AITER_DIR"
	fi
	binds+=(--bind "$AUTONMI_AITER_DIR:$aiter")
fi
envs=()
for e in ${AUTONMI_VLLM_ENV-VLLM_ROCM_USE_AITER=1}; do envs+=(--env "$e"); done
attention=()
[ -n "${AUTONMI_ATTENTION-ROCM_AITER_UNIFIED_ATTN}" ] && attention=(--attention-backend "${AUTONMI_ATTENTION-ROCM_AITER_UNIFIED_ATTN}")
reasoning=()
if [ -n "${AUTONMI_REASONING:-}" ]; then
	reasoning=(--reasoning-parser "$AUTONMI_REASONING" --reasoning-config
		"{\"reasoning_start_str\": \"${AUTONMI_REASONING_START:-<think>}\", \"reasoning_end_str\": \"${AUTONMI_REASONING_END:-</think>}\"}")
	echo "reasoning: ${reasoning[*]}"
fi
echo "vLLM settings: ${envs[*]} ${attention[*]} ${AUTONMI_VLLM_ARGS:-}"
pids=()
ports=()
deaths=()
stop_all() {
	for p in "${pids[@]}"; do kill "$p" 2> /dev/null; done
	for p in "${pids[@]}"; do wait "$p" 2> /dev/null; done
	kill $smi 2> /dev/null
	rm -rf "$scratch"
}
start_server() { # index
	local i=$1 home=$scratch/home-$1
	mkdir -p "$home"
	echo "=== start $(date -Is), job $SLURM_JOB_ID, start ${SLURM_RESTART_COUNT:-0}" >> "$run/vllm-$i.log"
	# shellcheck disable=SC2086
	apptainer exec --rocm --cleanenv --no-home --home "$home" "${binds[@]}" \
		--env "HIP_VISIBLE_DEVICES=$i" --env "VLLM_API_KEY=$VLLM_API_KEY" --env "HF_HOME=$home/hf" \
		--env HF_HUB_OFFLINE=1 --env "XDG_CACHE_HOME=$home/cache" "${envs[@]}" \
		"$sif" vllm serve "$AUTONMI_MODEL" --served-model-name "${AUTONMI_MODEL_NAME:-Qwen3-8B}" \
		--host 0.0.0.0 --port "${ports[$i]}" --enable-prefix-caching --enable-auto-tool-choice \
		--tool-call-parser "${AUTONMI_TOOL_PARSER:-hermes}" --enable-prompt-tokens-details \
		--gpu-memory-utilization 0.9 --max-model-len 32768 "${attention[@]}" "${reasoning[@]}" ${AUTONMI_VLLM_ARGS:-} \
		>> "$run/vllm-$i.log" 2>&1 &
	pids[$i]=$!
}
wait_ready() { # index; fails if the server exits first
	local i=$1
	until curl -sf "http://127.0.0.1:${ports[$i]}/health" > /dev/null; do
		kill -0 "${pids[$i]}" 2> /dev/null || return 1
		sleep 2
	done
}
# One server at a time, so they do not race on vLLM's compile cache.
for ((i = 0; i < n; i++)); do
	ports[$i]=$(python -c 'import socket; s = socket.socket(); s.bind(("", 0)); print(s.getsockname()[1])')
	deaths[$i]=0
	t0=$(date +%s)
	start_server "$i"
	if ! wait_ready "$i"; then
		echo "vLLM $i exited before it was ready"; tail -30 "$run/vllm-$i.log"; stop_all; exit 1
	fi
	echo "http://$(hostname -s):${ports[$i]}" >> "$run/endpoints.tmp"
	echo "vLLM $i (GPU $i) ready in $(($(date +%s) - t0)) s on port ${ports[$i]}"
	grep "GPU KV cache size" "$run/vllm-$i.log" | tail -1 || true
	grep -oE "Using [A-Z0-9_]+ (attention )?backend" "$run/vllm-$i.log" | tail -1 || true
done
mv "$run/endpoints.tmp" "$run/endpoints"
while [ ! -e "$run/stop" ]; do
	for i in "${!pids[@]}"; do
		kill -0 "${pids[$i]}" 2> /dev/null && continue
		wait "${pids[$i]}"
		code=$?
		deaths[$i]=$((deaths[i] + 1))
		echo "vLLM $i exited with $code at $(date -Is) (${deaths[$i]} of ${AUTONMI_VLLM_RESTARTS:-3} restarts)"
		tail -20 "$run/vllm-$i.log"
		if [ "${deaths[$i]}" -gt "${AUTONMI_VLLM_RESTARTS:-3}" ]; then
			echo "vLLM $i died too often; stopping"; stop_all; exit 1
		fi
		t0=$(date +%s)
		start_server "$i"
		wait_ready "$i" && echo "vLLM $i back in $(($(date +%s) - t0)) s on port ${ports[$i]}"
	done
	sleep 5
done
echo "stopping at $(date -Is)"
stop_all
