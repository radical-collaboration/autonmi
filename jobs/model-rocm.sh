#!/bin/bash
# The model fleet's GPU job on AMD GPUs: jobs/model.sh for AMD Instinct GPUs, with vLLM (a ROCm build)
# run from an apptainer image. One vLLM server per GPU of the job. Writes into FLEET_DIR what
# jobs/model.sh writes: `endpoints`, `api-key`, `gpu.csv` and `vllm-<i>.log`. Ends when `FLEET_DIR/stop`
# appears. Submit with `jobs/submit model-rocm FLEET_DIR`. Outages and restarts are as in jobs/model.sh.
# `gpu.csv` has rocm-smi's columns, not nvidia-smi's: time, card, use, memory total, memory used, every
# two seconds.
#
# The job's GPUs are those of ROCR_VISIBLE_DEVICES, as Slurm sets it: each server gets one entry of the
# list. Without the variable, the servers take GPUs 0 to n - 1, n being SLURM_GPUS_ON_NODE, else the
# GPUs rocm-smi lists.
#
# vLLM's defaults are slow on these GPUs: without a named attention backend a ROCm build chooses another
# attention, which on one MI355X took 59 s to answer one 100,000-token prompt that AITER's unified
# attention answers in 6 s. So this job sets, unless told otherwise:
#   VLLM_ROCM_USE_AITER=1                         in the servers' environment (AUTONMI_VLLM_ENV, read after
#                                                 it, can set it to 0)
#   --attention-backend ROCM_AITER_UNIFIED_ATTN   (AUTONMI_ATTENTION names another; empty: vLLM's choice)
# The variable alone does not change the backend: it has to be named. vLLM uses AITER on MI300- and
# MI350-series GPUs (gfx942, gfx950) only: on others, set AUTONMI_ATTENTION= and
# AUTONMI_VLLM_ENV=VLLM_ROCM_USE_AITER=0. Leave `--max-num-batched-tokens` at vLLM's default: a larger
# one takes its memory from the KV cache. The job prints the backend each server chose.
#
# The servers run with a clean environment (`--cleanenv`): of this job's environment they get only what
# the job names. Variables exported in jobs/local.env do not reach them; AUTONMI_VLLM_ENV does.
#
# Settings, from jobs/local.env or the environment, besides jobs/model.sh's (AUTONMI_MODEL,
# AUTONMI_MODEL_NAME, AUTONMI_TOOL_PARSER, AUTONMI_REASONING*, AUTONMI_VLLM_ARGS, AUTONMI_VLLM_RESTARTS;
# not AUTONMI_TP, which stops this job):
#   AUTONMI_SIF        the apptainer image with vLLM (required)
#   AUTONMI_BIND       directories bound into the container, separated by commas: where the model and
#                      FLEET_DIR are, if apptainer does not bind them by default
#   AUTONMI_SERVERS    servers, on the first GPUs of the job (default: one per GPU of the job)
#   AUTONMI_VLLM_ENV   NAME=VALUE pairs separated by spaces, for the servers' environment; a value
#                      cannot hold a space. The job's own settings for each server come after them:
#                      ROCR_VISIBLE_DEVICES, HIP_VISIBLE_DEVICES, VLLM_PORT, VLLM_API_KEY, HF_HOME,
#                      HF_HUB_OFFLINE (1: AUTONMI_MODEL is a directory) and VLLM_CACHE_ROOT
#   AUTONMI_AITER_DIR  a writable directory on a shared file system. AITER compiles kernels on first use
#                      into its own package directory, which is read-only in an image; with this set,
#                      it builds into a directory of its own per image under this one (AITER_JIT_DIR),
#                      and later jobs reuse the builds.
#                      Without it, an image whose AITER kernels are not compiled yet fails at start
#                      (No module named 'aiter.jit.module_aiter_core')
set -u
set -m # each server in a process group of its own, so that stopping one stops vLLM's engine too
run=${1:?fleet directory}
# shellcheck source=/dev/null
source "$AUTONMI_REPO/jobs/env.sh"
sif=${AUTONMI_SIF:?the apptainer image with vLLM}
if [ -n "${AUTONMI_TP:-}" ]; then
	echo "AUTONMI_TP is set, but this job has no tensor parallelism: one server per GPU"; exit 1
fi
IFS=, read -ra gpus <<< "${ROCR_VISIBLE_DEVICES:-}"
if [ ${#gpus[@]} -eq 0 ]; then
	count=${SLURM_GPUS_ON_NODE:-$(rocm-smi --showid --csv 2> /dev/null | grep -c '^card')}
	for ((g = 0; g < count; g++)); do gpus[$g]=$g; done
fi
n=${AUTONMI_SERVERS:-${#gpus[@]}}
if [ "$n" -lt 1 ] || [ "$n" -gt ${#gpus[@]} ]; then
	echo "$n servers do not fit the job's ${#gpus[@]} GPUs (${gpus[*]})"; exit 1
fi
gpus=("${gpus[@]:0:$n}")
echo "model job $SLURM_JOB_ID on $(hostname -s), $(date -Is), commit $AUTONMI_COMMIT, start ${SLURM_RESTART_COUNT:-0}, image $sif"
rocm-smi --showproductname --csv 2> /dev/null | head -12
echo "servers: $n, GPUs per server: 1 (${gpus[*]})"
# NAME=VALUE words for the servers' environment: the default first, so that AUTONMI_VLLM_ENV adds to it
# and can replace it. `read` splits on spaces without expanding a `*`. The job's own settings for each
# server (`own`) come after these words, which cannot change them.
envs=(VLLM_ROCM_USE_AITER=1)
own=" ROCR_VISIBLE_DEVICES HIP_VISIBLE_DEVICES VLLM_PORT VLLM_API_KEY HF_HOME HF_HUB_OFFLINE VLLM_CACHE_ROOT "
read -ra more <<< "${AUTONMI_VLLM_ENV:-}"
for e in "${more[@]}"; do
	[[ $e =~ ^[A-Za-z_][A-Za-z0-9_]*= ]] || { echo "AUTONMI_VLLM_ENV: $e is not NAME=VALUE"; exit 1; }
	[[ $own == *" ${e%%=*} "* ]] && echo "AUTONMI_VLLM_ENV: the job sets ${e%%=*} itself; $e has no effect"
	envs+=("$e")
done
[ -s "$run/api-key" ] || (umask 077 && python -c 'import secrets; print(secrets.token_hex(24))' > "$run/api-key")
VLLM_API_KEY=$(cat "$run/api-key")
rm -f "$run/stop" "$run/endpoints" "$run/endpoints.tmp"
(while :; do
	rocm-smi --showuse --showmeminfo vram --csv 2> /dev/null | awk -F, -v t="$(date +%s)" 'NR > 1 && $1 ~ /^card/ {print t "," $0}'
	sleep 2
done >> "$run/gpu.csv") &
smi=$!
# Each server's home goes to the node's local disk, not to a shared file system, and so does vLLM's
# compile cache, which the job's servers share. The directory is bound: apptainer binds /tmp by
# default, not every TMPDIR.
scratch=${TMPDIR:-/tmp}/autonmi-model-$SLURM_JOB_ID
mkdir -p "$scratch"
binds=(--bind "$scratch")
[ -n "${AUTONMI_BIND:-}" ] && binds+=(--bind "$AUTONMI_BIND")
if [ -n "${AUTONMI_AITER_DIR:-}" ]; then
	jit=$AUTONMI_AITER_DIR/$(basename "$sif" .sif) # one set of builds per image
	if ! mkdir -p "$jit"; then
		echo "AUTONMI_AITER_DIR: cannot make $jit"; kill -- -$smi; exit 1
	fi
	binds+=(--bind "$jit")
	envs+=("AITER_JIT_DIR=$jit")
fi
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
stop_server() { # index: the server's process group, with vLLM's engine, which outlives a killed server
	kill -- "-${pids[$1]}" 2> /dev/null
	wait "${pids[$1]}" 2> /dev/null
	kill -KILL -- "-${pids[$1]}" 2> /dev/null
}
stop_all() {
	for i in "${!pids[@]}"; do kill -- "-${pids[$i]}" 2> /dev/null; done
	for i in "${!pids[@]}"; do stop_server "$i"; done
	kill -- -$smi 2> /dev/null
	wait $smi 2> /dev/null
	rm -rf "$scratch"
}
# Slurm ends a job (scancel, the time limit) with SIGTERM: stop the servers and remove the scratch
# directory then too.
trap 'echo "stopping on a signal at $(date -Is)"; stop_all; exit 143' TERM INT HUP
start_server() { # index
	local i=$1 home=$scratch/home-$1
	mkdir -p "$home"
	echo "=== start $(date -Is), job $SLURM_JOB_ID, start ${SLURM_RESTART_COUNT:-0}" >> "$run/vllm-$i.log"
	# The servers' environment goes through APPTAINERENV_ variables, not `--env`: that keeps the key off
	# the command line, which other users of the node can read, and `--env` splits a value at a comma.
	# HIP's variable is a position among the GPUs that ROCr's leaves: one, so 0. The job's own settings
	# come after AUTONMI_VLLM_ENV's, so that each server keeps its GPU, its ports and the fleet's key.
	(
		for e in "${envs[@]}"; do export "APPTAINERENV_$e"; done
		export APPTAINERENV_ROCR_VISIBLE_DEVICES=${gpus[$i]} APPTAINERENV_HIP_VISIBLE_DEVICES=0
		export APPTAINERENV_VLLM_API_KEY=$VLLM_API_KEY APPTAINERENV_HF_HOME=$home/hf APPTAINERENV_HF_HUB_OFFLINE=1
		export APPTAINERENV_VLLM_CACHE_ROOT=$scratch/vllm-cache APPTAINERENV_VLLM_PORT=$((ports[i] + 1))
		# shellcheck disable=SC2086
		exec apptainer exec --rocm --cleanenv --home "$home" "${binds[@]}" \
			"$sif" vllm serve "$AUTONMI_MODEL" --served-model-name "${AUTONMI_MODEL_NAME:-Qwen3-8B}" \
			--host 0.0.0.0 --port "${ports[$i]}" --enable-prefix-caching --enable-auto-tool-choice \
			--tool-call-parser "${AUTONMI_TOOL_PARSER:-hermes}" --enable-prompt-tokens-details \
			--gpu-memory-utilization 0.9 --max-model-len 32768 "${attention[@]}" "${reasoning[@]}" ${AUTONMI_VLLM_ARGS:-}
	) >> "$run/vllm-$i.log" 2>&1 &
	pids[$i]=$!
}
wait_ready() { # index; 1 if the server exits first, 2 if FLEET_DIR/stop appears first
	local i=$1
	until curl -sf --max-time 10 "http://127.0.0.1:${ports[$i]}/health" > /dev/null; do
		kill -0 "${pids[$i]}" 2> /dev/null || return 1
		[ -e "$run/stop" ] && return 2
		sleep 2
	done
}
ready() { # index: wait for the server, then write its endpoint and what its log says
	local i=$1
	wait_ready "$i"
	case $? in
	1) echo "vLLM $i exited before it was ready"; tail -30 "$run/vllm-$i.log"; stop_all; exit 1 ;;
	2) echo "stopping at $(date -Is), before every server was ready"; stop_all; exit 0 ;;
	esac
	echo "http://$(hostname -s):${ports[$i]}" >> "$run/endpoints.tmp"
	echo "vLLM $i (GPU ${gpus[$i]}) ready in $(($(date +%s) - t0)) s on port ${ports[$i]}"
	grep "GPU KV cache size" "$run/vllm-$i.log" | tail -1 || true
	backend=$(grep -oE "Using [A-Z0-9_]+ (attention )?backend|Overriding with [A-Z0-9_]+" "$run/vllm-$i.log" | tail -1)
	echo "vLLM $i: ${backend:-attention backend not reported in vllm-$i.log}"
}
# A server's port and the ports vLLM opens for itself (from VLLM_PORT up) lie below the range the
# kernel gives out, 100 apart: a port from that range can go to another server's engine, or to a
# client's connection, before its own server binds it. From 10000 up: with too few free ports there,
# the job stops.
read -ra ports <<< "$(python -c 'import random, socket, sys
n = int(sys.argv[1])
range_file = "/proc/sys/net/ipv4/ip_local_port_range"
low = int(open(range_file).read().split()[0])
if low - 100 * n <= 10000:
    sys.exit(f"no room for {n} servers 100 ports apart between 10000 and {low}, where {range_file} starts")
port = random.randrange(10000, low - 100 * n, 100)
ports = []
while len(ports) < n and port + 100 <= low:
    with socket.socket() as s:
        try:
            s.bind(("", port))
            ports.append(port)
        except OSError:
            pass
    port += 100
if len(ports) < n:
    sys.exit(f"{len(ports)} free ports for {n} servers below {low}, where {range_file} starts")
print(*ports)' "$n")"
if [ ${#ports[@]} -ne "$n" ]; then
	echo "no ports for the servers; stopping"; stop_all; exit 1
fi
for ((i = 0; i < n; i++)); do deaths[$i]=0; done
# The first server alone: it fills vLLM's compile cache. The others start together and read it.
t0=$(date +%s)
start_server 0
ready 0
t0=$(date +%s)
for ((i = 1; i < n; i++)); do start_server "$i"; done
for ((i = 1; i < n; i++)); do ready "$i"; done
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
		stop_server "$i" # what the dead server left: an engine still holding the GPU's memory
		t0=$(date +%s)
		start_server "$i"
		wait_ready "$i" && echo "vLLM $i back in $(($(date +%s) - t0)) s on port ${ports[$i]}"
	done
	sleep 5
done
echo "stopping at $(date -Is)"
stop_all
