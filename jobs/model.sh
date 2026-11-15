#!/bin/bash
# The model fleet's GPU job: one vLLM server (Qwen3-8B, spike part 2's G0 settings) on the job's GPU.
# Writes into FLEET_DIR: `endpoints` (the base URL, once healthy), `api-key` (readable by the owner
# only), `gpu.csv` (nvidia-smi every second) and `vllm.log`. Ends when `FLEET_DIR/stop` appears or
# the server dies. Submit with `jobs/submit model FLEET_DIR`.
set -u
run=${1:?fleet directory}
# shellcheck source=/dev/null
source "$RASCAL_REPO/jobs/env.sh"
echo "model job $SLURM_JOB_ID on $(hostname -s), $(date -Is), commit $RASCAL_COMMIT"
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader
port=$(python -c 'import socket; s = socket.socket(); s.bind(("", 0)); print(s.getsockname()[1])')
(umask 077 && python -c 'import secrets; print(secrets.token_hex(24))' > "$run/api-key")
VLLM_API_KEY=$(cat "$run/api-key")
export VLLM_API_KEY
rm -f "$run/stop" "$run/endpoints"
nvidia-smi --query-gpu=timestamp,index,utilization.gpu,memory.used --format=csv,noheader,nounits -l 1 > "$run/gpu.csv" &
smi=$!
vllm serve "$RASCAL_MODEL" --served-model-name Qwen3-8B --host 0.0.0.0 --port "$port" \
	--enable-prefix-caching --enable-auto-tool-choice --tool-call-parser hermes \
	--gpu-memory-utilization 0.9 --max-model-len 32768 ${RASCAL_VLLM_ARGS:-} > "$run/vllm.log" 2>&1 &
vllm=$!
t0=$(date +%s)
until curl -sf "http://127.0.0.1:$port/health" > /dev/null; do
	if ! kill -0 $vllm 2>/dev/null; then
		echo "vLLM exited before it was ready"; tail -30 "$run/vllm.log"; kill $smi; exit 1
	fi
	sleep 2
done
echo "http://$(hostname -s):$port" > "$run/endpoints"
echo "vLLM ready in $(( $(date +%s) - t0 )) s on port $port"
while [ ! -e "$run/stop" ] && kill -0 $vllm 2>/dev/null; do sleep 5; done
echo "stopping at $(date -Is)"
kill $vllm 2>/dev/null
wait $vllm
kill $smi
