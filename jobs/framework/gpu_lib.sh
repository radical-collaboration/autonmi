# MTU-188: helpers for the GPU jobs. The model servers are the demo's (`jobs/model.sh` of the demo's
# code, vLLM in venv-gpu, Qwen3-8B, one server per GPU); each run gets a fleet of its own, started
# fresh, so neither side inherits the other's prefix cache. Source it in a job.
DEMO_REPO=$HOME/rascal-demo/rascal-mtu188           # the demo: AUTONMI main 0fcc751's rascal, unchanged
MTU=$HOME/rascal-demo/mtu188/dragon

start_fleet() { # FLEET_DIR: start the servers in the background; their pid in FLEET_PID
	mkdir -p "$1"
	( export RASCAL_REPO=$DEMO_REPO; exec bash "$DEMO_REPO/jobs/model.sh" "$1" ) > "$1/model-$SLURM_JOB_ID.out" 2>&1 &
	FLEET_PID=$!
	echo "fleet $1: model job pid $FLEET_PID, $(date -Is)"
}

wait_fleet() { # FLEET_DIR [SECONDS]: until model.sh has written the endpoints (every server healthy)
	local end=$(( $(date +%s) + ${2:-900} ))
	until [ -s "$1/endpoints" ]; do
		if ! kill -0 "$FLEET_PID" 2>/dev/null; then echo "the model job ended before its servers were up"; tail -20 "$1/model-$SLURM_JOB_ID.out"; return 1; fi
		if [ "$(date +%s)" -gt "$end" ]; then echo "no endpoints after ${2:-900} s"; return 1; fi
		sleep 5
	done
	echo "fleet $1 ready at $(date -Is): $(tr '\n' ' ' < "$1/endpoints")"
}

stop_fleet() { # FLEET_DIR
	touch "$1/stop"
	wait "$FLEET_PID" 2>/dev/null
	echo "fleet $1 stopped at $(date -Is)"
}

run_framework() { # RUN [miniapp options]: the framework under `dragon -s`, in its own environment
	local run=$1; shift
	(
		source "$MTU/env.sh"
		echo "framework: code $(cat "$FW_CODE/.git-commit"), $(date -Is)"
		/usr/bin/time -v -o "$run.time" $PY -m dragon -s "$FW_CODE/examples/screening/miniapp.py" --runtime dragon --run-dir "$run" "$@"
	) > "$run.out" 2>&1
	local status=$?
	tail -3 "$run.out"
	return $status
}

run_demo() { # RUN FLEET [rascal-launch options]: the demo under `dragon -s`, as its jobs/campaign.sh runs it
	local run=$1 fleet=$2; shift 2
	(
		export RASCAL_REPO=$DEMO_REPO
		source "$DEMO_REPO/jobs/env.sh"
		echo "demo: commit $RASCAL_COMMIT, $(date -Is)"
		/usr/bin/time -v -o "$run.time" dragon -s "$DEMO_REPO/jobs/rascal_launch.py" --runtime dragon \
			--runs-dir "$(dirname "$run")" --run-id "$(basename "$run")" \
			--endpoints-file "$fleet/endpoints" --api-key-file "$fleet/api-key" --gpu-log "$fleet/gpu.csv" "$@"
	) > "$run.out" 2>&1
	local status=$?
	grep -E "^\[launch\] (all agents done|summary|ok=)" "$run.out" | tail -3
	return $status
}

shm_clean() { # SINCE_FILE: this job's Dragon leftovers, when no other job of ours runs on the node
	if [ -z "$(squeue -u "$USER" -w "$(hostname -s)" -h -o %i | grep -v "^$SLURM_JOB_ID$")" ]; then
		find /dev/shm -maxdepth 1 -user "$USER" -newer "$1" -delete 2>/dev/null
	fi
}
