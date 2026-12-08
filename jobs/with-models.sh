#!/bin/bash
# Run a command with model servers on the nodes of its own job: every node of the job runs the model job
# for AMD GPUs (jobs/model-rocm.sh) in a job step, and the command runs once every server answers.
#
#   jobs/with-models.sh FLEET_DIR COMMAND...
#
# Call it from a job's batch script, in a job with GPUs on every node. It writes into FLEET_DIR:
# `api-key`, `endpoints` (every node's servers) and `model.out` (the step's output), and a directory per
# node, named after the host, with what the model job writes. It stops the servers when COMMAND ends, and
# exits with COMMAND's status, or with 1 when the servers' step ends before every server is ready.
#
# The step overlaps the job's other steps on every core of each node (--overlap): the servers and what
# COMMAND starts share the nodes' cores, and the servers hold the GPUs.
set -u
fleet=$(realpath -m "${1:?fleet directory}")
shift
[ $# -gt 0 ] || { echo "with-models.sh: no command" >&2; exit 2; }
AUTONMI_REPO=${AUTONMI_REPO:-$(cd "$(dirname "$0")/.." && pwd)}
export AUTONMI_REPO
hosts=$(scontrol show hostnames "$SLURM_JOB_NODELIST")
mkdir -p "$fleet"
[ -s "$fleet/api-key" ] || (umask 077 && python3 -c 'import secrets; print(secrets.token_hex(24))' > "$fleet/api-key")
for h in $hosts; do
	mkdir -p "$fleet/$h"
	cp -p "$fleet/api-key" "$fleet/$h/api-key" # one key for every node's servers
	rm -f "$fleet/$h/endpoints" "$fleet/$h/stop"
done
rm -f "$fleet/endpoints" "$fleet/endpoints.tmp" # a requeued job writes them again
echo "starting the model servers on $SLURM_JOB_NODELIST at $(date -Is)"
t0=$(date +%s)
srun --overlap --nodes="$SLURM_JOB_NUM_NODES" --ntasks-per-node=1 --cpus-per-task="$SLURM_CPUS_ON_NODE" \
	--kill-on-bad-exit=1 \
	bash -c "exec \"\$AUTONMI_REPO/jobs/model-rocm.sh\" \"$fleet/\$(hostname -s)\"" > "$fleet/model.out" 2>&1 &
step=$!
for h in $hosts; do
	until [ -e "$fleet/$h/endpoints" ]; do
		if ! kill -0 $step 2> /dev/null; then
			echo "the model servers' step ended before every server was ready"; tail -30 "$fleet/model.out"; exit 1
		fi
		sleep 2
	done
	cat "$fleet/$h/endpoints" >> "$fleet/endpoints.tmp"
done
mv "$fleet/endpoints.tmp" "$fleet/endpoints"
echo "$(wc -l < "$fleet/endpoints") servers ready in $(($(date +%s) - t0)) s"
# The servers' step holds the job's GPUs: the steps COMMAND starts must not ask for them.
(
	for v in $(env | grep -oE '^SLURM_(GPUS|GRES|TRES)[A-Z_0-9]*'); do unset "$v"; done
	"$@"
)
rc=$?
for h in $hosts; do touch "$fleet/$h/stop"; done
wait $step
echo "model servers stopped at $(date -Is)"
exit $rc
