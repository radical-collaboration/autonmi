#!/bin/bash
# The live dashboard's job: live/stack.sh under Apptainer on one node, until LIVE_DIR/stop appears or
# the time limit. Its state (secrets, data, logs, and `agents.env` for the campaigns) is in LIVE_DIR.
# Submit with `jobs/submit live LIVE_DIR [sbatch options]`; give campaigns `RASCAL_LIVE=LIVE_DIR`.
#
# The collector listens on this node's address on the cluster's network (RASCAL_LIVE_BIND, else the
# node's first address), so campaigns on other nodes reach it, with its token; Grafana and Prometheus
# stay on 127.0.0.1. Reach Grafana through an SSH tunnel to this node (the job's output says how).
set -u
live=${1:?live directory}
# shellcheck source=/dev/null
source "$RASCAL_REPO/jobs/env.sh"
echo "live job $SLURM_JOB_ID on $(hostname -s), $(date -Is), commit $RASCAL_COMMIT"
export AUTONMI_LIVE_STATE=$live LIVE_RUNTIME=apptainer LIVE_PYTHON="$RASCAL_VENV/bin/python"
BIND_ADDRESS=${RASCAL_LIVE_BIND:-$(hostname -I | awk '{print $1}')}
export BIND_ADDRESS
rm -f "$live/stop"
stack="$RASCAL_REPO/live/stack.sh"
trap '"$stack" down; exit 0' TERM INT
"$stack" up || { "$stack" down; exit 1; }
echo "tunnel: ssh -L <local port>:127.0.0.1:$("$stack" status | sed -n 's#^Grafana: http://[^:]*:##p') $(hostname -s)"
while [ ! -e "$live/stop" ]; do
	sleep 10
	for s in prometheus collector grafana; do
		kill -0 "$(cat "$live/run/$s.pid")" 2> /dev/null || { echo "$s exited at $(date -Is)"; tail -20 "$live/run/$s.log"; }
	done
done
echo "stopping at $(date -Is)"
"$stack" down
