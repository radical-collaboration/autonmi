#!/bin/bash
# Optional: the live dashboard as a Slurm job of its own, on a node with Apptainer, beside the model
# job. It runs stack.sh until LIVE_DIR/stop appears or the time limit; its state (secrets, data, logs,
# and `agents.env` for the campaigns) is in LIVE_DIR. With FLEET_DIR it scrapes that fleet's model
# servers once they are up, and again whenever a requeued model job moves them. The demo needs none of
# this. Submit from the repository's root:
#
#     sbatch -A ACCOUNT -p PARTITION -c 4 --mem=8G -t 04:00:00 -o LIVE_DIR/live-%j.out live/job.sh LIVE_DIR [FLEET_DIR]
#
# then give a campaign the collector's address and token, and --otlp:
#
#     source LIVE_DIR/agents.env
#     jobs/submit campaign RUN FLEET_DIR [sbatch options] -- [autonmi-launch options] --otlp
#
# The collector listens on this node's address on the cluster's network (LIVE_BIND, else the node's
# first address), so campaigns on other nodes reach it with the token; Grafana and Prometheus stay on
# 127.0.0.1. Reach Grafana through an SSH tunnel to this node: the job's output says how. LIVE_PYTHON is
# a Python with bcrypt, for Prometheus's password (else htpasswd).
set -u
live=${1:?live directory}
fleet=${2:-}
stack=${LIVE_STACK:-${SLURM_SUBMIT_DIR:-$PWD}/live/stack.sh}
[ -x "$stack" ] || { echo "no $stack: submit from the repository's root, or set LIVE_STACK"; exit 1; }
echo "live job ${SLURM_JOB_ID:-} on $(hostname -s), $(date -Is)"
mkdir -p "$live"
chmod 700 "$live"
export AUTONMI_LIVE_STATE=$live LIVE_RUNTIME=apptainer
BIND_ADDRESS=${LIVE_BIND:-$(hostname -I | awk '{print $1}')}
export BIND_ADDRESS
rm -f "$live/stop"
trap '"$stack" down; exit 0' TERM INT
"$stack" up || { "$stack" down; exit 1; }
echo "tunnel: ssh -L <local port>:127.0.0.1:$("$stack" status | sed -n 's#^Grafana: http://[^:]*:##p') $(hostname -s)"
scraped=
exited=
while [ ! -e "$live/stop" ]; do
	sleep 10
	if [ -n "$fleet" ]; then  # the fleet's servers, once up, and again when their ports change
		now=$(cat "$fleet/endpoints" 2> /dev/null || true)
		if [ -n "$now" ] && [ "$now" != "$scraped" ] && "$stack" scrape "$fleet"; then
			scraped=$now
		fi
	fi
	for s in prometheus collector grafana; do  # a service that exits, said once
		case " $exited " in *" $s "*) continue ;; esac
		if ! kill -0 "$(cat "$live/run/$s.pid" 2> /dev/null)" 2> /dev/null; then
			echo "$s exited at $(date -Is)"
			tail -20 "$live/run/$s.log"
			exited="$exited $s"
		fi
	done
done
echo "stopping at $(date -Is)"
"$stack" down
