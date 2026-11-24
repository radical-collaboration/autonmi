# Sourced by the job scripts: this cluster's settings, the environment, and the Dragon guard.
# shellcheck source=/dev/null
source "${AUTONMI_REPO:?set by jobs/submit}/jobs/local.env"
# shellcheck source=/dev/null
source "$AUTONMI_REPO/jobs/old_names.sh"
# shellcheck source=/dev/null
source "$AUTONMI_VENV/bin/activate"
export PYTHONPATH="$AUTONMI_REPO/src${AUTONMI_OVERLAY:+:$AUTONMI_OVERLAY}"
export LD_LIBRARY_PATH="${AUTONMI_CUDART:+$AUTONMI_CUDART:}${LD_LIBRARY_PATH:-}"
AUTONMI_COMMIT=$(git -C "$AUTONMI_REPO" rev-parse --short HEAD 2>/dev/null || cat "$AUTONMI_REPO/.git-commit" 2>/dev/null || echo unknown)
export AUTONMI_COMMIT
ulimit -n "$(ulimit -Hn)"

# One Dragon runtime per node: stop if another running job of ours on this node has "dragon" in its name.
dragon_guard() {
	local others
	others=$(squeue -u "$USER" -w "$(hostname -s)" -t RUNNING -h -o '%i %j' | awk -v me="$SLURM_JOB_ID" '$1 != me && $2 ~ /dragon/')
	if [ -n "$others" ]; then
		echo "another Dragon job of ours runs on this node: $others; stopping" >&2
		exit 3
	fi
}

# A Dragon runtime can leave files in /dev/shm. Remove ours from this job's lifetime, only when no
# other job of ours runs on the node.
shm_cleanup() {
	local since=$1 others
	others=$(squeue -u "$USER" -w "$(hostname -s)" -h -o %i | grep -vc "^$SLURM_JOB_ID$" || true)
	if [ "$others" -eq 0 ]; then
		find /dev/shm -maxdepth 1 -user "$USER" -newer "$since" -delete 2>/dev/null || true
	else
		echo "not cleaning /dev/shm: $others other job(s) of ours on this node"
	fi
}
