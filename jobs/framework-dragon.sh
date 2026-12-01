#!/bin/bash
# The framework's tests with Dragon on one node, then the conformance kit's Dragon run on the two toys,
# and on the two whose agents call each other where a2a-hpc is installed (requirements-calls.txt).
# Submit with `jobs/submit framework-dragon [sbatch options] [-- pytest options]`; 32 CPUs and 30
# minutes are enough. Writes AUTONMI_RUNS/framework-dragon-JOB/: `pytest.out`, and the kit's run
# directories with their `conformance.json` and `kit-*.out`. Exits 0 when every step passes.
#
# The tests start their own Dragon runtimes, so this script runs outside `dragon`. Each step ends by
# its own timeout, before the job's time limit: a Dragon runtime that Slurm kills can leave processes
# and /dev/shm files behind. Dragon's cleanup after an abnormal exit can also start an NVIDIA MPS
# control daemon, which outlives the job; the script quits any of ours when it ends.
set -u
# shellcheck source=/dev/null
source "${AUTONMI_REPO:?set by jobs/submit}/jobs/env.sh"
dragon_guard
out=$AUTONMI_RUNS/framework-dragon-$SLURM_JOB_ID
mkdir -p "$out"
since=$out/.since
touch "$since"
end_s=$(date -d "$(squeue -h -j "$SLURM_JOB_ID" -o %e)" +%s)
export AUTONMI_DRAGON_TEST=1

finish() {
	if pgrep -u "$USER" -x nvidia-cuda-mps >/dev/null; then echo quit | timeout 10 nvidia-cuda-mps-control; fi
	shm_cleanup "$since"
	rm -f "$since"
}
trap finish EXIT

status=0
step() { # NAME COMMAND...: run COMMAND in $out, its output in NAME.out, ending 120 s before the job's limit
	local name=$1 left
	shift
	left=$((end_s - 120 - $(date +%s)))
	if [ "$left" -lt 60 ]; then
		echo "$name: skipped, $left s left"
		status=1
		return
	fi
	echo "$name: starting $(date -Is), at most $left s"
	(cd "$out" && timeout -k 30 "$left" "$@") </dev/null >"$out/$name.out" 2>&1
	local rc=$?
	tail -3 "$out/$name.out"
	echo "$name: exited $rc"
	[ "$rc" -eq 0 ] || status=$rc
}

echo "job $SLURM_JOB_ID on $(hostname -s), $(date -Is), commit $AUTONMI_COMMIT, into $out"
step pytest python -m pytest -p no:cacheprovider -rs --basetemp="$out/pytest" --rootdir="$AUTONMI_REPO" \
	"$AUTONMI_REPO/tests" "$@"
step kit-toy python -m autonmi.conformance autonmi.conformance.toy:definition --dragon on --stable result \
	--run-dir "$out/kit-toy"
step kit-tool python -m autonmi.conformance autonmi.conformance.toy:tool_definition --dragon on --stable result \
	--script "$AUTONMI_REPO/examples/miniapp.py" --run-dir "$out/kit-tool"
if python -c "import a2a_hpc.api" 2>/dev/null; then
	step kit-calling python -m autonmi.conformance autonmi.conformance.toy:calling_definition --dragon on \
		--stable result --run-dir "$out/kit-calling"
	step kit-calling-tool python -m autonmi.conformance autonmi.conformance.toy:calling_tool_definition --dragon on \
		--stable result --run-dir "$out/kit-calling-tool"
else
	echo "kit-calling, kit-calling-tool: skipped, no a2a-hpc here"
fi
exit $status
