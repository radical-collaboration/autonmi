# The framework under Dragon on rust: the framework's venv (Flowgentic main, AsyncFlow, wfMiniAPI)
# with Dragon 0.15.0 from the demo's venv-gpu (a .pth), and the demo's overlay (RHAPSODY 2523ead,
# RaDEX 9f9b0df) first on the path. Source it in a job.
export FW_VENV=${FW_VENV:-$HOME/rascal-demo/mtu188-dragon-venv}
export FW_CODE=${FW_CODE:-$HOME/rascal-demo/rascal-mtu188-dragon}
export PYTHONPATH=$FW_CODE/src:$HOME/rascal-demo/overlay
export PATH=$FW_VENV/bin:$HOME/rascal-spike/venv-gpu/bin:$PATH   # Dragon runs dragon-config
export PY=$FW_VENV/bin/python
ulimit -n "$(ulimit -Hn)"
dragon_guard() { # stop if another Dragon job of ours runs on this node
  local others
  others=$(squeue -u "$USER" -w "$(hostname -s)" -t RUNNING -h -o '%i %j' | awk -v me="$SLURM_JOB_ID" '$1 != me && $2 ~ /dragon/')
  if [ -n "$others" ]; then echo "another Dragon job of ours runs here: $others; stopping" >&2; exit 3; fi
}
