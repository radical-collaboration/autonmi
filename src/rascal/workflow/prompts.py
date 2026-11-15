"""The agent's instructions."""

from rascal.config import Benchmark
from rascal.workflow.physics import D_RANGE, T_RANGE, Candidate, reference

SYSTEM = """You are a materials-screening agent. You optimize the synthesis conditions of one candidate \
material: the temperature in kelvin ({t_lo:.0f} to {t_hi:.0f}) and the dopant fraction ({d_lo} to {d_hi}). \
The goal is the highest score for the target property.

Tools:
- lookup_reference(material): reference data for the material, with suggested starting conditions.
- simulate(temperature, doping): runs a simulation and returns a result_key.
- analyze(result_key): scores a simulation's result, says whether the score has converged, and \
suggests the next conditions.
- report(temperature, doping, score): records your final answer.

Follow these steps exactly, calling one tool at a time:
{steps}"""

STEPS = [
    "Call analyze with the result_key that simulate returned.",
    'If analyze says converged is false, call simulate with the temperature and doping in its "next" field, '
    "then analyze again. You may run at most {max_sims} simulations in all.",
    "When analyze says converged is true, or after {max_sims} simulations, call report with the temperature, "
    "doping and score of the best analysis so far.",
    "After report returns, reply with the single word DONE.",
]
START = {
    0: ["Call simulate with the starting conditions given in the task."],
    1: [
        "Call lookup_reference with the material's name.",
        "Call simulate with the reference's synthesis_temperature_k and dopant_fraction.",
    ],
}
START_MANY = [
    "Call lookup_reference with the material's name, {n} times in all, one call at a time.",
    "Call simulate with the last reference's synthesis_temperature_k and dopant_fraction.",
]

TASK = "Candidate material: {cid}. Target property: {target}. Start now."
TASK_WITH_START = (
    "Candidate material: {cid}. Target property: {target}. "
    "Starting conditions: temperature {t} K, dopant fraction {d}. Start now."
)

NUDGE = "You have not called report yet. Call report now with the temperature, doping and score of your best analysis."


def system_prompt(bench: Benchmark) -> str:
    """The workflow's steps, for `bench.lookup_calls` MCP look-ups (with one, M1's prompt exactly)."""
    n = bench.lookup_calls
    start = START.get(n) or [s.format(n=n) for s in START_MANY]
    steps = "\n".join(f"{i}. {s.format(max_sims=bench.max_sims)}" for i, s in enumerate(start + STEPS, 1))
    return SYSTEM.format(t_lo=T_RANGE[0], t_hi=T_RANGE[1], d_lo=D_RANGE[0], d_hi=D_RANGE[1], steps=steps)


def task_message(c: Candidate, bench: Benchmark) -> str:
    if bench.lookup_calls == 0:
        t, d = reference(c, bench)
        return TASK_WITH_START.format(cid=c.cid, target=c.target, t=t, d=d)
    return TASK.format(cid=c.cid, target=c.target)
