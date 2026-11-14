"""The agent's instructions."""

from rascal.config import Benchmark
from rascal.workflow.physics import D_RANGE, T_RANGE, Candidate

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
1. Call lookup_reference with the material's name.
2. Call simulate with the reference's synthesis_temperature_k and dopant_fraction.
3. Call analyze with the result_key that simulate returned.
4. If analyze says converged is false, call simulate with the temperature and doping in its \
"next" field, then analyze again. You may run at most {max_sims} simulations in all.
5. When analyze says converged is true, or after {max_sims} simulations, call report with the \
temperature, doping and score of the best analysis so far.
6. After report returns, reply with the single word DONE."""

TASK = "Candidate material: {cid}. Target property: {target}. Start now."

NUDGE = "You have not called report yet. Call report now with the temperature, doping and score of your best analysis."


def system_prompt(bench: Benchmark) -> str:
    return SYSTEM.format(t_lo=T_RANGE[0], t_hi=T_RANGE[1], d_lo=D_RANGE[0], d_hi=D_RANGE[1], max_sims=bench.max_sims)


def task_message(c: Candidate) -> str:
    return TASK.format(cid=c.cid, target=c.target)
