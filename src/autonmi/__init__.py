"""AUTONMI: populations of agents as nodes of an AsyncFlow application, on Flowgentic.

A mini-app is an AsyncFlow application: its script owns the engine, its telemetry and its graph.
AUTONMI adds populations of agents to that graph. Each population runs its agents on Flowgentic's
agent host and loop, with its own AsyncFlow engine for the agents' tasks, and writes its telemetry
into the run directory, where `autonmi.assemble` reads it back.

An application gives an `AgentDefinition`: how its agents decide, their tools, their knobs and
their checks. `autonmi.conformance.toy` holds two small ones, a scripted and a tool-calling one.
"""

from importlib.metadata import version

from autonmi.agent import AgentDefinition, AgentSpec, Check, PopulationContext, ToolAgent
from autonmi.calls import Calls
from autonmi.campaign import Campaign, CampaignConfig
from autonmi.population import PopulationConfig, PopulationResult
from autonmi.scripted import ScriptedAgent
from autonmi.telemetry import Telemetry

__version__ = version("autonmi-py")

__all__ = [
    "AgentDefinition",
    "AgentSpec",
    "Calls",
    "Campaign",
    "CampaignConfig",
    "Check",
    "PopulationConfig",
    "PopulationContext",
    "PopulationResult",
    "ScriptedAgent",
    "Telemetry",
    "ToolAgent",
    "__version__",
]
