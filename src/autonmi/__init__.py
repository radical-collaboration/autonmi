"""AUTONMI: populations of agents as nodes of an AsyncFlow application, on Flowgentic.

A mini-app is an AsyncFlow application: its script owns the engine, its telemetry and its graph.
AUTONMI adds populations of agents to that graph. Each population runs its agents on Flowgentic's
agent host and loop, with its own AsyncFlow engine for the agents' tasks, and writes its telemetry
into the run directory, where `autonmi.assemble` reads it back.

An application gives an `AgentDefinition`: how its agents decide, their tools, their knobs and
their checks. The synthetic screening benchmark is `autonmi.apps.screening`.

Experimental: the framework grows beside the demo (the `rascal` package), and replaces it once parity
holds.
"""

from autonmi.agent import AgentDefinition, AgentSpec, Check, PopulationContext, ToolAgent
from autonmi.campaign import Campaign, CampaignConfig

__all__ = [
    "AgentDefinition",
    "AgentSpec",
    "Campaign",
    "CampaignConfig",
    "Check",
    "PopulationContext",
    "ToolAgent",
]
