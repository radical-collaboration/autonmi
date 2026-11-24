"""AUTONMI: populations of agents as nodes of an AsyncFlow application, on Flowgentic.

A mini-app is an AsyncFlow application: its script owns the engine, its telemetry and its graph.
AUTONMI adds populations of agents to that graph. Each population runs its agents on Flowgentic's
agent host and loop, with its own AsyncFlow engine for the agents' tasks, and writes its telemetry
into the run directory, where `autonmi.assemble` reads it back.

An application gives an `AgentDefinition`: how its agents decide, their tools, their knobs and
their checks. `autonmi.conformance.toy` holds two small ones, a scripted and a tool-calling one.

Experimental: the framework grows beside the demo (`autonmi.demo`), and replaces it once parity
holds. The demo uses the framework's store, runtimes, tool service and model-server sampler
(`autonmi.store`, `autonmi.runtime`, `autonmi.toolservice`, `autonmi.vllm`), which need neither
Flowgentic 0.6.0 nor LangGraph; so the names below load only when they are used. In the demo's
environment (Flowgentic 0.5.1) `import autonmi` works, yet `autonmi.Campaign` raises: test for the
framework with `autonmi.campaign`'s import, not with `hasattr(autonmi, ...)`.
"""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING

if TYPE_CHECKING:  # for type checkers and editors; at run time each name loads when it is first used
    from autonmi.agent import AgentDefinition, AgentSpec, Check, PopulationContext, ToolAgent
    from autonmi.campaign import Campaign, CampaignConfig

_EXPORTS = {
    "AgentDefinition": "autonmi.agent",
    "AgentSpec": "autonmi.agent",
    "Check": "autonmi.agent",
    "PopulationContext": "autonmi.agent",
    "ToolAgent": "autonmi.agent",
    "Campaign": "autonmi.campaign",
    "CampaignConfig": "autonmi.campaign",
}

__all__ = [
    "AgentDefinition",
    "AgentSpec",
    "Campaign",
    "CampaignConfig",
    "Check",
    "PopulationContext",
    "ToolAgent",
]


def __getattr__(name: str):
    module = _EXPORTS.get(name)
    if module is None:
        raise AttributeError(f"module 'autonmi' has no attribute {name!r}")
    value = getattr(importlib.import_module(module), name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(_EXPORTS))
