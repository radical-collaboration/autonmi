"""The public API: what `autonmi` and each module export, and the names that runs keep on disk."""

import importlib
import importlib.metadata
import pkgutil

import pytest

import autonmi


def _modules() -> list[str]:
    """Every module of the package, but the `__main__` ones, which are commands."""
    names = ["autonmi"]
    for info in pkgutil.walk_packages(autonmi.__path__, "autonmi."):
        if not info.name.endswith(".__main__"):
            names.append(info.name)
    return names


@pytest.mark.parametrize("name", _modules())
def test_every_module_declares_what_it_exports_and_has_it(name):
    module = importlib.import_module(name)
    exported = module.__all__
    assert len(set(exported)) == len(exported), f"{name}.__all__ repeats a name"
    missing = [n for n in exported if not hasattr(module, n)]
    assert not missing, f"{name}.__all__ names what it lacks: {missing}"


def test_the_top_level_exports_what_a_mini_app_and_an_application_need():
    assert set(autonmi.__all__) == {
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
    }
    assert autonmi.__version__ == importlib.metadata.version("autonmi-py")


@pytest.mark.parametrize(
    "spec",
    [
        # the verifiers each run's MiniApp report names, so that wfMiniAPI.verify can check an old run
        "autonmi.assemble:verify_rows",
        "autonmi.assemble:simulations_match",
        "autonmi.assemble:fleet_calls_match",
        "autonmi.assemble:verify_vllm",
        "autonmi.assemble:tokens_match_the_servers",
        "autonmi.telemetry:verify_export",
        "autonmi.telemetry:verify_sampled_export",
        # a PopulationConfig.executor that configurations name
        "autonmi.pools:spawn_pool",
    ],
)
def test_the_names_runs_keep_on_disk_still_resolve(spec):
    module, _, name = spec.partition(":")
    assert callable(getattr(importlib.import_module(module), name))
    assert name in importlib.import_module(module).__all__
