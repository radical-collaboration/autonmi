"""What the tests share: the gates that skip them, and the runs they make.

The framework's tests need Flowgentic 0.6.0, AsyncFlow, wfMiniAPI and cloudpickle
(requirements-framework.txt): marked `framework`, they skip where any is missing. Tests marked
`dragon` skip unless `AUTONMI_DRAGON_TEST=1`. The helper modules in this directory (`fake_vllm`,
`recovery_toy`, `broken_toys`) import by name.
"""

import asyncio
import importlib.util
import json
import os
import subprocess
import sys
import uuid
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

FRAMEWORK_TESTS = {
    "test_autonmi.py",
    "test_autonmi_units.py",
    "test_conformance.py",
    "test_contract.py",
    "test_nodes.py",
    "test_recovery.py",
    "test_scripted.py",
}


def _missing(module: str) -> bool:
    try:
        return importlib.util.find_spec(module) is None
    except ModuleNotFoundError:
        return True


FRAMEWORK_MISSING = [
    m for m in ("flowgentic.loop", "flowgentic.telemetry", "wfMiniAPI.api", "radical.asyncflow", "cloudpickle")
    if _missing(m)
]  # fmt: skip


def pytest_collection_modifyitems(config, items):
    for item in items:
        if item.path.name in FRAMEWORK_TESTS:
            item.add_marker(pytest.mark.framework)
            if FRAMEWORK_MISSING:
                item.add_marker(pytest.mark.skip(reason=f"needs {FRAMEWORK_MISSING}"))
        if item.get_closest_marker("dragon") is not None:
            if os.environ.get("AUTONMI_DRAGON_TEST") != "1":
                item.add_marker(pytest.mark.skip(reason="needs Dragon on a node: set AUTONMI_DRAGON_TEST=1"))
            if item.get_closest_marker("timeout") is None:  # a run under Dragon starts a runtime of its own
                item.add_marker(pytest.mark.timeout(1800))


@pytest.fixture(scope="session", autouse=True)
def _cwd_outside_the_checkout(tmp_path_factory):
    # RHAPSODY's sessions and AsyncFlow's engines made without a work_dir write their directories
    # into the working directory. Session-scoped, so module-scoped fixtures start here too.
    with pytest.MonkeyPatch.context() as mp:
        mp.chdir(tmp_path_factory.mktemp("cwd"))
        yield


@pytest.fixture
def anyio_backend():
    return "asyncio"  # the MCP pool is written for asyncio


@pytest.fixture
def population(tmp_path):
    """Run a definition's agents as one population in this process, on a memory store of its own:
    `population(definition, run_dir=tmp_path, **settings)`, with `PopulationConfig`'s settings.
    Returns the population's result."""

    def run(definition, run_dir=None, **settings):
        from autonmi.population import PopulationConfig, run_population
        from autonmi.store import forget_store, open_store

        spec = f"memory:test-{uuid.uuid4().hex}"
        cfg = PopulationConfig(**{"stagger_interval_s": 0.0, **settings})
        specs = list(definition.agents())
        try:
            return asyncio.run(run_population(definition, 0, specs, run_dir or tmp_path, cfg, open_store(spec), spec))
        finally:
            forget_store(spec)

    return run


@pytest.fixture
def local_campaign():
    """Run a definition as a campaign in this process, on an engine of its own:
    `local_campaign(definition, where, check=False, **config)`, with `CampaignConfig`'s settings.
    The engine works in `where`, the run in `where/run`. The campaign leaves OpenTelemetry alone
    (`telemetry=None`), as the test process may already have it. Returns the campaign; what `run`
    raises, it raises, once the campaign and the engine are shut down."""

    def run(definition, where: Path, check: bool = False, **config):
        from concurrent.futures import ThreadPoolExecutor

        from radical.asyncflow import WorkflowEngine
        from rhapsody.backends import ConcurrentExecutionBackend

        from autonmi import Campaign, CampaignConfig
        from autonmi.population import PopulationConfig

        async def main():
            backend = await ConcurrentExecutionBackend(ThreadPoolExecutor(2))
            flow = await WorkflowEngine.create(backend=backend, work_dir=str(where))
            settings = {
                "telemetry": None,
                "cancel_grace_s": 10,
                "population": PopulationConfig(workers=2, stagger_interval_s=0.0),
                **config,
            }
            campaign = Campaign(flow, definition, CampaignConfig(run_dir=str(where / "run"), **settings))
            try:
                await campaign.start_services()
                try:
                    await campaign.run()
                    if check:
                        campaign.check()
                finally:
                    await campaign.stop_services()
                    await campaign.close()
            finally:
                await flow.shutdown()
            return campaign

        return asyncio.run(main())

    return run


@pytest.fixture
def dragon_report(tmp_path):
    """Run a script of this directory under Dragon: `dragon_report(script, mode, *args,
    launch=("-s",), cwd=tmp_path, timeout_s=600)` runs `python -m dragon *launch script mode REPORT
    *args`, and returns the report the script wrote to `tmp_path/<mode>.json`. `dragon` can exit 0
    when its head process failed, so the report decides: a report with an error fails the test."""

    def run(script: str, mode: str, *args: str, launch=("-s",), cwd: Path | None = None, timeout_s: float = 600):
        out = tmp_path / f"{mode}.json"
        env = {**os.environ, "PYTHONPATH": os.pathsep.join([str(HERE), os.environ.get("PYTHONPATH", "")])}
        command = [sys.executable, "-m", "dragon", *launch, str(HERE / script), mode, str(out), *args]
        subprocess.run(command, env=env, cwd=cwd or tmp_path, timeout=timeout_s, check=False)
        assert out.exists(), "the Dragon run wrote no report"
        report = json.loads(out.read_text())
        assert "error" not in report, report["error"]
        return report

    return run
