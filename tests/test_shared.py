"""The demo's runtimes, store, tool service and model-server sampler are the framework's own objects
(`autonmi.runtime`, `autonmi.store`, `autonmi.toolservice`, `autonmi.vllm`), re-exported under the
demo's old names: one store registry, one class of each, whichever name a caller imports."""

import importlib

import pytest

SHARED = {
    "autonmi.demo.launch.runtime": ("autonmi.runtime", ("DragonRuntime", "LocalRuntime")),
    "autonmi.demo.store": ("autonmi.store", ("open_store", "forget_store", "MemoryStore")),
    "autonmi.demo.toolservice.service": ("autonmi.toolservice", ("service_main", "pack")),
    "autonmi.demo.toolservice.mcp_server": ("autonmi.toolservice", ("free_ports", "wait_port", "stop_servers")),
    "autonmi.demo.telemetry.vllm": ("autonmi.vllm", ("VllmSampler", "fetch", "parse")),
    "autonmi.demo.telemetry": ("autonmi.toolservice", ("percentiles",)),
}


@pytest.mark.parametrize("old", sorted(SHARED))
def test_the_demo_s_names_are_the_framework_s_objects(old):
    new, names = SHARED[old]
    try:
        demo = importlib.import_module(old)
    except ImportError as exc:  # the framework's environment may lack the demo's dependencies
        pytest.skip(f"{old} does not import here: {exc}")
    framework = importlib.import_module(new)
    for name in names:
        assert getattr(demo, name) is getattr(framework, name), f"{old}.{name}"


def test_one_store_registry():
    from autonmi.store import forget_store, open_store

    demo_store = pytest.importorskip("autonmi.demo.store")
    try:
        assert demo_store.open_store("memory:shared-test") is open_store("memory:shared-test")
    finally:
        forget_store("memory:shared-test")
