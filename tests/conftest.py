import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))  # fakes

from autonmi.demo import adopt_old_names

adopt_old_names()  # RASCAL_* settings (RASCAL_DRAGON_TEST=1, ...) still count, with a warning


@pytest.fixture(scope="session", autouse=True)
def _cwd_outside_the_checkout(tmp_path_factory):
    # RHAPSODY's sessions and AsyncFlow's engines made without a work_dir, as the demo's agent hosts
    # and the screening mini-app make theirs, write their directories into the working directory.
    # Session-scoped, so module-scoped fixtures that run a campaign start here too.
    with pytest.MonkeyPatch.context() as mp:
        mp.chdir(tmp_path_factory.mktemp("cwd"))
        yield


@pytest.fixture
def anyio_backend():
    return "asyncio"  # the MCP pool is written for asyncio
