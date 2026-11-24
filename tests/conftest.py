import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))  # fakes

from autonmi.demo import adopt_old_names

adopt_old_names()  # RASCAL_* settings (RASCAL_DRAGON_TEST=1, ...) still count, with a warning


@pytest.fixture
def anyio_backend():
    return "asyncio"  # the MCP pool is written for asyncio
