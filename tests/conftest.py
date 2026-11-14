import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))  # fakes


@pytest.fixture
def anyio_backend():
    return "asyncio"  # the MCP pool is written for asyncio
