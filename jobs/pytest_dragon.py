"""pytest, as a script for `dragon -s`."""

import sys

import pytest

sys.exit(pytest.main(sys.argv[1:]))
