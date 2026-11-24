"""The old name of jobs/autonmi_launch.py (autonmi-launch, as a script for `dragon -s`): says so, then
runs it. It goes away in a later release."""

import sys

print("warning: jobs/rascal_launch.py is now jobs/autonmi_launch.py", file=sys.stderr)

from autonmi.demo.launch.cli import main

raise SystemExit(main())
