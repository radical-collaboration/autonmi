"""AUTONMI's demo: LangGraph agents at HPC scale on RHAPSODY, RaDEX and Dragon.

It was the `rascal` package until 25 Nov 2026; `import rascal` still works, with a warning
(`src/rascal`). Its settings are environment variables named `AUTONMI_*`. The old names, `RASCAL_*`,
still work too: importing this package sets each `AUTONMI_<X>` that is unset from `RASCAL_<X>`, with a
warning, so that the demo's code and the processes it starts read the new names only.
"""

import os
import warnings

__version__ = "0.1.0"


def adopt_old_names(environ=os.environ) -> list[str]:
    """Set each unset `AUTONMI_<X>` in `environ` from `RASCAL_<X>`; the old names it read."""
    old = sorted(k for k in environ if k.startswith("RASCAL_") and "AUTONMI_" + k[len("RASCAL_") :] not in environ)
    for k in old:
        environ["AUTONMI_" + k[len("RASCAL_") :]] = environ[k]
    if old:
        warnings.warn(
            f"the demo's settings are now named AUTONMI_*: read {', '.join(old)} under the new names; rename them",
            FutureWarning,
            stacklevel=2,
        )
    return old


adopt_old_names()
