"""The demo's old package name: `rascal` is `autonmi.demo` since 25 Nov 2026.

`import rascal.<module>` (and `from rascal.<module> import ...`, `python -m rascal.<module>`) gives
the module `autonmi.demo.<module>` itself, the same object, so that state, classes and pickles are
shared with code that already uses the new name. Importing it warns once. The old name goes away in
a later release: import `autonmi.demo` instead.
"""

from __future__ import annotations

import importlib
import importlib.abc
import importlib.util
import sys
import warnings

_OLD, _NEW = "rascal", "autonmi.demo"

warnings.warn(
    "the rascal package is now autonmi.demo: import autonmi.demo.<module> instead of rascal.<module>",
    FutureWarning,
    stacklevel=2,
)


def _new_name(name: str) -> str:
    return _NEW + name[len(_OLD) :]


class _Alias(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    """Finds `rascal.<module>` as `autonmi.demo.<module>`, and loads it as that very module."""

    def find_spec(self, name, path=None, target=None):
        if not name.startswith(_OLD + "."):
            return None
        real = importlib.util.find_spec(_new_name(name))
        if real is None:
            return None
        return importlib.util.spec_from_loader(  # origin: the file, for `python -m` (its argv[0])
            name, self, origin=real.origin, is_package=real.submodule_search_locations is not None
        )

    def create_module(self, spec):
        module = importlib.import_module(_new_name(spec.name))
        spec.loader_state = module.__spec__  # the import system replaces it next: exec_module puts it back
        return module

    def exec_module(self, module):
        module.__spec__ = module.__spec__.loader_state

    # for `python -m rascal.<module>` (runpy reads the code through the loader)
    def get_code(self, fullname):
        real = importlib.util.find_spec(_new_name(fullname))
        return real.loader.get_code(real.name)

    def is_package(self, fullname):
        real = importlib.util.find_spec(_new_name(fullname))
        return real.submodule_search_locations is not None


if not any(isinstance(f, _Alias) for f in sys.meta_path):
    sys.meta_path.insert(0, _Alias())

from autonmi.demo import __version__

__all__ = ["__version__"]
