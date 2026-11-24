"""Generate the API reference: a page per public module of the framework, and its navigation.

Left out: the demo (`autonmi.demo`), whose modules are its own; the old package name (`rascal`);
private modules (`_name.py`) and `__main__.py`, which their package documents.
"""

from pathlib import Path

import mkdocs_gen_files

src = Path(__file__).parent.parent / "src"
nav = mkdocs_gen_files.Nav()

for path in sorted((src / "autonmi").rglob("*.py")):
    module = path.relative_to(src).with_suffix("")
    parts = module.parts
    if parts[:2] == ("autonmi", "demo") or (path.name.startswith("_") and path.name != "__init__.py"):
        continue
    if parts[-1] == "__init__":
        parts = parts[:-1]
        doc = Path(*parts, "index.md")
    else:
        doc = module.with_suffix(".md")
    nav[parts] = doc.as_posix()
    with mkdocs_gen_files.open(Path("api", doc), "w") as fd:
        fd.write(f"# {'.'.join(parts)}\n\n::: {'.'.join(parts)}\n")

with mkdocs_gen_files.open("api/SUMMARY.md", "w") as fd:
    fd.writelines(nav.build_literate_nav())
