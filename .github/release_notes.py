"""Write a release's notes from CHANGELOG.md, and check that the tag names pyproject.toml's version.

Usage: `python .github/release_notes.py <tag> <repository> <notes file>`, from the repository's root, after
`python -m build` has written the wheel into `dist/`. The release workflow (.github/workflows/release.yml)
runs it. It prints `--prerelease` when the version is a pre-release (`0.1.0rc1`), and nothing otherwise.

A release's section in CHANGELOG.md is `## X.Y.Z - YYYY-MM-DD`; a pre-release of X.Y.Z takes the same
section, which may still read `## X.Y.Z - Unreleased`. It exits with a message when the tag is not `v` and
the version, or when the section is missing.
"""

import re
import sys
import tomllib
from pathlib import Path

from packaging.version import Version


def notes(tag: str, repository: str, pyproject: str, changelog: str, wheel: str) -> tuple[str, bool]:
    """Return the release's notes and whether it is a pre-release.

    Raises:
        ValueError: the tag does not name the version, or the changelog has no section for it.
    """
    version = tomllib.loads(pyproject)["project"]["version"]
    if tag != f"v{version}":
        raise ValueError(f"the tag {tag} is not v and pyproject.toml's version, {version}")
    release = Version(version)
    when = r"Unreleased|\d{4}-\d{2}-\d{2}" if release.is_prerelease else r"\d{4}-\d{2}-\d{2}"
    heading = rf"^## {re.escape(release.base_version)} - (?:{when})\n"
    section = re.search(rf"{heading}(.*?)(?=^## |\Z)", changelog, re.M | re.S)
    if section is None:
        dated = "Unreleased or a date" if release.is_prerelease else "a date, YYYY-MM-DD"
        raise ValueError(f"CHANGELOG.md has no section '## {release.base_version} - ' with {dated}")
    install = f"""\
Install, with the GitHub CLI while the repository is private:

```bash
gh release download {tag} --repo {repository} --pattern '*.whl' --pattern requirements.txt
pip install -r requirements.txt {wheel}
```

Dragon and RaDEX are not in the requirements: install them where you run under Dragon. The documentation
is `autonmi-{version}-docs.zip`: unzip it and open `index.html`.
"""
    return f"{install}\n{section[1].strip()}\n", release.is_prerelease


def main() -> None:
    """Write the notes file named on the command line, and print `--prerelease` for a pre-release."""
    tag, repository, out = sys.argv[1:]
    wheel = next(Path("dist").glob("*.whl")).name
    try:
        text, prerelease = notes(
            tag, repository, Path("pyproject.toml").read_text(), Path("CHANGELOG.md").read_text(), wheel
        )
    except ValueError as error:
        sys.exit(f"release_notes: {error}")
    Path(out).write_text(text)
    print("--prerelease" if prerelease else "")


if __name__ == "__main__":
    main()
