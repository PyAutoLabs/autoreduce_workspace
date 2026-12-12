"""
Fail if any workspace script imports autolens, autogalaxy or autofit.

The workspace shows how to reduce data with PyAutoReduce. It may load and
inspect the products with autoarray (and autonerves), but it never imports a
modelling library (rule R2 of the data-reduction epic, PyAutoReduce#102).
Modelling these datasets is the job of autolens_workspace and
autogalaxy_workspace, which the scripts point to in prose.

The check parses every Python file in the repository (output/ and cache/
excluded) and finds imports at any depth, including ones inside functions or
try/except guards. Run from anywhere:

    python config/build/check_imports.py

Exit 0 when clean, 1 with one line per offending import otherwise.
"""

import ast
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

BANNED = ("autolens", "autogalaxy", "autofit")

SKIPPED_DIRS = {".git", "output", "cache", "__pycache__"}


def python_files(root: Path):
    for path in sorted(root.rglob("*.py")):
        if not SKIPPED_DIRS.intersection(path.relative_to(root).parts):
            yield path


def banned_imports(source: str) -> list:
    """Return (line, module) for every banned import in ``source``."""
    found = []
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            modules = [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            modules = [node.module]
        else:
            continue
        for module in modules:
            if module.split(".")[0] in BANNED:
                found.append((node.lineno, module))
    return found


def self_test() -> None:
    """The detector catches each banned form and lets autoarray through."""
    assert [m for _, m in banned_imports("import autolens as al")] == ["autolens"]
    assert [m for _, m in banned_imports("from autogalaxy import Galaxy")] == ["autogalaxy"]
    guarded = "try:\n    import autofit.plot\nexcept ImportError:\n    pass"
    assert [m for _, m in banned_imports(guarded)] == ["autofit.plot"]
    assert banned_imports("import autoarray as aa\nimport autonerves\nimport autoreduce") == []


def main() -> int:
    self_test()
    files = list(python_files(ROOT))
    offenders = [
        f"{path.relative_to(ROOT)}:{line}: import {module}"
        for path in files
        for line, module in banned_imports(path.read_text(encoding="utf-8"))
    ]
    if offenders:
        print(
            "autoreduce_workspace must not import autolens, autogalaxy or autofit "
            "(PyAutoReduce#102). Load products with autoarray instead:"
        )
        print("\n".join(offenders))
        return 1
    print(f"No modelling imports in {len(files)} Python files.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
