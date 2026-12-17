"""
Regression tests for ``tools/maturity_surfaces.py`` (PyAutoReduce#111, Astra finding 10).

Each test copies the generated surfaces into a temporary workspace, breaks one
of them the way a hand edit could, and checks that ``--check`` fails. Run with
``python -m pytest tools``.
"""

import shutil
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

import maturity_surfaces as ms  # noqa: E402


@pytest.fixture
def root(tmp_path):
    shutil.copy(ms.ROOT / "README.md", tmp_path / "README.md")
    shutil.copy(ms.ROOT / "llms.txt", tmp_path / "llms.txt")
    for instrument in ms.INSTRUMENTS:
        folder = tmp_path / "scripts" / instrument
        folder.mkdir(parents=True)
        shutil.copy(ms.ROOT / "scripts" / instrument / "README.md", folder / "README.md")
    shutil.copy(ms.ROOT / "scripts" / "start_here.py", tmp_path / "scripts" / "start_here.py")
    return tmp_path


def _edit(path, old, new):
    text = path.read_text(encoding="utf-8")
    assert old in text
    path.write_text(text.replace(old, new, 1), encoding="utf-8")


def _row(root, folder):
    lines = (root / "README.md").read_text(encoding="utf-8").splitlines()
    return next(line for line in lines if f"scripts/{folder})" in line) + "\n"


def test_clean_copy_passes(root):
    assert ms.main(["--check"], root=root) == 0


def test_deleted_row_fails(root):
    _edit(root / "README.md", _row(root, "hst_wfc3_ir"), "")
    assert ms.main(["--check"], root=root) == 1


def test_duplicate_row_fails(root):
    row = _row(root, "hst_acs")
    _edit(root / "README.md", row, row + row)
    assert ms.main(["--check"], root=root) == 1


def test_duplicate_marker_block_fails(root):
    path = root / "scripts" / "keck_nirc2" / "README.md"
    text = path.read_text(encoding="utf-8")
    block = text[text.index(ms.START) : text.index(ms.END) + len(ms.END)]
    path.write_text(text + "\n" + block + "\n", encoding="utf-8")
    assert ms.main(["--check"], root=root) == 1
    assert ms.main(["--write"], root=root) == 1  # --write refuses too, never "fixes" one block


def test_missing_markers_fail_check(root):
    _edit(root / "llms.txt", ms.START + "\n", "")
    assert ms.main(["--check"], root=root) == 1


def test_start_here_edit_fails_then_write_repairs(root):
    path = root / "scripts" / "start_here.py"
    before = path.read_text(encoding="utf-8")
    _edit(path, "| failed ", "| passed ")
    assert ms.main(["--check"], root=root) == 1
    assert ms.main(["--write"], root=root) == 0
    assert path.read_text(encoding="utf-8") == before


def test_start_here_missing_markers_fail(root):
    _edit(root / "scripts" / "start_here.py", ms.START + "\n", "")
    assert ms.main(["--check"], root=root) == 1
    assert ms.main(["--write"], root=root) == 1


def test_start_here_lists_every_reduction(root):
    text = (root / "scripts" / "start_here.py").read_text(encoding="utf-8")
    table = text[text.index(ms.START) : text.index(ms.END)]
    assert len([line for line in table.splitlines() if line.startswith("|")]) == len(ms.maturity()) + 2


def test_inventory_must_match_record(monkeypatch):
    monkeypatch.setattr(ms, "TABLE", ms.TABLE[:-1])
    with pytest.raises(ms.SurfaceError):
        ms._check_inventory(ms.INSTRUMENTS)
