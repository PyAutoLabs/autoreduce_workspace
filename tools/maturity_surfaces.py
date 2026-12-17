"""
Generate the workspace's maturity status surfaces from PyAutoReduce's record.

The one maturity record is ``autoreduce/maturity.yaml`` in PyAutoReduce
(read through ``autoreduce.maturity``). This tool writes the text between
``<!-- maturity:start -->`` and ``<!-- maturity:end -->`` markers in:

- ``README.md``: the "Find Your Examples" table, with a Status column;
- ``scripts/<instrument>/README.md``: a one-sentence banner under the title;
- ``llms.txt``: one status line per instrument after the "Start here" list;
- ``scripts/start_here.py``: the "Find Your Instrument" table, one line per
  reduction, padded so it reads as plain text.

Nothing outside the markers is touched (markers are inserted on the first
``--write``). Never hand-edit the marked text: change the record and rerun.

The README table is built from ``TABLE`` below (one row per instrument, in
display order), never from the README's own rows, so a deleted or duplicated
row shows as drift. ``TABLE`` must name exactly the record's ``INSTRUMENTS``.
Every surface must hold exactly one marker pair; ``--check`` fails on a
missing, duplicated or unpaired marker.

Usage::

    python tools/maturity_surfaces.py --write   # regenerate
    python tools/maturity_surfaces.py --check   # exit 1 if any surface drifted

Tested by ``tools/test_maturity_surfaces.py`` (pytest).
"""

import argparse
import difflib
import re
import sys
from pathlib import Path

from autoreduce.maturity import INSTRUMENTS, maturity, render_banner, render_status_cell

ROOT = Path(__file__).resolve().parents[1]
START = "<!-- maturity:start -->"
END = "<!-- maturity:end -->"
BLOCK = re.compile(re.escape(START) + r"\n.*?" + re.escape(END), re.S)
SOURCE = "PyAutoReduce `autoreduce/maturity.yaml`"
LINK = "https://github.com/PyAutoLabs/autoreduce_workspace/tree/main/scripts/{folder}"

# The README "Find Your Examples" table, one row per instrument folder in
# display order: (folder, task text, link label). The Status column comes from
# the record. Add a row here when PyAutoReduce registers a new instrument.
TABLE = (
    ("hst_acs", "Reduce Hubble ACS imaging", "HST ACS"),
    ("hst_wfc3_uvis", "Reduce Hubble WFC3 ultraviolet or visible imaging", "HST WFC3 UVIS"),
    ("hst_wfc3_ir", "Reduce Hubble WFC3 infrared imaging", "HST WFC3 IR"),
    ("jwst_nircam", "Reduce James Webb NIRCam imaging", "JWST NIRCam"),
    ("keck_nirc2", "Reduce Keck adaptive-optics imaging", "Keck NIRC2"),
    ("alma", "Prepare ALMA interferometer data", "ALMA"),
    ("surveys", "Download survey images for visual context", "Survey cutouts"),
)


class SurfaceError(Exception):
    """A surface or the table inventory is malformed; regeneration cannot fix it."""


def _check_inventory(instruments) -> None:
    folders = [folder for folder, _, _ in TABLE]
    duplicated = sorted({f for f in folders if folders.count(f) > 1})
    missing = sorted(set(instruments) - set(folders))
    extra = sorted(set(folders) - set(instruments))
    if duplicated or missing or extra:
        raise SurfaceError(
            "tools/maturity_surfaces.py TABLE must hold exactly one row per record instrument: "
            f"duplicated {duplicated}, missing {missing}, not in the record {extra}"
        )


def _block(body: str) -> str:
    return f"{START}\n{body.rstrip()}\n{END}"


def _replace_or_insert(text: str, body: str, insert, name: str, allow_insert: bool) -> str:
    """
    Replace the one marked block, or (``allow_insert``, no markers at all)
    insert one with ``insert(text, block)``. Anything else is a SurfaceError.
    """
    n_start, n_end, n_block = text.count(START), text.count(END), len(BLOCK.findall(text))
    if n_start == n_end == n_block == 1:
        return BLOCK.sub(lambda _: _block(body), text)
    if n_start == n_end == 0:
        if allow_insert:
            return insert(text, _block(body))
        raise SurfaceError(f"{name}: no maturity marker pair (run --write to insert one)")
    raise SurfaceError(
        f"{name}: needs exactly one maturity marker pair, found {n_start} start, "
        f"{n_end} end, {n_block} complete block(s); remove the extras by hand"
    )


def readme(text: str, rows, allow_insert: bool = True) -> str:
    lines = ["| I want to… | Start here | Status |", "|---|---|---|"]
    for folder, task, label in TABLE:
        status = render_status_cell([r for r in rows if r.instrument == folder])
        lines.append(f"| {task} | [{label}]({LINK.format(folder=folder)}) | {status} |")

    def insert(text, block):
        start = text.index("| I want to… | Start here |")
        end = start
        for line in text[start:].splitlines(keepends=True):
            if not line.startswith("|"):
                break
            end += len(line)
        trailing = "\n" if text[end - 1] == "\n" else ""
        return text[:start] + block + trailing + text[end:]

    return _replace_or_insert(text, "\n".join(lines), insert, "README.md", allow_insert)


def folder_readme(text: str, instrument: str, rows, allow_insert: bool = True) -> str:
    body = f"> {render_banner(instrument, rows)}"

    def insert(text, block):
        lines = text.split("\n")
        title = next(i for i, line in enumerate(lines) if line.startswith("# "))
        return "\n".join(lines[: title + 1] + ["", block] + lines[title + 1 :])

    name = f"scripts/{instrument}/README.md"
    return _replace_or_insert(text, body, insert, name, allow_insert)


def llms(text: str, rows, allow_insert: bool = True) -> str:
    lines = [
        f"Maturity of each instrument folder (generated from {SOURCE}; "
        "\"proposed\" means not yet ruled by a human):",
        "",
    ]
    for instrument in INSTRUMENTS:
        cell = render_status_cell([r for r in rows if r.instrument == instrument])
        lines.append(f"- scripts/{instrument}: {cell}")

    def insert(text, block):
        anchor = text.index("## Start here")
        nxt = text.index("\n## ", anchor + 1)
        return text[:nxt] + "\n" + block + "\n" + text[nxt:]

    return _replace_or_insert(text, "\n".join(lines), insert, "llms.txt", allow_insert)


def start_here(text: str, rows) -> str:
    cells = [("Data", "Start here", "Reduction", "Stars", "Lensing")]
    for folder, _, label in TABLE:
        for row in (r for r in rows if r.instrument == folder):
            name = "all" if row.filter == "any" else f"{row.filter} {row.product}"
            path = f"`scripts/{folder}/start_here.py`"
            cells.append((label, path, name, row.bar1_stars.label, row.bar2_lensing.label))
    widths = [max(len(line[i]) for line in cells) for i in range(len(cells[0]))]
    cells.insert(1, tuple("-" * width for width in widths))
    body = "\n".join(
        "| " + " | ".join(cell.ljust(width) for cell, width in zip(line, widths)) + " |" for line in cells
    )
    # Never inserted: the script's own markers say where the table goes.
    return _replace_or_insert(text, body, None, "scripts/start_here.py", allow_insert=False)


def surfaces(root: Path = ROOT, allow_insert: bool = True) -> dict:
    """Return {path: (current text, expected text)} for every surface."""
    _check_inventory(INSTRUMENTS)
    rows = maturity()
    out = {}
    path = root / "README.md"
    text = path.read_text(encoding="utf-8")
    out[path] = (text, readme(text, rows, allow_insert))
    for instrument in INSTRUMENTS:
        path = root / "scripts" / instrument / "README.md"
        text = path.read_text(encoding="utf-8")
        out[path] = (text, folder_readme(text, instrument, rows, allow_insert))
    path = root / "llms.txt"
    text = path.read_text(encoding="utf-8")
    out[path] = (text, llms(text, rows, allow_insert))
    path = root / "scripts" / "start_here.py"
    text = path.read_text(encoding="utf-8")
    out[path] = (text, start_here(text, rows))
    return out


def main(argv=None, root: Path = ROOT) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--write", action="store_true", help="regenerate the surfaces")
    mode.add_argument("--check", action="store_true", help="exit 1 if a surface drifted")
    args = parser.parse_args(argv)

    try:
        expected_surfaces = surfaces(root, allow_insert=args.write)
    except SurfaceError as error:
        print(f"ERROR {error}")
        return 1

    drifted = []
    for path, (current, expected) in expected_surfaces.items():
        if current == expected:
            continue
        drifted.append(path)
        rel = path.relative_to(root)
        if args.write:
            path.write_text(expected, encoding="utf-8")
            print(f"wrote {rel}")
        else:
            print(f"DRIFT {rel}:")
            diff = difflib.unified_diff(
                current.splitlines(), expected.splitlines(), str(rel), "expected", n=0, lineterm=""
            )
            print("\n".join(list(diff)[:20]))

    if args.check and drifted:
        print(
            f"\n{len(drifted)} maturity surface(s) drifted from {SOURCE}. "
            "Do not hand-edit them: run python tools/maturity_surfaces.py --write."
        )
        return 1
    if args.check:
        print("maturity surfaces match the record")
    elif not drifted:
        print("maturity surfaces already up to date")
    return 0


if __name__ == "__main__":
    sys.exit(main())
