"""
Generate the workspace's maturity status surfaces from PyAutoReduce's record.

The one maturity record is ``autoreduce/maturity.yaml`` in PyAutoReduce
(read through ``autoreduce.maturity``). This tool writes the text between
``<!-- maturity:start -->`` and ``<!-- maturity:end -->`` markers in:

- ``README.md``: the "Find Your Examples" table, with a Status column;
- ``scripts/<instrument>/README.md``: a one-sentence banner under the title;
- ``llms.txt``: one status line per instrument after the "Start here" list.

Nothing outside the markers is touched (markers are inserted on the first
``--write``). Never hand-edit the marked text: change the record and rerun.

Usage::

    python tools/maturity_surfaces.py --write   # regenerate
    python tools/maturity_surfaces.py --check   # exit 1 if any surface drifted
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


def _block(body: str) -> str:
    return f"{START}\n{body.rstrip()}\n{END}"


def _replace_or_insert(text: str, body: str, insert) -> str:
    """Replace the marked block, or insert one with ``insert(text, block)``."""
    block = _block(body)
    if BLOCK.search(text):
        return BLOCK.sub(lambda _: block, text, count=1)
    return insert(text, block)


def _table_rows(text: str) -> list:
    """Return (task, link) pairs from the Find Your Examples table."""
    match = BLOCK.search(text)
    if match:
        lines = match.group(0).splitlines()
    else:
        start = text.index("| I want to… | Start here |")
        lines = []
        for line in text[start:].splitlines():
            if not line.startswith("|"):
                break
            lines.append(line)
    rows = []
    for line in lines:
        if not line.startswith("|") or line.startswith("| I want to") or line.startswith("|---"):
            continue
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        rows.append((cells[0], cells[1]))
    return rows


def readme(text: str, rows) -> str:
    lines = ["| I want to… | Start here | Status |", "|---|---|---|"]
    for task, link in _table_rows(text):
        folder = re.search(r"scripts/([a-z0-9_]+)", link).group(1)
        status = render_status_cell([r for r in rows if r.instrument == folder])
        lines.append(f"| {task} | {link} | {status} |")

    def insert(text, block):
        start = text.index("| I want to… | Start here |")
        end = start
        for line in text[start:].splitlines(keepends=True):
            if not line.startswith("|"):
                break
            end += len(line)
        trailing = "\n" if text[end - 1] == "\n" else ""
        return text[:start] + block + trailing + text[end:]

    return _replace_or_insert(text, "\n".join(lines), insert)


def folder_readme(text: str, instrument: str, rows) -> str:
    body = f"> {render_banner(instrument, rows)}"

    def insert(text, block):
        lines = text.split("\n")
        title = next(i for i, line in enumerate(lines) if line.startswith("# "))
        return "\n".join(lines[: title + 1] + ["", block] + lines[title + 1 :])

    return _replace_or_insert(text, body, insert)


def llms(text: str, rows) -> str:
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

    return _replace_or_insert(text, "\n".join(lines), insert)


def surfaces() -> dict:
    """Return {path: (current text, expected text)} for every surface."""
    rows = maturity()
    out = {}
    path = ROOT / "README.md"
    text = path.read_text(encoding="utf-8")
    out[path] = (text, readme(text, rows))
    for instrument in INSTRUMENTS:
        path = ROOT / "scripts" / instrument / "README.md"
        text = path.read_text(encoding="utf-8")
        out[path] = (text, folder_readme(text, instrument, rows))
    path = ROOT / "llms.txt"
    text = path.read_text(encoding="utf-8")
    out[path] = (text, llms(text, rows))
    return out


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--write", action="store_true", help="regenerate the surfaces")
    mode.add_argument("--check", action="store_true", help="exit 1 if a surface drifted")
    args = parser.parse_args(argv)

    drifted = []
    for path, (current, expected) in surfaces().items():
        if current == expected:
            continue
        drifted.append(path)
        rel = path.relative_to(ROOT)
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
