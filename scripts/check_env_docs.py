#!/usr/bin/env python3
"""Check that every EXTENSA_* environment variable read in src/ and include/ is documented.

Scans C/C++/CUDA sources for string-literal env reads such as
  std::getenv("EXTENSA_FOO")   read_toggle("EXTENSA_BAR", ...)
and compares them with the keys documented in docs/ENV.md (a key counts as
documented when it appears in backticks, e.g. `EXTENSA_FOO`).

Exit 0 when the two sets match; exit 1 when a key is read but undocumented, or
documented but no longer read (stale). Zero dependencies.

Usage:
  python3 -B scripts/check_env_docs.py [--root DIR] [--list]
  python3 -B scripts/check_env_docs.py --self-test
"""
from __future__ import annotations

import argparse
import contextlib
import io
import re
import sys
import tempfile
from pathlib import Path

SCAN_DIRS = ("src", "include")
SOURCE_EXTS = {".c", ".cc", ".cpp", ".cxx", ".h", ".hh", ".hpp", ".cu", ".cuh", ".inl"}
# A call whose name is getenv or ends in env/toggle, with a literal EXTENSA_* first argument.
READ_RE = re.compile(r'\b(?:std::)?(?:\w*getenv|read_toggle|\w*_env\w*)\s*\(\s*"(EXTENSA_[A-Z0-9_]+)"')
DOC_RE = re.compile(r"`(EXTENSA_[A-Z0-9_]+)`")


def scan_sources(root: Path) -> dict[str, list[str]]:
    """Return {key: [relative file paths]} for every literal EXTENSA_* env read."""
    found: dict[str, set[str]] = {}
    for d in SCAN_DIRS:
        base = root / d
        if not base.is_dir():
            continue
        for p in sorted(base.rglob("*")):
            if p.suffix not in SOURCE_EXTS or not p.is_file():
                continue
            text = p.read_text(encoding="utf-8", errors="replace")
            for m in READ_RE.finditer(text):
                found.setdefault(m.group(1), set()).add(p.relative_to(root).as_posix())
    return {k: sorted(v) for k, v in sorted(found.items())}


def documented_keys(doc: Path) -> set[str]:
    if not doc.is_file():
        return set()
    return set(DOC_RE.findall(doc.read_text(encoding="utf-8")))


def check(root: Path, list_keys: bool = False) -> int:
    doc = root / "docs" / "ENV.md"
    reads = scan_sources(root)
    docs = documented_keys(doc)
    missing = sorted(set(reads) - docs)
    stale = sorted(docs - set(reads))
    if list_keys:
        for k, files in reads.items():
            print(f"{k}\t{', '.join(files)}")
    if not doc.is_file():
        print(f"FAIL: {doc} not found", file=sys.stderr)
        return 1
    for k in missing:
        print(f"FAIL: {k} is read in {', '.join(reads[k])} but not documented in docs/ENV.md", file=sys.stderr)
    for k in stale:
        print(f"FAIL: {k} is documented in docs/ENV.md but no longer read in src/ or include/", file=sys.stderr)
    if missing or stale:
        print(f"FAIL: {len(missing)} undocumented, {len(stale)} stale ({len(reads)} keys read)", file=sys.stderr)
        return 1
    print(f"PASS: {len(reads)} EXTENSA_* env keys read in src/ + include/, all documented in docs/ENV.md")
    return 0


def _quiet_check(root: Path) -> int:
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        return check(root)


def self_test() -> int:
    with tempfile.TemporaryDirectory(prefix="check_env_docs_") as td:
        root = Path(td)
        (root / "src").mkdir()
        (root / "include").mkdir()
        (root / "docs").mkdir()
        (root / "src" / "a.cpp").write_text(
            'const char* a = std::getenv("EXTENSA_ALPHA");\n'
            'bool b = read_toggle("EXTENSA_BETA", false);\n'
            'auto c = parse_mode(std::getenv( "EXTENSA_GAMMA" ));\n'
            'std::string d = "env_key = \\"EXTENSA_NOT_A_READ\\"";\n'  # string mention, not a read
            '#define EXTENSA_MACRO 1\n'
        )
        (root / "include" / "b.cuh").write_text('if (getenv("EXTENSA_DELTA")) {}\n')
        (root / "src" / "skip.txt").write_text('getenv("EXTENSA_IGNORED")\n')
        reads = scan_sources(root)
        assert set(reads) == {"EXTENSA_ALPHA", "EXTENSA_BETA", "EXTENSA_GAMMA", "EXTENSA_DELTA"}, reads
        assert reads["EXTENSA_DELTA"] == ["include/b.cuh"], reads

        doc = root / "docs" / "ENV.md"
        assert _quiet_check(root) == 1, "missing ENV.md must fail"
        doc.write_text("| `EXTENSA_ALPHA` | x |\n| `EXTENSA_BETA` | x |\n| `EXTENSA_GAMMA` | x |\n")
        assert _quiet_check(root) == 1, "undocumented EXTENSA_DELTA must fail"
        doc.write_text(doc.read_text() + "| `EXTENSA_DELTA` | x |\n")
        assert _quiet_check(root) == 0, "complete docs must pass"
        doc.write_text(doc.read_text() + "| `EXTENSA_REMOVED` | x |\n")
        assert _quiet_check(root) == 1, "stale documented key must fail"
    print("PASS: self-test (scan, undocumented, stale, missing-doc cases)")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, default=Path(__file__).resolve().parent.parent, help="repository root")
    ap.add_argument("--list", action="store_true", help="print every key read and its source files")
    ap.add_argument("--self-test", action="store_true", help="run built-in tests in a temp dir")
    args = ap.parse_args()
    if args.self_test:
        return self_test()
    return check(args.root, args.list)


if __name__ == "__main__":
    sys.exit(main())
