#!/usr/bin/env python3
"""Report CUDA kernel resources. Gate only zero-to-nonzero STACK or LOCAL changes."""

import argparse
import contextlib
import io
import re
import subprocess
import sys
import tempfile
from pathlib import Path


def parse(dump):
    arch = name = None
    fields = {}
    lines = dump.splitlines()
    for index, line in enumerate(lines + [""]):
        header = re.match(r"\s*arch\s*[:=]\s*(sm_\w+)", line)
        function = re.match(r"\s*Function\s*:?\s+(.+?)\s*:\s*(.*)$", line)
        if header or function or index == len(lines):
            if name:
                if not arch or not {"STACK", "LOCAL"} <= fields.keys():
                    raise ValueError(f"Incomplete resource record for {name}")
                yield arch, name, fields
                name = None
            if header:
                arch = header[1]
            if function:
                name, line = function.groups()
                fields = {}
        if name:
            for field, value in re.findall(
                r"\b(REG|STACK|SHARED|LOCAL|SPILL[\w ]*)\s*[:=]\s*(\d+)", line.upper()
            ):
                fields[field.strip()] = int(value)


# nvcc names anonymous namespaces _GLOBAL__N__<8 hex>_<len>_<file>_...; the hash differs per checkout path.
ANON_NS = re.compile(r"_GLOBAL__N__[0-9a-f]{8}_")


def canonical(name):
    return ANON_NS.sub("_GLOBAL__N__H_", name)


def collect(dumps, toolkit):
    kernels = {}
    for dump in dumps:
        for arch, name, fields in parse(dump):
            # A symbol may be present in several objects. Keep the worst usage.
            usage = kernels.setdefault((arch, toolkit, canonical(name)), {})
            for field, value in fields.items():
                usage[field] = max(usage.get(field, 0), value)
    if not kernels:
        raise ValueError("No CUDA resource records found")
    return kernels


def write_baseline(path, kernels):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as out:
        print("# arch cuda STACK LOCAL function", file=out)
        for (arch, version, name), usage in sorted(kernels.items()):
            print(arch, version, usage["STACK"], usage["LOCAL"], name, file=out)


def read_baseline(path):
    baseline = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip() and not line.startswith("#"):
            arch, version, stack, local, name = line.split(maxsplit=4)
            baseline[arch, version, canonical(name)] = {"STACK": int(stack), "LOCAL": int(local)}
    return baseline


def report(kernels, path, waivers, report_only):
    if path and path.exists():
        baseline = read_baseline(path)
    else:
        print(f"No baseline ({path}), treating all nonzero usage as new.")
        baseline = {}
    patterns = []
    if waivers:
        for line in waivers.read_text(encoding="utf-8").splitlines():
            pattern = line.partition("#")[0].strip()
            if pattern:
                patterns.append(pattern)

    nonzero = new = waived = 0
    for key, usage in sorted(kernels.items()):
        arch, version, name = key
        if not (usage["STACK"] or usage["LOCAL"]):
            continue
        nonzero += 1
        old = baseline.get(key, {})
        changes = [f for f in ("STACK", "LOCAL") if usage[f] and not old.get(f)]
        label = "STACK/SPILL:"
        if changes:
            new += 1
            label = "NEW STACK/SPILL: " + "+".join(changes)
            if any(pattern in name for pattern in patterns):
                waived += 1
                label += " (waived)"
        print(label, arch, f"CUDA {version}", name,
              *(f"{k}:{v}" for k, v in sorted(usage.items())))
    print(f"{len(kernels)} kernels, {nonzero} nonzero STACK/LOCAL, "
          f"{new} new, {waived} waived, {new - waived} unwaived")
    return int(not report_only and new > waived)


def self_test():
    assert canonical("_ZN7extensa3ops49_GLOBAL__N__0b4efedb_16_gemv_cu_5c657c1e4kEv") == \
        canonical("_ZN7extensa3ops49_GLOBAL__N__74caa1fa_16_gemv_cu_5c657c1e4kEv"), "anonymous-namespace hash must normalize"
    cuda12 = """Fatbin elf code:
arch = sm_89
Resource usage:
 Common:
  GLOBAL:0
 Function _Z3foov:
  REG:32 STACK:8 SHARED:64 LOCAL:0 CONSTANT[0]:360
 Function _Z3barv:
  REG:16 STACK:0 SHARED:0 LOCAL:0
"""
    cuda13 = """arch = sm_120a
Resource usage:
 Function _Z3foov:
  REG:40 STACK:0 SHARED:1312 LOCAL:0 CONSTANT[0]:928 TEXTURE:0 SURFACE:0 SAMPLER:0
 Function _Z3bazv: REG:40 STACK:0
  SHARED:0 LOCAL:16 SPILL_STORES:4 SPILL LOADS:8
"""
    before = collect([cuda12], "12.8")
    before.update(collect([cuda13], "13.1"))
    foo = ("sm_89", "12.8", "_Z3foov")
    baz = before["sm_120a", "13.1", "_Z3bazv"]
    assert baz["SPILL_STORES"] == 4 and baz["SPILL LOADS"] == 8
    assert before[foo]["REG"] == 32 and before[foo]["SHARED"] == 64
    with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()) as log:
        path = Path(tmp) / "baseline.txt"
        waiver = Path(tmp) / "waivers.txt"
        assert report(before, path, None, True) == 0
        assert log.getvalue().count("NEW STACK/SPILL:") == 2
        write_baseline(path, before)
        assert read_baseline(path)[foo] == {"STACK": 8, "LOCAL": 0}
        before[foo].update(STACK=16, REG=80, SHARED=1024)
        assert report(before, path, None, False) == 0
        before[foo]["LOCAL"] = 4
        assert report(before, path, None, False) == 1
        assert report(before, path, None, True) == 0
        waiver.write_text("# comment\nfoo  # intentional\n", encoding="utf-8")
        assert report(before, path, waiver, False) == 0
        assert report(collect([cuda12], "13.1"), path, None, False) == 1
    print("check_kernel_resources: self-test passed")


def toolkit_version():
    output = subprocess.check_output(["nvcc", "--version"], text=True)
    match = re.search(r"release\s+(\d+\.\d+)", output)
    if not match:
        raise ValueError("Cannot determine CUDA version, supply --toolkit")
    return match[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", nargs="*")
    parser.add_argument("--cuobjdump", default="cuobjdump")
    parser.add_argument("--toolkit", help="CUDA release, e.g. 13.1 (default: nvcc --version)")
    parser.add_argument("--waivers", type=Path, help="One kernel substring # reason per line")
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--report-only", action="store_true")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--baseline", type=Path)
    mode.add_argument("--write-baseline", type=Path)
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return 0
    if not args.files:
        parser.error("Provide at least one CUDA binary or object")
    try:
        dumps = (subprocess.check_output([args.cuobjdump, "--dump-resource-usage", file],
                                         text=True) for file in args.files)
        kernels = collect(dumps, args.toolkit or toolkit_version())
        if args.write_baseline:
            write_baseline(args.write_baseline, kernels)
            print(f"Wrote {len(kernels)} kernels to {args.write_baseline}")
            return 0
        return report(kernels, args.baseline, args.waivers, args.report_only)
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        print(f"Kernel resource check failed: {error}", file=sys.stderr)
        return 0 if args.report_only else 2


if __name__ == "__main__":
    sys.exit(main())
