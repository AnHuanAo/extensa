#!/usr/bin/env python3
"""Unprofiled Extensa chat and long-context decode, optionally vs another Extensa build.

python3 tools/bench_suite.py --model MODEL --flags='--dflash DRAFT --kv-mode int4' \
  --version HEAD_SHA --quant NVFP4 --gpu 'RTX 5060 Laptop' --clocks 'SM MHz / memory MHz' \
  --baseline-bin OLD_BIN --baseline-version OLD_SHA --baseline-quant NVFP4

Supply actual hardware and version labels. Both binaries run locally on the
same hardware. Engine-specific EXTENSA_* overrides are cleared. Use --prompts
with a JSON array (creative x2, technical x2, coding x2) for historical replays.
The bundled texts reproduce the README mix, not the unpublished v0.7.3 inputs.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shlex
import statistics
import subprocess
import tempfile
from unittest.mock import patch

from bench_ab import RE_DECODE, RE_PREFILL

CHAT = [
    "Write a short story in which a lighthouse keeper receives a letter from tomorrow.",
    "Describe a city built inside a hollow tree through the eyes of a visiting musician.",
    "Explain how a database write-ahead log makes crash recovery possible. Give an example.",
    "Explain cache coherence and false sharing to a systems engineer with a concrete example.",
    "Write a Python function to merge two sorted linked lists. Include tests and complexity.",
    "Implement an LRU cache in C++20 with constant-time get and put. Include tests.",
]
NAMES = ["creative-1", "creative-2", "technical-1", "technical-2", "coding-1", "coding-2", "long"]
LONG = "".join(f"Record {i}: station reports normal pressure and clear skies.\n" for i in range(700))
LONG += "Summarize these observations and propose a validation algorithm for missing records."


def engine(binary, model, version, quant, flags, gpu, clocks, seed, ctx):
    labels = [binary, model, version, quant, gpu, clocks]
    if any(not x or not x.strip() or "\n" in x or "\r" in x for x in labels + [flags]):
        raise ValueError("provide binary, model, engine version, quant, GPU and clocks as single lines")
    extra = shlex.split(flags)
    fixed = ["--temp", "0.7", "--max-tokens", "256", "--seed", str(seed), "--ctx", str(ctx)]
    reserved = set(fixed[::2]) | {"--prompt", "--prompt-file", "--prompt-ids-file", "--profile", "--raw"}
    if reserved.intersection(extra):
        raise ValueError("flags must preserve unprofiled chat, seed, context and token budget")
    cmd = [binary, "generate", model, *extra, *fixed]
    config = (f"Extensa version={version} quant={quant} GPU={gpu} clocks={clocks} "
              f"flags={shlex.join(cmd)}")
    return cmd, config


def measure(cmd, path):
    env = {k: v for k, v in os.environ.items() if not k.startswith("EXTENSA_")}
    proc = subprocess.run([*cmd, "--prompt-file", str(path)], env=env, stdout=subprocess.DEVNULL,
                          stderr=subprocess.PIPE, text=True)
    pre, dec = RE_PREFILL.search(proc.stderr), RE_DECODE.search(proc.stderr)
    if proc.returncode or not pre or not dec:
        raise RuntimeError(f"missing telemetry or command failed: {proc.stderr[-1500:]}")
    return dict(prompt_tokens=int(pre[1]), prefill_tps=float(pre[3]),
                generated=int(dec[1]), decode_tps=float(dec[3]))


def suite(prompts, primary, baseline=None, runner=measure):
    if len(prompts) != 7 or not all(isinstance(p, str) and p.strip() for p in prompts):
        raise ValueError("six nonempty chat prompts and one long prompt required")
    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "prompt.txt"
        for name, prompt in zip(NAMES, prompts):
            data = prompt.encode()
            path.write_bytes(data)
            row = dict(name=name, sha256=hashlib.sha256(data).hexdigest(),
                       config=primary[1], result=runner(primary[0], path))
            if baseline:
                row.update(baseline_config=baseline[1], baseline=runner(baseline[0], path))
            rows.append(row)
    report = dict(rows=rows, prompts=prompts[:6])
    for key in ("result", "baseline"):
        if key in rows[0]:
            report[key + "_chat_mean_tps"] = statistics.mean(r[key]["decode_tps"] for r in rows[:6])
    return report


def markdown(report):
    baseline = "baseline" in report["rows"][0]
    lines = ["# Extensa decode", "", report["rows"][0]["config"], "",
             f"Chat inputs {report.get('chat_source', 'fixture')}, long input {report.get('long_source', 'fixture')}", "",
             "| Prompt | Input tokens | Output tokens | Decode tok/s |",
             "|---|---:|---:|---:|"]
    if baseline:
        lines[-2] += " Baseline in / out | Baseline tok/s | Baseline configuration |"
        lines[-1] += "---:|---:|---|"
    for row in report["rows"]:
        r = row["result"]
        line = f"| {row['name']} | {r['prompt_tokens']} | {r['generated']} | {r['decode_tps']:.2f} |"
        if baseline:
            b = row["baseline"]
            config = row["baseline_config"].replace("|", r"\|")
            line += f" {b['prompt_tokens']} / {b['generated']} | {b['decode_tps']:.2f} | {config} |"
        lines.append(line)
    lines.append(f"\nSix-chat mean {report['result_chat_mean_tps']:.2f} tok/s")
    if baseline:
        lines.append(f"\nBaseline six-chat mean {report['baseline_chat_mean_tps']:.2f} tok/s "
                     f"({report['rows'][0]['baseline_config']})")
    return "\n".join(lines) + "\n"


def self_test():
    args = ("model", "abc", "NVFP4", "--kv-mode int4", "test GPU", "2000/3000 MHz", 42, 16384)
    a, b = engine("new", *args), engine("old", *args)

    def fake(cmd, path):
        return dict(prompt_tokens=len(path.read_bytes()), generated=256,
                    decode_tps=5 if path.stat().st_size > 1000 else 10)

    telemetry = ("[extensa] prefill: 8406 tok in 2.53s (3322.5 tok/s, cache hit 28.4%)\n"
                 "[extensa] decode: 256 tok in 1.80s (142.22 tok/s | cache hit 78.0%)")
    with patch("subprocess.run", return_value=subprocess.CompletedProcess([], 0, stderr=telemetry)):
        assert measure(a[0], "input") == dict(prompt_tokens=8406, prefill_tps=3322.5,
                                               generated=256, decode_tps=142.22)
    try:
        engine("old", "model", "", *args[2:])
    except ValueError:
        pass
    else:
        raise AssertionError("missing version accepted")
    for baseline in (None, b):
        report = json.loads(json.dumps(suite(CHAT + [LONG], a, baseline, fake)))
        md = markdown(report)
        assert len(report["rows"]) == 7 and report["result_chat_mean_tps"] == 10
        assert "| long |" in md
        if baseline:
            assert all(row["baseline_config"] == b[1] for row in report["rows"])
            assert md.count(b[1]) == 8
            assert all(x in b[1] for x in ("abc", "NVFP4", "test GPU", "2000/3000 MHz", "--kv-mode int4"))
    print("PASS six chats + long probe, JSON, Markdown, inline baseline config and separate means")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--bin", default="./build/extensa")
    parser.add_argument("--flags", default="--kv-mode int4")
    for option in ("model", "version", "quant", "gpu", "clocks", "baseline-bin", "baseline-model",
                   "baseline-version", "baseline-quant", "baseline-flags"):
        parser.add_argument("--" + option)
    parser.add_argument("--ctx", type=int, default=131072)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--prompts", type=Path)
    parser.add_argument("--long-file", type=Path)
    parser.add_argument("--out", type=Path, default=Path("bench-suite"), help="JSON and Markdown output stem")
    args = parser.parse_args()
    if args.self_test:
        return self_test()
    hardware = (args.gpu, args.clocks, args.seed, args.ctx)
    try:
        primary = engine(args.bin, args.model, args.version, args.quant, args.flags, *hardware)
        baseline = None
        if args.baseline_bin:
            flags = args.flags if args.baseline_flags is None else args.baseline_flags
            baseline = engine(args.baseline_bin, args.baseline_model or args.model, args.baseline_version,
                              args.baseline_quant, flags, *hardware)
        chat = json.loads(args.prompts.read_text(encoding="utf-8")) if args.prompts else CHAT
        if not isinstance(chat, list):
            raise ValueError("--prompts requires a JSON array")
        long = args.long_file.read_text(encoding="utf-8") if args.long_file else LONG
        report = suite(chat + [long], primary, baseline)
    except (OSError, ValueError, RuntimeError) as exc:
        parser.error(str(exc))
    report.update(chat_source=str(args.prompts or "bundled-mix-v1"), long_source=str(args.long_file or "bundled-v1"))
    md = markdown(report)
    args.out.with_suffix(".json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    args.out.with_suffix(".md").write_text(md, encoding="utf-8")
    print(md, end="")


if __name__ == "__main__":
    main()
