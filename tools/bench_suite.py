#!/usr/bin/env python3
"""Unprofiled Extensa chat and long-context decode, optionally vs another Extensa build.

python3 tools/bench_suite.py --model MODEL --flags='--dflash DRAFT --kv-mode int4' \
  --version HEAD_SHA --quant NVFP4 --gpu 'RTX 5060 Laptop' --clocks 'SM MHz / memory MHz' \
  --baseline-bin OLD_BIN --baseline-version OLD_SHA --baseline-quant NVFP4

Supply actual hardware and version labels. Both binaries run locally on the
same hardware. Engine-specific EXTENSA_* overrides are cleared. Use --prompts
with a JSON array of six prompts (creative x2, technical x2, coding x2) or a
manifest object like tools/suites/chat_6prompt.json; manifest per-prompt seeds
are applied, and manifest generation settings are validated against the pinned
harness with missing flags auto-populated.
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
    prefix = f"Extensa version={version} quant={quant} GPU={gpu} clocks={clocks} "
    return cmd, prefix + f"flags={shlex.join(cmd)}", prefix


def reseed(engine_result, seed):
    """Return (cmd, config) for one run with an explicit sampling seed."""
    cmd, _, prefix = engine_result
    cmd = list(cmd)
    cmd[cmd.index("--seed") + 1] = str(seed)
    return cmd, prefix + "flags=" + shlex.join(cmd)


def parse_prompts(data, ctx):
    """Normalize --prompts JSON into six {name, prompt, seed} entries plus manifest metadata.

    Accepts the bare six-string array or a manifest object (chat_6prompt.json
    style) whose prompts carry per-prompt ids and seeds. Manifest generation
    settings must match what this harness pins; mismatches are errors.
    """
    if isinstance(data, list):
        if len(data) != 6 or not all(isinstance(p, str) and p.strip() for p in data):
            raise ValueError("--prompts array requires six nonempty prompt strings")
        return [dict(name=n, prompt=p, seed=None) for n, p in zip(NAMES, data)], None
    if not isinstance(data, dict) or not isinstance(data.get("prompts"), list):
        raise ValueError("--prompts requires a JSON array or a manifest object with a prompts array")
    manifest = data
    prompts = manifest["prompts"]
    if len(prompts) != 6:
        raise ValueError("manifest requires exactly six chat prompts")
    entries = []
    for item in prompts:
        if (not isinstance(item, dict) or not isinstance(item.get("id"), str)
                or not item["id"].strip() or not isinstance(item.get("prompt"), str)
                or not item["prompt"].strip() or isinstance(item.get("seed"), bool)
                or not isinstance(item.get("seed"), int) or item["seed"] < 0):
            raise ValueError("manifest prompts require nonempty id, prompt and a nonnegative integer seed")
        entries.append(dict(name=item["id"], prompt=item["prompt"], seed=item["seed"]))
    for key, pinned in (("temperature", 0.7), ("max_tokens", 256), ("ctx", ctx)):
        if key in manifest and manifest[key] != pinned:
            raise ValueError(f"manifest {key} {manifest[key]!r} does not match harness {pinned!r}")
    for key in ("kv_mode", "effort"):
        if key in manifest and (not isinstance(manifest[key], str) or not manifest[key].strip()):
            raise ValueError(f"manifest {key} must be a nonempty string")
    return entries, manifest


def resolve_manifest_flags(flags, manifest):
    """Resolve manifest-declared kv_mode/effort against the operator's flags.

    Missing flags are populated from the manifest so the canonical suite runs
    without extra --flags. Conflicting values are errors, and a flag repeated
    in --flags is rejected because the engine would silently use the last one.
    """
    extra = shlex.split(flags)
    for key, flag_name in (("kv_mode", "--kv-mode"), ("effort", "--effort")):
        if key not in manifest:
            continue
        want = manifest[key]
        hits = [i for i, tok in enumerate(extra) if tok == flag_name]
        if len(hits) > 1:
            raise ValueError(f"{flag_name} appears {len(hits)} times in flags; "
                             "the engine uses the last value; pass it once")
        if hits:
            idx = hits[0]
            if idx + 1 >= len(extra) or extra[idx + 1].startswith("--"):
                raise ValueError(f"{flag_name} in flags has no value")
            got = extra[idx + 1]
            if got != want:
                raise ValueError(f"manifest {key}={want!r} does not match --flags "
                                 f"({flag_name} {got!r})")
        else:
            extra += [flag_name, str(want)]
    return shlex.join(extra)


def measure(cmd, path):
    env = {k: v for k, v in os.environ.items() if not k.startswith("EXTENSA_")}
    proc = subprocess.run([*cmd, "--prompt-file", str(path)], env=env, stdout=subprocess.DEVNULL,
                          stderr=subprocess.PIPE, text=True)
    pre, dec = RE_PREFILL.search(proc.stderr), RE_DECODE.search(proc.stderr)
    if proc.returncode or not pre or not dec:
        raise RuntimeError(f"missing telemetry or command failed: {proc.stderr[-1500:]}")
    return dict(prompt_tokens=int(pre[1]), prefill_tps=float(pre[3]),
                generated=int(dec[1]), decode_tps=float(dec[3]))


def suite(entries, primary, baseline=None, runner=measure):
    if (len(entries) != 7 or not all(isinstance(e, dict) and isinstance(e.get("name"), str)
                                     and e["name"].strip() and isinstance(e.get("prompt"), str)
                                     and e["prompt"].strip() for e in entries)):
        raise ValueError("six nonempty chat prompts and one long prompt required")
    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "prompt.txt"
        for entry in entries:
            cmd, config = primary[:2]
            seed = entry.get("seed")
            if seed is not None:
                cmd, config = reseed(primary, seed)
            data = entry["prompt"].encode()
            path.write_bytes(data)
            row = dict(name=entry["name"], sha256=hashlib.sha256(data).hexdigest(),
                       seed=seed, config=config, result=runner(cmd, path))
            if baseline:
                bcmd, bconfig = baseline[:2]
                if seed is not None:
                    bcmd, bconfig = reseed(baseline, seed)
                row.update(baseline_config=bconfig, baseline=runner(bcmd, path))
            rows.append(row)
    report = dict(rows=rows, prompts=[e["prompt"] for e in entries[:6]])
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
    bundle = [dict(name=n, prompt=p, seed=None) for n, p in zip(NAMES, CHAT + [LONG])]
    for baseline in (None, b):
        report = json.loads(json.dumps(suite(bundle, a, baseline, fake)))
        md = markdown(report)
        assert len(report["rows"]) == 7 and report["result_chat_mean_tps"] == 10
        assert "| long |" in md
        if baseline:
            assert all(row["baseline_config"] == b[1] for row in report["rows"])
            assert md.count(b[1]) == 8
            assert all(x in b[1] for x in ("abc", "NVFP4", "test GPU", "2000/3000 MHz", "--kv-mode int4"))
    manifest = {"name": "chat_6prompt", "temperature": 0.7, "max_tokens": 256, "effort": "off",
                "kv_mode": "int4", "ctx": 16384,
                "prompts": [{"id": f"chat_{i}", "category": "coding", "seed": 100 + i,
                             "prompt": f"manifest prompt {i}"} for i in range(6)]}
    entries, meta = parse_prompts(json.loads(json.dumps(manifest)), 16384)
    assert meta["name"] == "chat_6prompt" and [e["seed"] for e in entries] == [100, 101, 102, 103, 104, 105]
    assert entries[0]["name"] == "chat_0" and entries[5]["prompt"] == "manifest prompt 5"
    array_entries, array_meta = parse_prompts(list(CHAT), 16384)
    assert array_meta is None and len(array_entries) == 6 and all(e["seed"] is None for e in array_entries)
    for bad in ({"temperature": 0.7}, {**manifest, "temperature": 0.5}, {**manifest, "max_tokens": 128},
                {**manifest, "ctx": 32768}, {**manifest, "prompts": manifest["prompts"][:5]},
                {**manifest, "prompts": [{**manifest["prompts"][0], "seed": "100"}]},
                {**manifest, "prompts": [{**manifest["prompts"][0], "prompt": "  "}]}):
        try:
            parse_prompts(bad, 16384)
        except ValueError:
            pass
        else:
            raise AssertionError(f"bad manifest accepted: {bad}")
    resolved = resolve_manifest_flags("--kv-mode int4 --effort off", meta)
    assert shlex.split(resolved) == ["--kv-mode", "int4", "--effort", "off"]
    assert shlex.split(resolve_manifest_flags("--kv-mode int4", meta)) == ["--kv-mode", "int4", "--effort", "off"]
    assert shlex.split(resolve_manifest_flags("", meta)) == ["--kv-mode", "int4", "--effort", "off"]
    for bad_flags in ("--kv-mode int8", "--effort high", "--effort off --effort high",
                      "--kv-mode int4 --kv-mode int4", "--effort"):
        try:
            resolve_manifest_flags(bad_flags, meta)
        except ValueError:
            pass
        else:
            raise AssertionError(f"bad flags accepted: {bad_flags}")
    seeded = json.loads(json.dumps(suite(entries + [dict(name="long", prompt=LONG, seed=None)],
                                         a, None, fake)))
    assert [r["seed"] for r in seeded["rows"]] == [100, 101, 102, 103, 104, 105, None]
    assert all(f"--seed {100 + i} " in seeded["rows"][i]["config"] for i in range(6))
    assert "--seed 42 " not in seeded["rows"][0]["config"] and "--seed 42 " in seeded["rows"][6]["config"]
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
        manifest = None
        prompt_sha = None
        chat_entries = None
        if args.prompts:
            raw = args.prompts.read_bytes()
            chat_entries, manifest = parse_prompts(json.loads(raw.decode("utf-8")), args.ctx)
            prompt_sha = hashlib.sha256(raw).hexdigest()
        if chat_entries is None:
            chat_entries = [dict(name=n, prompt=p, seed=None) for n, p in zip(NAMES, CHAT)]
        flags = resolve_manifest_flags(args.flags, manifest) if manifest else args.flags
        baseline = None
        if args.baseline_bin:
            baseline_flags = args.baseline_flags
            if baseline_flags is None:
                baseline_flags = flags
            elif manifest:
                baseline_flags = resolve_manifest_flags(baseline_flags, manifest)
            baseline = engine(args.baseline_bin, args.baseline_model or args.model, args.baseline_version,
                              args.baseline_quant, baseline_flags, *hardware)
        primary = engine(args.bin, args.model, args.version, args.quant, flags, *hardware)
        long = args.long_file.read_text(encoding="utf-8") if args.long_file else LONG
        report = suite(chat_entries + [dict(name="long", prompt=long, seed=None)], primary, baseline)
    except (OSError, ValueError, RuntimeError) as exc:
        parser.error(str(exc))
    report.update(chat_source=str(args.prompts or "bundled-mix-v1"), long_source=str(args.long_file or "bundled-v1"))
    if prompt_sha:
        report["prompts_sha256"] = prompt_sha
    md = markdown(report)
    args.out.with_suffix(".json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    args.out.with_suffix(".md").write_text(md, encoding="utf-8")
    print(md, end="")


if __name__ == "__main__":
    main()
