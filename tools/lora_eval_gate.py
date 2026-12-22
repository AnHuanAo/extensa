#!/usr/bin/env python3
"""Evidence-based LoRA release gate for Extensa (dev-only, stdlib-only).

python3 tools/lora_eval_gate.py MANIFEST.json [--candidate NAME] [--out STEM]
python3 tools/lora_eval_gate.py --self-test

This tool only reads saved artifacts; it never runs the engine or the GPU. The
manifest describes (base, drafter, adapter) tuples. Exactly one has role
"base", any number have role "reference" (e.g. omp-v3), and the rest have role
"candidate". Relative paths resolve against the manifest's folder:

  {"schema": "extensa.lora_gate.v1",
   "public_drafter": "RadixArk/Qwen4-35B-A3B-Dflash2",    # optional; else read README.md
   "thresholds": {...},                                    # optional overrides of DEFAULTS
   "tuples": [
     {"name": "base", "role": "base",
      "drafter": {"repo": "incoai/Qwen4-35B-A3B-DFlash2", "sha256": "9b70..."},
      "adapter": null,                                     # or {"path": ..., "sha256": ...}
      "coding": "base/coding.jsonl",
      "kld": "base/kld.json",                              # list of entries, or a JSONL path
      "bench_ab": ["base/aa.json"]},                       # base: A/A noise floor (optional)
     {"name": "final", "role": "candidate", ..., "bench_ab": ["final/ab.json"]}]}

Coding JSONL: one object per held-out task and run with "task_id", "passed"
(executable tests), "max_tokens", and either flat "completion_tokens" /
"thinking_tokens" / "finish_reason" or the server's OpenAI response shape
("usage.completion_tokens", "usage.completion_tokens_details.reasoning_tokens",
"choices[0].finish_reason"). Optional "answer_present" (default: passed or
finish_reason != "length").

KLD entry: {"prompt": ID, "ctx_tokens": N, "kld": MEAN, "p95": X, "max": Y} or
{"prompt", "ctx_tokens", "per_row": [...]}. eval_kld.py prints only the mean, so
merge its JSON with tails from a per-row pass (see the M2 runbook).

bench_ab: the --json-out file of bench_ab.py with A = base tuple and B = this
tuple (same binary through per-tuple wrapper scripts; see the runbook).

Verdicts: PASS (exit 0), FAIL (exit 1), INCOMPLETE (exit 3). Warnings never
change a verdict. Markdown goes to stdout; --out STEM also writes STEM.md and
STEM.json.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
import tempfile
from pathlib import Path

SCHEMA = "extensa.lora_gate.v1"
PASS, FAIL, INCOMPLETE = "PASS", "FAIL", "INCOMPLETE"
EXIT = {PASS: 0, FAIL: 1, INCOMPLETE: 3}

DEFAULTS = {
    # Executable coding quality (held-out, full answers).
    "min_coding_tasks": 20,
    "min_max_tokens": 2048,            # 384-token caps hide whole answers (Night 1).
    "min_pass_gain_pp": 0.0,           # candidate must beat base and each reference by > this.
    "max_truncation_frac": 0.05,       # hit the cap without an answer.
    # Thinking-token efficiency vs base (ratio of sums over paired tasks).
    "max_thinking_ratio": 1.50,
    "warn_thinking_ratio": 1.25,
    "max_completion_ratio": 1.50,
    "warn_completion_ratio": 1.25,
    # Fidelity (eval_kld.py, each tuple vs its own BF16 + INT8 KV gold).
    "kld_abs_limit": 0.025,            # eval_kld.py LIMIT; failing it only counts if worse than base.
    "max_kld_mean_delta": 0.005,       # nats over base, same prompt.
    "max_kld_p95_ratio": 1.25,
    "max_kld_max_ratio": 2.0,
    "max_kld_max_abs": 1.0,            # Night 1 q25 had a 1.269 single-token tail.
    "min_kld_prompts": 3,
    "min_long_ctx_tokens": 16384,
    # Speed (bench_ab.py paired ABBA, A = base tuple).
    "min_bench_pairs": 4,
    "max_decode_regress_pct": 5.0,
    "min_al_ratio": 0.90,
}

# Drafter identities seen in this repo's history (model.safetensors SHA256 prefixes).
KNOWN_DRAFTERS = {
    "9b707b7f542bedc1": "incoai/Qwen4-35B-A3B-DFlash2",
    "50dd263e": "RadixArk/Qwen4-35B-A3B-Dflash2",
}

RE_README_DRAFTER = re.compile(r"hf download\s+(\S+/\S*dflash\S*)", re.IGNORECASE)


# ----------------------------------------------------------------- utilities

def load_json_or_jsonl(path: Path):
    text = path.read_text(encoding="utf-8")
    if path.suffix.lower() == ".jsonl":
        return [json.loads(line) for line in text.splitlines() if line.strip()]
    return json.loads(text)


def as_list(value):
    if value is None:
        return []
    return value if isinstance(value, list) else [value]


def resolve(value, root: Path):
    """Inline data stays as-is; strings are paths loaded relative to root."""
    if isinstance(value, str):
        return load_json_or_jsonl((root / value).expanduser())
    return value


def percentile(values, q):
    data = sorted(values)
    if not data:
        return None
    pos = (len(data) - 1) * q
    lo, hi = math.floor(pos), math.ceil(pos)
    return data[lo] + (data[hi] - data[lo]) * (pos - lo)


def norm_repo(repo):
    return (repo or "").strip().lower()


def drafter_id(d):
    if not d:
        return "none"
    return d.get("repo") or d.get("path") or "unknown"


def fmt(x, digits=4):
    if x is None:
        return "n/a"
    if isinstance(x, float):
        return f"{x:.{digits}f}"
    return str(x)


class Checks:
    def __init__(self):
        self.items = []

    def add(self, status, area, msg):
        self.items.append({"status": status, "area": area, "msg": msg})

    def verdict(self):
        states = {i["status"] for i in self.items}
        if FAIL in states:
            return FAIL
        if INCOMPLETE in states:
            return INCOMPLETE
        return PASS


# ------------------------------------------------------------------- coding

def coding_record(raw):
    usage = raw.get("usage") or {}
    details = usage.get("completion_tokens_details") or {}
    choices = raw.get("choices") or [{}]
    completion = raw.get("completion_tokens", usage.get("completion_tokens"))
    thinking = raw.get("thinking_tokens", raw.get("reasoning_tokens", details.get("reasoning_tokens", 0)))
    finish = raw.get("finish_reason", choices[0].get("finish_reason"))
    max_tokens = raw.get("max_tokens")
    if raw.get("task_id") is None or completion is None or max_tokens is None or "passed" not in raw:
        raise ValueError(f"coding record needs task_id, passed, completion_tokens, max_tokens: {raw}")
    hit_cap = finish == "length" or int(completion) >= int(max_tokens)
    answer = raw.get("answer_present", bool(raw["passed"]) or finish != "length")
    return {
        "task_id": str(raw["task_id"]),
        "run": int(raw.get("run", 0)),
        "passed": bool(raw["passed"]),
        "completion": int(completion),
        "thinking": int(thinking or 0),
        "max_tokens": int(max_tokens),
        "truncated": bool(hit_cap and not answer),
    }


def summarize_coding(records):
    recs = [coding_record(r) for r in records]
    if not recs:
        return None
    n = len(recs)
    return {
        "records": recs,
        "n": n,
        "tasks": len({r["task_id"] for r in recs}),
        "pass_rate": sum(r["passed"] for r in recs) / n,
        "truncation_frac": sum(r["truncated"] for r in recs) / n,
        "max_tokens": sorted({r["max_tokens"] for r in recs}),
        "thinking_sum": sum(r["thinking"] for r in recs),
        "completion_sum": sum(r["completion"] for r in recs),
    }


def paired_token_ratios(base, cand):
    """Ratio of sums over (task_id, run) keys present in both tuples."""
    bmap = {(r["task_id"], r["run"]): r for r in base["records"]}
    cmap = {(r["task_id"], r["run"]): r for r in cand["records"]}
    keys = sorted(set(bmap) & set(cmap))
    if not keys:
        return None
    bt = sum(bmap[k]["thinking"] for k in keys)
    ct = sum(cmap[k]["thinking"] for k in keys)
    bc = sum(bmap[k]["completion"] for k in keys)
    cc = sum(cmap[k]["completion"] for k in keys)
    passes = sum(cmap[k]["passed"] for k in keys)
    return {
        "paired": len(keys),
        "unpaired": len(set(bmap) ^ set(cmap)),
        "thinking_ratio": (ct / bt) if bt else None,
        "completion_ratio": (cc / bc) if bc else None,
        "completion_tokens_per_pass": (cc / passes) if passes else None,
    }


def check_coding(name, role, cs, base_cs, refs, th, checks):
    area = "coding"
    if cs is None:
        checks.add(INCOMPLETE, area, f"{name}: no executable coding results")
        return {}
    if cs["tasks"] < th["min_coding_tasks"]:
        checks.add(INCOMPLETE, area, f"{name}: {cs['tasks']} held-out tasks < {th['min_coding_tasks']}")
    if min(cs["max_tokens"]) < th["min_max_tokens"]:
        checks.add(INCOMPLETE, area, f"{name}: max_tokens {min(cs['max_tokens'])} < {th['min_max_tokens']}"
                   " (answers are not full 2-4K completions)")
    trunc_bad = cs["truncation_frac"] > th["max_truncation_frac"]
    if trunc_bad:
        status = FAIL if role == "candidate" else INCOMPLETE
        checks.add(status, area, f"{name}: {cs['truncation_frac']:.1%} of answers truncated at the cap"
                   f" (limit {th['max_truncation_frac']:.0%})" + ("" if role == "candidate" else
                                                                   "; raise max_tokens and rerun"))
    out = {}
    if role != "candidate" or base_cs is None:
        return out
    if base_cs["max_tokens"] != cs["max_tokens"]:
        checks.add(INCOMPLETE, area, f"{name}: max_tokens {cs['max_tokens']} differs from base {base_cs['max_tokens']}")
    ratios = paired_token_ratios(base_cs, cs)
    if ratios is None:
        checks.add(INCOMPLETE, area, f"{name}: no task_id overlap with base")
        return out
    out.update(ratios)
    if ratios["unpaired"]:
        checks.add(INCOMPLETE, area, f"{name}: {ratios['unpaired']} task/run keys not shared with base")
    gain = 100.0 * (cs["pass_rate"] - base_cs["pass_rate"])
    out["pass_gain_pp_vs_base"] = gain
    if gain <= th["min_pass_gain_pp"]:
        checks.add(FAIL, area, f"{name}: pass rate {cs['pass_rate']:.1%} does not beat base "
                   f"{base_cs['pass_rate']:.1%} ({gain:+.1f} pp)")
    for ref_name, ref_cs in refs:
        if ref_cs is None:
            checks.add(INCOMPLETE, area, f"{name}: reference {ref_name} has no coding results")
            continue
        g = 100.0 * (cs["pass_rate"] - ref_cs["pass_rate"])
        out[f"pass_gain_pp_vs_{ref_name}"] = g
        if g <= th["min_pass_gain_pp"]:
            checks.add(FAIL, area, f"{name}: pass rate {cs['pass_rate']:.1%} does not beat {ref_name} "
                       f"{ref_cs['pass_rate']:.1%} ({g:+.1f} pp)")
    for key, label in (("thinking_ratio", "thinking"), ("completion_ratio", "completion")):
        r = ratios[key]
        if r is None:
            checks.add(INCOMPLETE, "efficiency", f"{name}: base has no {label} tokens to compare")
        elif r > th[f"max_{key}"]:
            checks.add(FAIL, "efficiency", f"{name}: {label} tokens {fmt(r, 2)}x base "
                       f"(limit {th[f'max_{key}']:.2f}x): verbosity bloat")
        elif r > th[f"warn_{key}"]:
            checks.add("WARN", "efficiency", f"{name}: {label} tokens {fmt(r, 2)}x base "
                       f"(warn above {th[f'warn_{key}']:.2f}x)")
    return out


# ---------------------------------------------------------------------- KLD

def kld_entry(raw):
    if "per_row" in raw:
        rows = [float(x) for x in raw["per_row"]]
        if not rows:
            raise ValueError(f"empty per_row in KLD entry {raw.get('prompt')}")
        mean, p95, mx = sum(rows) / len(rows), percentile(rows, 0.95), max(rows)
        n = len(rows)
    else:
        mean = raw.get("kld", raw.get("mean"))
        p95, mx, n = raw.get("p95"), raw.get("max"), raw.get("rows")
    if mean is None or raw.get("prompt") is None:
        raise ValueError(f"KLD entry needs prompt and kld/mean or per_row: {raw}")
    return {"prompt": str(raw["prompt"]), "ctx_tokens": int(raw.get("ctx_tokens", 0)),
            "rows": n, "mean": float(mean),
            "p95": None if p95 is None else float(p95), "max": None if mx is None else float(mx)}


def check_kld(name, role, entries, base_entries, th, checks):
    area = "kld"
    if not entries:
        checks.add(INCOMPLETE, area, f"{name}: no eval_kld.py results")
        return {}
    prompts = {e["prompt"] for e in entries}
    if len(prompts) < th["min_kld_prompts"]:
        checks.add(INCOMPLETE, area, f"{name}: {len(prompts)} KLD prompts < {th['min_kld_prompts']} (multi-prompt)")
    if not any(e["ctx_tokens"] >= th["min_long_ctx_tokens"] for e in entries):
        checks.add(INCOMPLETE, area, f"{name}: no KLD entry at >= {th['min_long_ctx_tokens']} context tokens")
    missing_tails = [e["prompt"] for e in entries if e["p95"] is None or e["max"] is None]
    if missing_tails:
        checks.add(INCOMPLETE, area, f"{name}: no p95/max tails for {', '.join(missing_tails)}")
    worst_max = max((e["max"] for e in entries if e["max"] is not None), default=None)
    if worst_max is not None and worst_max > th["max_kld_max_abs"]:
        checks.add(FAIL if role == "candidate" else "WARN", area,
                   f"{name}: KLD max tail {worst_max:.3f} > {th['max_kld_max_abs']} nats")
    out = {"prompts": len(prompts), "worst_max": worst_max,
           "mean_of_means": sum(e["mean"] for e in entries) / len(entries)}
    if role != "candidate" or not base_entries:
        return out
    base = {e["prompt"]: e for e in base_entries}
    deltas = []
    for e in entries:
        b = base.get(e["prompt"])
        if b is None:
            checks.add(INCOMPLETE, area, f"{name}: KLD prompt {e['prompt']} has no base row")
            continue
        d = e["mean"] - b["mean"]
        deltas.append(d)
        tag = f"{name}/{e['prompt']}"
        if d > th["max_kld_mean_delta"]:
            checks.add(FAIL, area, f"{tag}: mean {e['mean']:.4f} is {d:+.4f} over base {b['mean']:.4f}")
        if e["mean"] > th["kld_abs_limit"] and d <= th["max_kld_mean_delta"]:
            # Over the absolute ruler: only a warning when base is over it too (relative ruler holds).
            base_over = b["mean"] > th["kld_abs_limit"]
            checks.add("WARN" if base_over else FAIL, area, f"{tag}: mean {e['mean']:.4f} > "
                       f"{th['kld_abs_limit']}" + (" (base also over)" if base_over else ""))
        for key, limit in (("p95", "max_kld_p95_ratio"), ("max", "max_kld_max_ratio")):
            if e[key] is not None and b[key]:
                r = e[key] / b[key]
                if r > th[limit]:
                    checks.add(FAIL, area, f"{tag}: {key} {e[key]:.4f} is {r:.2f}x base {b[key]:.4f} "
                               f"(limit {th[limit]:.2f}x)")
    out["max_mean_delta_vs_base"] = max(deltas) if deltas else None
    return out


# ----------------------------------------------------------------- bench_ab

def check_bench(name, role, benches, th, checks):
    area = "bench_ab"
    if role == "reference" and not benches:
        return {}
    if not benches:
        if role == "candidate":
            checks.add(INCOMPLETE, area, f"{name}: no paired bench_ab.py result vs base")
        return {}
    out = {}
    for i, b in enumerate(benches):
        tag = f"{name}[{i}]"
        summ = b.get("summaries") or {}
        aa = bool(b.get("aa_mode"))
        if role == "candidate" and aa:
            checks.add(INCOMPLETE, area, f"{tag}: A/A run cannot compare the candidate with base")
            continue
        dec, al = summ.get("decode_tok_s"), summ.get("al_tok_per_round")
        n = int(dec["n_pairs"]) if dec else 0
        if n < th["min_bench_pairs"]:
            checks.add(INCOMPLETE, area, f"{tag}: {n} paired measurements < {th['min_bench_pairs']}"
                       " (use bench_ab.py --pairs 2 or more)")
        if role != "candidate" or not dec:
            out.setdefault("aa_noise_pct", dec and dec.get("pct_med"))
            continue
        ros = b.get("ratio_of_sums") or {}
        a_al = (ros.get("A") or {}).get("al_tok_per_round")
        b_al = (ros.get("B") or {}).get("al_tok_per_round")
        al_ratio = (b_al / a_al) if a_al and b_al else (al["b_med"] / al["a_med"] if al and al["a_med"] else None)
        out.update({"pairs": n, "decode_pct_med": dec["pct_med"], "decode_delta_min": dec["delta_min"],
                    "decode_delta_max": dec["delta_max"], "al_ratio": al_ratio,
                    "decode_tok_s_a": dec["a_med"], "decode_tok_s_b": dec["b_med"]})
        if dec["pct_med"] < -th["max_decode_regress_pct"]:
            checks.add(FAIL, area, f"{tag}: decode tok/s {dec['pct_med']:+.1f}% vs base "
                       f"(limit -{th['max_decode_regress_pct']}%)")
        if al_ratio is None:
            checks.add(INCOMPLETE, area, f"{tag}: no DFlash2 AL telemetry (was --dflash set?)")
        elif al_ratio < th["min_al_ratio"]:
            checks.add(FAIL, area, f"{tag}: AL {al_ratio:.3f}x base (limit {th['min_al_ratio']})")
        if dec["delta_min"] < 0 < dec["delta_max"]:
            checks.add("WARN", area, f"{tag}: decode delta range [{dec['delta_min']:+.1f}, "
                       f"{dec['delta_max']:+.1f}] tok/s straddles zero: within noise")
    return out


def bench_settings(benches):
    keys = ("temp", "max_tokens", "ctx", "kv_mode", "effort", "prompt_file", "model")
    return {tuple((k, b.get(k)) for k in keys) for b in benches if not b.get("aa_mode")}


# ------------------------------------------------------------------ drafter

def readme_drafter(readme: Path):
    try:
        m = RE_README_DRAFTER.search(readme.read_text(encoding="utf-8"))
    except OSError:
        return None
    return m.group(1) if m else None


def check_drafters(tuples, public, checks):
    area = "drafter"
    ids = {}
    for t in tuples:
        d = t.get("drafter") or {}
        repo, sha = d.get("repo"), (d.get("sha256") or "").lower()
        if not d:
            checks.add(INCOMPLETE, area, f"{t['name']}: no drafter recorded (repo + model.safetensors sha256)")
            continue
        for prefix, known in KNOWN_DRAFTERS.items():
            if sha.startswith(prefix) and repo and norm_repo(repo) != norm_repo(known):
                checks.add("WARN", area, f"{t['name']}: sha256 {sha[:12]} is {known}, but labelled {repo}")
        if not sha:
            checks.add("WARN", area, f"{t['name']}: drafter {drafter_id(d)} has no sha256")
        ids.setdefault((norm_repo(repo), sha), []).append(t["name"])
    if len(ids) > 1:
        desc = "; ".join(f"{r or '?'}{'@' + s[:12] if s else ''}: {', '.join(n)}" for (r, s), n in ids.items())
        checks.add("WARN", area, f"tuples use different drafters ({desc}): AL/tok/s deltas mix drafter"
                   " and adapter effects")
    if public:
        for t in tuples:
            if t.get("role") == "candidate" and t.get("drafter") and \
                    norm_repo(t["drafter"].get("repo")) != norm_repo(public):
                checks.add("WARN", area, f"{t['name']}: measured with {drafter_id(t['drafter'])} but the public"
                           f" Quick Start drafter is {public}: align README to the measured tuple")


# --------------------------------------------------------------------- gate

def evaluate(manifest, root: Path, readme: Path = None, only=None):
    if manifest.get("schema") != SCHEMA:
        raise ValueError(f"manifest schema must be {SCHEMA!r}")
    th = dict(DEFAULTS)
    unknown = set(manifest.get("thresholds") or {}) - set(DEFAULTS)
    if unknown:
        raise ValueError(f"unknown thresholds: {sorted(unknown)}")
    th.update(manifest.get("thresholds") or {})
    tuples = manifest.get("tuples") or []
    bases = [t for t in tuples if t.get("role") == "base"]
    if len(bases) != 1:
        raise ValueError("manifest needs exactly one tuple with role 'base'")
    if any(t.get("role") not in ("base", "reference", "candidate") for t in tuples):
        raise ValueError("tuple role must be base, reference or candidate")
    names = [t.get("name") for t in tuples]
    if None in names or len(set(names)) != len(names):
        raise ValueError("every tuple needs a unique name")
    cands = [t for t in tuples if t["role"] == "candidate" and (only is None or t["name"] == only)]
    if not cands:
        raise ValueError(f"no candidate tuple{' named ' + only if only else ''}")

    loaded = {}
    for t in tuples:
        cod = resolve(t.get("coding"), root)
        kld = [kld_entry(e) for x in as_list(t.get("kld")) for e in as_list(resolve(x, root))]
        ab = [resolve(x, root) for x in as_list(t.get("bench_ab"))]
        loaded[t["name"]] = {"coding": summarize_coding(as_list(cod)) if cod else None, "kld": kld, "bench": ab}

    public = manifest.get("public_drafter") or (readme_drafter(readme) if readme else None)
    shared = Checks()
    check_drafters([t for t in tuples if t["role"] != "candidate"] + cands, public, shared)
    base = bases[0]
    bl = loaded[base["name"]]
    for t in [base] + [t for t in tuples if t["role"] == "reference"]:
        check_coding(t["name"], t["role"], loaded[t["name"]]["coding"], None, [], th, shared)
        check_kld(t["name"], t["role"], loaded[t["name"]]["kld"], None, th, shared)
        check_bench(t["name"], t["role"], loaded[t["name"]]["bench"], th, shared)
    refs = [(t["name"], loaded[t["name"]]["coding"]) for t in tuples if t["role"] == "reference"]

    results = {}
    for t in cands:
        c = Checks()
        c.items = [dict(i) for i in shared.items]
        L = loaded[t["name"]]
        metrics = {
            "coding": {k: v for k, v in (L["coding"] or {}).items() if k != "records"},
            "efficiency": check_coding(t["name"], "candidate", L["coding"], bl["coding"], refs, th, c),
            "kld": check_kld(t["name"], "candidate", L["kld"], bl["kld"], th, c),
            "bench_ab": check_bench(t["name"], "candidate", L["bench"], th, c),
        }
        settings = bench_settings(L["bench"])
        if len(settings) > 1:
            c.add(INCOMPLETE, "bench_ab", f"{t['name']}: bench_ab runs use different settings (unpaired)")
        results[t["name"]] = {"verdict": c.verdict(), "drafter": drafter_id(t.get("drafter")),
                              "adapter": (t.get("adapter") or {}).get("path", "none"),
                              "metrics": metrics, "checks": c.items}

    order = {PASS: 0, INCOMPLETE: 1, FAIL: 2}
    overall = max((r["verdict"] for r in results.values()), key=order.get)
    base_cod = {k: v for k, v in (bl["coding"] or {}).items() if k != "records"}
    return {"schema": SCHEMA, "verdict": overall, "thresholds": th, "public_drafter": public,
            "base": {"name": base["name"], "drafter": drafter_id(base.get("drafter")), "coding": base_cod},
            "references": [n for n, _ in refs], "candidates": results}


def markdown(report):
    lines = [f"## LoRA gate: **{report['verdict']}**", ""]
    lines.append(f"Base `{report['base']['name']}` (drafter `{report['base']['drafter']}`); "
                 f"references: {', '.join(f'`{r}`' for r in report['references']) or 'none'}; "
                 f"public Quick Start drafter: `{report['public_drafter'] or 'unknown'}`.")
    lines += ["", "| candidate | verdict | drafter | pass rate | Δ vs base | truncated | thinking × | "
              "completion × | KLD worst max | decode Δ% | AL × | pairs |",
              "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for name, r in report["candidates"].items():
        m = r["metrics"]
        cod, eff, kld, ab = m["coding"], m["efficiency"], m["kld"], m["bench_ab"]
        pr = f"{cod['pass_rate']:.1%}" if cod else "n/a"
        tr = f"{cod['truncation_frac']:.1%}" if cod else "n/a"
        gain = eff.get("pass_gain_pp_vs_base")
        gain_s = "n/a" if gain is None else "%+.1f pp" % gain
        dec = ab.get("decode_pct_med")
        dec_s = "n/a" if dec is None else "%+.1f" % dec
        lines.append(f"| `{name}` | **{r['verdict']}** | `{r['drafter']}` | {pr} | {gain_s} | {tr} | "
                     f"{fmt(eff.get('thinking_ratio'), 2)} | {fmt(eff.get('completion_ratio'), 2)} | "
                     f"{fmt(kld.get('worst_max'), 3)} | {dec_s} | "
                     f"{fmt(ab.get('al_ratio'), 3)} | {ab.get('pairs', 'n/a')} |")
    for name, r in report["candidates"].items():
        issues = [i for i in r["checks"] if i["status"] != PASS]
        lines += ["", f"### `{name}` findings", ""]
        lines += [f"- **{i['status']}** [{i['area']}] {i['msg']}" for i in issues] or ["- none"]
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------- self-test

def _fixture(tmp: Path):
    """Write a passing base/omp-v3/final bundle; return the manifest dict."""
    inc = {"repo": "incoai/Qwen4-35B-A3B-DFlash2", "sha256": "9b707b7f542bedc1" + "0" * 48}

    def coding(fname, passes, think, comp, cap=4096, trunc=0):
        rows = []
        for i in range(24):
            hit = i < trunc
            rows.append({"task_id": f"t{i:02d}", "passed": (i < passes) and not hit, "max_tokens": cap,
                         "usage": {"completion_tokens": cap if hit else comp,
                                   "completion_tokens_details": {"reasoning_tokens": think}},
                         "choices": [{"finish_reason": "length" if hit else "stop"}]})
        (tmp / fname).write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
        return fname

    def kld(fname, scale=1.0, tail=1.0):
        rows = [{"prompt": p, "ctx_tokens": c, "kld": 0.020 * scale, "p95": 0.08 * scale, "max": 0.30 * tail}
                for p, c in (("code", 4096), ("chat", 4096), ("math", 4096))]
        rows.append({"prompt": "long32k", "ctx_tokens": 32768, "per_row": [0.01] * 95 + [0.05] * 4 + [0.3 * tail]})
        (tmp / fname).write_text(json.dumps(rows), encoding="utf-8")
        return fname

    def bench(fname, quads=2, pct=1.0, al_b=2.7):
        n = 2 * quads
        a = 200.0
        lo, hi = sorted((a * pct / 200, a * pct / 50))
        payload = {"aa_mode": False, "temp": 0.0, "max_tokens": 512, "ctx": 4096, "kv_mode": "int4",
                   "effort": "off", "prompt_file": "code", "model": "M",
                   "summaries": {"decode_tok_s": {"n_pairs": float(n), "a_med": a, "b_med": a * (1 + pct / 100),
                                                  "delta_med": a * pct / 100, "delta_min": lo,
                                                  "delta_max": hi, "pct_med": pct}},
                   "ratio_of_sums": {"A": {"al_tok_per_round": 2.7}, "B": {"al_tok_per_round": al_b}}}
        (tmp / fname).write_text(json.dumps(payload), encoding="utf-8")
        return fname

    return {
        "schema": SCHEMA,
        "public_drafter": "incoai/Qwen4-35B-A3B-DFlash2",
        "tuples": [
            {"name": "base", "role": "base", "drafter": dict(inc), "adapter": None,
             "coding": coding("base.jsonl", 12, 800, 1600), "kld": kld("base_kld.json")},
            {"name": "omp-v3", "role": "reference", "drafter": dict(inc), "adapter": {"path": "omp"},
             "coding": coding("omp.jsonl", 13, 850, 1650), "kld": kld("omp_kld.json")},
            {"name": "final", "role": "candidate", "drafter": dict(inc), "adapter": {"path": "final"},
             "coding": coding("final.jsonl", 16, 900, 1700), "kld": kld("final_kld.json"),
             "bench_ab": [bench("final_ab.json")]},
        ],
        "_helpers": (coding, kld, bench),
    }


def self_test():
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)

        def run(mutate, expect, needle=None):
            m = _fixture(tmp)
            coding, kld, bench = m.pop("_helpers")
            mutate(m, coding, kld, bench)
            path = tmp / "manifest.json"
            path.write_text(json.dumps(m), encoding="utf-8")
            rep = evaluate(json.loads(path.read_text()), tmp)
            r = rep["candidates"]["final"]
            text = markdown(rep)
            assert r["verdict"] == expect, (expect, r["verdict"], r["checks"])
            if needle:
                assert any(needle in i["msg"] for i in r["checks"]), (needle, r["checks"])
            json.dumps(rep, allow_nan=False)
            assert f"**{expect}**" in text
            return r

        def none(m, *_):
            pass

        r = run(none, PASS)
        eff = r["metrics"]["efficiency"]
        assert abs(eff["thinking_ratio"] - 900 / 800) < 1e-9 and abs(eff["completion_ratio"] - 1700 / 1600) < 1e-9
        assert not [i for i in r["checks"] if i["status"] != PASS]
        print(f"PASS clean tuple -> PASS (thinking x{eff['thinking_ratio']:.3f}, completion "
              f"x{eff['completion_ratio']:.3f}, +{eff['pass_gain_pp_vs_base']:.1f} pp vs base)")

        def bloat(m, coding, *_):
            m["tuples"][2]["coding"] = coding("final.jsonl", 16, 2400, 3200)
        r = run(bloat, FAIL, "verbosity bloat")
        print(f"PASS 3x thinking bloat -> FAIL (thinking x{r['metrics']['efficiency']['thinking_ratio']:.2f})")

        def trunc(m, coding, *_):
            m["tuples"][2]["coding"] = coding("final.jsonl", 16, 900, 1700, trunc=4)
        run(trunc, FAIL, "truncated at the cap")
        print("PASS 4/24 answers hit max_tokens without an answer -> FAIL")

        def short_cap(m, coding, *_):
            for i, f in enumerate(("base.jsonl", "omp.jsonl", "final.jsonl")):
                m["tuples"][i]["coding"] = coding(f, 12 + 2 * i, 300, 380, cap=384)
        run(short_cap, INCOMPLETE, "max_tokens 384")
        print("PASS 384-token cap -> INCOMPLETE (not full answers)")

        def underpowered(m, _c, _k, bench):
            m["tuples"][2]["bench_ab"] = [bench("final_ab.json", quads=1)]
        run(underpowered, INCOMPLETE, "2 paired measurements < 4")
        print("PASS bench_ab --pairs 1 (n=2 < 4) -> INCOMPLETE")

        def tail(m, _c, kld, _b):
            m["tuples"][2]["kld"] = kld("final_kld.json", tail=4.5)
        run(tail, FAIL, "max tail")
        print("PASS KLD max tail 1.35 nats (4.5x base) -> FAIL")

        def no_tails(m, *_):
            m["tuples"][2]["kld"] = [{"prompt": p, "ctx_tokens": c, "kld": k, "rows": 110}
                                     for p, c, k in (("code", 4096, 0.02), ("chat", 4096, 0.02),
                                                     ("long32k", 32768, 0.0145))]
        run(no_tails, INCOMPLETE, "no p95/max tails")
        print("PASS raw eval_kld.py output without tails -> INCOMPLETE")

        def no_win(m, coding, *_):
            m["tuples"][2]["coding"] = coding("final.jsonl", 13, 800, 1600)
        run(no_win, FAIL, "does not beat omp-v3")
        print("PASS ties omp-v3 pass rate -> FAIL")

        def slow(m, _c, _k, bench):
            m["tuples"][2]["bench_ab"] = [bench("final_ab.json", pct=-8.0, al_b=2.2)]
        run(slow, FAIL, "AL 0.815x")
        print("PASS -8% decode and AL 0.81x base -> FAIL")

        def drafter(m, *_):
            m["tuples"][2]["drafter"] = {"repo": "RadixArk/Qwen4-35B-A3B-Dflash2", "sha256": "50dd263e" + "1" * 56}
            m["public_drafter"] = None
        r = run(drafter, PASS)
        warns = [i["msg"] for i in r["checks"] if i["status"] == "WARN"]
        assert any("different drafters" in w for w in warns), warns
        print("PASS incoai base vs RadixArk candidate -> PASS with drafter-mismatch WARN")

        def mislabel(m, *_):
            m["tuples"][2]["drafter"] = {"repo": "RadixArk/Qwen4-35B-A3B-Dflash2", "sha256": "9b707b7f542bedc1" + "0" * 48}
        r = run(mislabel, PASS, "is incoai/Qwen4-35B-A3B-DFlash2, but labelled")
        assert any("public Quick Start drafter" in i["msg"] for i in r["checks"])
        print("PASS incoai hash labelled RadixArk -> WARN mislabel + README alignment WARN")

        readme = tmp / "README.md"
        readme.write_text("hf download RadixArk/Qwen4-35B-A3B-Dflash2 --local-dir x\n", encoding="utf-8")
        assert readme_drafter(readme) == "RadixArk/Qwen4-35B-A3B-Dflash2"
        real = Path(__file__).resolve().parent.parent / "README.md"
        if real.is_file():
            print(f"PASS README.md Quick Start drafter parsed: {readme_drafter(real)}")
        print("self-test OK")


# --------------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("manifest", type=Path, nargs="?")
    ap.add_argument("--candidate", help="Gate only this candidate tuple")
    ap.add_argument("--readme", type=Path, default=Path(__file__).resolve().parent.parent / "README.md",
                    help="README whose Quick Start drafter is the public default (if the manifest omits it)")
    ap.add_argument("--out", type=Path, help="Also write STEM.md and STEM.json")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        self_test()
        return 0
    if not args.manifest:
        ap.error("provide a manifest (or --self-test)")
    try:
        manifest = load_json_or_jsonl(args.manifest)
        report = evaluate(manifest, args.manifest.resolve().parent, args.readme, args.candidate)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        ap.error(str(exc))
    text = markdown(report)
    print(text, end="")
    if args.out:
        args.out.with_suffix(".md").write_text(text, encoding="utf-8")
        args.out.with_suffix(".json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n",
                                                 encoding="utf-8")
    return EXIT[report["verdict"]]


if __name__ == "__main__":
    sys.exit(main())
