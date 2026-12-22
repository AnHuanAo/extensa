#!/usr/bin/env python3
"""Evidence-based LoRA release gate for Extensa (dev-only, stdlib-only, never runs the GPU).

python3 tools/lora_eval_gate.py MANIFEST.json [--candidate NAME] [--out STEM]
python3 tools/lora_eval_gate.py --self-test

The manifest (schema extensa.lora_gate.v1, example in _fixture below) lists (base, drafter,
adapter) tuples: exactly one role "base", any number of "reference" (e.g. omp-v3), one or more
"candidate". Optional "public_drafter" (else README.md) and "thresholds" (overrides DEFAULTS).
Relative paths resolve against the manifest's folder.

  tuple:      {"name", "role", "drafter": {"repo", "sha256"}, "adapter": null | {"path", "sha256"},
               "coding": PATH.jsonl, "kld": [entry, ...] | PATH, "bench_ab": [PATH, ...]}
  coding row: {"task_id": str, "run": int, "passed": bool, "max_tokens": int,
               "completion_tokens": int, "reasoning_tokens": int, "finish_reason": str,
               "answer_present": bool}                       one row per held-out task and run
  kld entry:  {"prompt": str, "ctx_tokens": int, "gold": provenance str, "eval_kld": PATH | {...}}
              where eval_kld is the JSON printed by
              extensa dump-logits MODEL --prompt-file P --out X.f32  (per tuple and its gold)
              python3 tools/eval_kld.py gold.f32 X.f32 > X.kld.json
  bench_ab:   python3 tools/bench_ab.py --bin-a E --bin-b E --dflash-a D --dflash-b D \\
                --extra-args-b '--lora ADAPTER' --pairs 2 --json-out ab.json   (A = base tuple)
              the base may list --aa noise-floor runs.

Every tuple must cover the same (task_id, run) keys with the same per-row max_tokens and the
same (prompt, ctx_tokens, rows) KLD identities. Invalid or missing evidence is INCOMPLETE.
Verdicts: PASS (exit 0), FAIL (exit 1), INCOMPLETE (exit 3); WARN never changes a verdict.
Markdown goes to stdout; --out STEM also writes STEM.md and STEM.json.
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
PASS, FAIL, INCOMPLETE, WARN = "PASS", "FAIL", "INCOMPLETE", "WARN"
EXIT = {PASS: 0, FAIL: 1, INCOMPLETE: 3}
KLD_CEILING = 0.025  # eval_kld.py LIMIT: the project's absolute fidelity ruler.

DEFAULTS = {
    # Executable coding quality (held-out, full answers).
    "min_coding_tasks": 20,
    "min_max_tokens": 2048,            # 384-token caps hide whole answers (Night 1).
    "min_pass_gain_pp": 0.0,           # candidate must beat base and each reference by > this.
    "max_truncation_frac": 0.05,       # hit the cap without an answer.
    # Thinking-token efficiency vs base (ratio of sums over the shared rows).
    "max_thinking_ratio": 1.50,
    "warn_thinking_ratio": 1.25,
    "max_completion_ratio": 1.50,
    "warn_completion_ratio": 1.25,
    # Fidelity (eval_kld.py, each tuple vs its own BF16 + INT8 KV gold).
    "kld_abs_limit": KLD_CEILING,      # absolute; may only be tightened.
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
INT_THRESHOLDS = {"min_coding_tasks", "min_max_tokens", "min_kld_prompts", "min_long_ctx_tokens",
                  "min_bench_pairs"}

# Drafter identities seen in this repo's history (model.safetensors SHA256 prefixes).
KNOWN_DRAFTERS = {
    "9b707b7f542bedc1": "incoai/Qwen4-35B-A3B-DFlash2",
    "50dd263e": "RadixArk/Qwen4-35B-A3B-Dflash2",
}
RE_README_DRAFTER = re.compile(r"hf download\s+(\S+/\S*dflash\S*)", re.IGNORECASE)

# bench_ab.py --json-out fields that must agree across every comparison of one candidate.
BENCH_META = ("model", "temp", "max_tokens", "ctx", "kv_mode", "effort", "prompt_file",
              "no_profile", "frozen_profile", "bin_a", "dflash_a", "extra_args_a")
BENCH_SIDE_B = ("bin_b", "dflash_b", "extra_args_b")


# ----------------------------------------------------------------- utilities

def _nonfinite(token):
    raise ValueError(f"non-finite number {token!r}")


def _finite(text):
    value = float(text)
    return value if math.isfinite(value) else _nonfinite(text)


def loads(text):
    """json.loads that rejects NaN, Infinity and overflowing literals such as 1e999."""
    return json.loads(text, parse_float=_finite, parse_constant=_nonfinite)


def load(path: Path):
    text = path.read_text(encoding="utf-8")
    if path.suffix.lower() == ".jsonl":
        return [loads(line) for line in text.splitlines() if line.strip()]
    return loads(text)


def as_list(value):
    return [] if value is None else value if isinstance(value, list) else [value]


def resolve(value, root: Path):
    """Inline data stays as-is; strings are paths loaded relative to root."""
    return load((root / value).expanduser()) if isinstance(value, str) else value


def obj(raw, what):
    if not isinstance(raw, dict):
        raise ValueError(f"{what} is not a JSON object: {raw!r}")
    return raw


def field(row, key, kind, lo=0):
    """A typed producer field: kind is bool (JSON boolean), str (nonempty), int or float (finite, >= lo)."""
    v = row.get(key)
    if kind in (bool, str):
        ok, want = isinstance(v, kind) and (kind is bool or bool(v.strip())), \
            "a JSON boolean" if kind is bool else "a nonempty string"
    else:
        ok = not isinstance(v, bool) and isinstance(v, int if kind is int else (int, float)) and \
            math.isfinite(v) and (lo is None or v >= lo)
        want = ("an integer" if kind is int else "a finite number") + ("" if lo is None else f" >= {lo}")
    if not ok:
        raise ValueError(f"{key} must be {want}, got {v!r}")
    return float(v) if kind is float else v


def ratio(c, b):
    """c / b, where 0 / 0 is 1 and positive / 0 is None: a regression from zero, never ignored."""
    if b > 0:
        return c / b
    return 1.0 if c <= 0 else None


def norm_repo(repo):
    return (repo or "").strip().lower()


def drafter_id(d):
    return (d.get("repo") or d.get("path") or "unknown") if d else "none"


def fmt(x, digits=4):
    return "n/a" if x is None else f"{x:.{digits}f}" if isinstance(x, float) else str(x)


class Checks:
    def __init__(self, items=()):
        self.items = [dict(i) for i in items]

    def add(self, status, area, msg):
        self.items.append({"status": status, "area": area, "msg": msg})

    def verdict(self):
        states = {i["status"] for i in self.items}
        return FAIL if FAIL in states else INCOMPLETE if INCOMPLETE in states else PASS


def thresholds(over):
    over = obj(over or {}, "thresholds")
    unknown = set(over) - set(DEFAULTS)
    if unknown:
        raise ValueError(f"unknown thresholds: {sorted(unknown)}")
    th = dict(DEFAULTS)
    th.update({k: field(over, k, int if k in INT_THRESHOLDS else float) for k in over})
    if th["kld_abs_limit"] > KLD_CEILING:
        raise ValueError(f"kld_abs_limit may only tighten the project ceiling {KLD_CEILING}")
    return th


# ------------------------------------------------------------------ loading

def load_coding(rows):
    recs = {}
    for raw in as_list(rows):
        obj(raw, "coding row")
        key = (field(raw, "task_id", str), field(raw, "run", int))
        if key in recs:
            raise ValueError(f"duplicate coding row {key[0]} run {key[1]}")
        r = {"passed": field(raw, "passed", bool), "max_tokens": field(raw, "max_tokens", int, 1),
             "completion": field(raw, "completion_tokens", int), "thinking": field(raw, "reasoning_tokens", int),
             "answer": field(raw, "answer_present", bool), "finish": field(raw, "finish_reason", str)}
        if r["passed"] and not r["answer"]:
            raise ValueError(f"coding row {key[0]} run {key[1]} passed without an answer")
        r["truncated"] = (r["finish"] == "length" or r["completion"] >= r["max_tokens"]) and not r["answer"]
        recs[key] = r
    if not recs:
        raise ValueError("no coding rows")
    return recs


def load_kld(entries, root):
    out = {}
    for raw in entries:
        obj(raw, "KLD entry")
        prompt = field(raw, "prompt", str)
        if prompt in out:
            raise ValueError(f"duplicate KLD prompt {prompt}")
        ev = obj(resolve(raw.get("eval_kld"), root), f"{prompt}: eval_kld (eval_kld.py JSON output)")
        e = {"ctx_tokens": field(raw, "ctx_tokens", int, 1), "gold": field(raw, "gold", str),
             "rows": field(ev, "rows", int, 1), "mean": field(ev, "kld", float), "p95": field(ev, "p95", float),
             "max": field(ev, "max", float)}
        if e["p95"] > e["max"] or e["mean"] > e["max"]:
            raise ValueError(f"{prompt}: KLD tails must satisfy max >= p95 >= 0 and max >= mean")
        out[prompt] = e
    if not out:
        raise ValueError("no eval_kld.py results")
    return out


def load_bench(raw):
    obj(raw, "bench_ab result")
    missing = [k for k in BENCH_META + BENCH_SIDE_B + ("verdict_pass",) if k not in raw]
    if missing:
        raise ValueError(f"bench_ab result lacks {', '.join(missing)} (rerun with current bench_ab.py)")
    dec = obj((raw.get("summaries") or {}).get("decode_tok_s"), "summaries.decode_tok_s")
    ros = raw.get("ratio_of_sums") or {}
    al = [(ros.get(side) or {}).get("al_tok_per_round") for side in "AB"]
    al = [None if v is None else field({"al_tok_per_round": v}, "al_tok_per_round", float) for v in al]
    return {"aa": field(raw, "aa_mode", bool), "ok": field(raw, "verdict_pass", bool),
            "reasons": [str(r) for r in as_list(raw.get("verdict_reasons"))],
            "pairs": field(dec, "n_pairs", float), "pct": field(dec, "pct_med", float, None),
            "lo": field(dec, "delta_min", float, None), "hi": field(dec, "delta_max", float, None),
            "al_ratio": ratio(al[1], al[0]) if None not in al and al[0] > 0 else None,
            "meta": json.dumps({k: raw[k] for k in BENCH_META}, sort_keys=True),
            "side_b": json.dumps({k: raw[k] for k in BENCH_SIDE_B}, sort_keys=True),
            "a_is_b": all(raw[f"{k}_a"] == raw[f"{k}_b"] for k in ("bin", "dflash", "extra_args"))}


def load_tuple(t, root):
    def attempt(fn):
        try:
            return fn(), None
        except (OSError, ValueError, TypeError, AttributeError) as exc:
            return None, f"{t['name']}: {exc}"

    out = {"coding": attempt(lambda: load_coding(resolve(t.get("coding"), root))),
           "kld": attempt(lambda: load_kld([e for x in as_list(t.get("kld")) for e in as_list(resolve(x, root))],
                                           root)),
           "bench": []}
    if t["role"] != "reference":
        for i, x in enumerate(as_list(t.get("bench_ab"))):
            out["bench"].append((x if isinstance(x, str) else f"#{i}", *attempt(lambda x=x: load_bench(resolve(x, root)))))
    return out


# ------------------------------------------------------------------- coding

def check_coding(name, role, loaded, th, checks):
    recs, err = loaded
    if err:
        checks.add(INCOMPLETE, "coding", err)
        return None
    n = len(recs)
    s = {"n": n, "tasks": len({k[0] for k in recs}), "pass_rate": sum(r["passed"] for r in recs.values()) / n,
         "truncation_frac": sum(r["truncated"] for r in recs.values()) / n,
         "max_tokens": sorted({r["max_tokens"] for r in recs.values()}),
         "thinking_sum": sum(r["thinking"] for r in recs.values()),
         "completion_sum": sum(r["completion"] for r in recs.values())}
    if s["tasks"] < th["min_coding_tasks"]:
        checks.add(INCOMPLETE, "coding", f"{name}: {s['tasks']} held-out tasks < {th['min_coding_tasks']}")
    if s["max_tokens"][0] < th["min_max_tokens"]:
        checks.add(INCOMPLETE, "coding", f"{name}: max_tokens {s['max_tokens'][0]} < {th['min_max_tokens']}"
                   " (answers are not full 2-4K completions)")
    if s["truncation_frac"] > th["max_truncation_frac"]:
        cand = role == "candidate"
        checks.add(FAIL if cand else INCOMPLETE, "coding", f"{name}: {s['truncation_frac']:.1%} of answers "
                   f"truncated at the cap (limit {th['max_truncation_frac']:.0%})" +
                   ("" if cand else "; raise max_tokens and rerun"))
    return s


def same_rows(name, recs, base_name, base, checks):
    """Identical (task_id, run) keys and per-row max_tokens; anything else is unpaired evidence."""
    if recs.keys() != base.keys():
        checks.add(INCOMPLETE, "coding", f"{name}: {len(recs.keys() ^ base.keys())} task/run keys not "
                   f"shared with {base_name}")
        return False
    caps = sorted(k for k in recs if recs[k]["max_tokens"] != base[k]["max_tokens"])
    if caps:
        checks.add(INCOMPLETE, "coding", f"{name}: max_tokens differs from {base_name} on {len(caps)} rows "
                   f"(first {caps[0][0]} run {caps[0][1]})")
        return False
    return True


def coding_gains(name, cs, base_s, refs, th, checks):
    out = {}
    for ref_name, rs, key in [("base", base_s, "base")] + [(n, s, n) for n, s in refs]:
        if rs is None:
            checks.add(INCOMPLETE, "coding", f"{name}: {ref_name} has no comparable coding results")
            continue
        g = 100.0 * (cs["pass_rate"] - rs["pass_rate"])
        out[f"pass_gain_pp_vs_{key}"] = g
        if g <= th["min_pass_gain_pp"]:
            checks.add(FAIL, "coding", f"{name}: pass rate {cs['pass_rate']:.1%} does not beat {ref_name} "
                       f"{rs['pass_rate']:.1%} ({g:+.1f} pp)")
    for key, label in (("thinking_ratio", "thinking"), ("completion_ratio", "completion")):
        r = out[key] = ratio(cs[f"{label}_sum"], base_s[f"{label}_sum"])
        if r is None:
            checks.add(FAIL, "efficiency", f"{name}: {cs[f'{label}_sum']} {label} tokens where base used 0")
        elif r > th[f"max_{key}"]:
            checks.add(FAIL, "efficiency", f"{name}: {label} tokens {r:.2f}x base "
                       f"(limit {th[f'max_{key}']:.2f}x): verbosity bloat")
        elif r > th[f"warn_{key}"]:
            checks.add(WARN, "efficiency", f"{name}: {label} tokens {r:.2f}x base "
                       f"(warn above {th[f'warn_{key}']:.2f}x)")
    return out


# ---------------------------------------------------------------------- KLD

def check_kld(name, role, loaded, th, checks):
    ents, err = loaded
    if err:
        checks.add(INCOMPLETE, "kld", err)
        return None
    if len(ents) < th["min_kld_prompts"]:
        checks.add(INCOMPLETE, "kld", f"{name}: {len(ents)} KLD prompts < {th['min_kld_prompts']} (multi-prompt)")
    if not any(e["ctx_tokens"] >= th["min_long_ctx_tokens"] for e in ents.values()):
        checks.add(INCOMPLETE, "kld", f"{name}: no KLD entry at >= {th['min_long_ctx_tokens']} context tokens")
    bad = FAIL if role == "candidate" else WARN
    worst = max(e["max"] for e in ents.values())
    if worst > th["max_kld_max_abs"]:
        checks.add(bad, "kld", f"{name}: KLD max tail {worst:.3f} > {th['max_kld_max_abs']} nats")
    over = [f"{p} {e['mean']:.4f}" for p, e in ents.items() if e["mean"] > th["kld_abs_limit"]]
    if over:
        checks.add(bad, "kld", f"{name}: KLD mean over the absolute ceiling {th['kld_abs_limit']}: {', '.join(over)}")
    return {"prompts": len(ents), "worst_max": worst, "mean_of_means": sum(e["mean"] for e in ents.values()) / len(ents),
            "gold": sorted({e["gold"] for e in ents.values()})}


def same_kld(name, ents, base_name, base, checks):
    ids = lambda es: {p: (e["ctx_tokens"], e["rows"]) for p, e in es.items()}  # noqa: E731
    if ids(ents) != ids(base):
        diff = sorted(set(ids(ents).items()) ^ set(ids(base).items()))
        checks.add(INCOMPLETE, "kld", f"{name}: KLD (prompt, ctx_tokens, rows) identities differ from {base_name}"
                   f" ({', '.join(f'{p}/{c}/{r}' for p, (c, r) in diff[:4])})")
        return False
    return True


def kld_deltas(name, ents, base, th, checks):
    deltas = []
    for p, e in ents.items():
        b, tag = base[p], f"{name}/{p}"
        d = e["mean"] - b["mean"]
        deltas.append(d)
        if d > th["max_kld_mean_delta"]:
            checks.add(FAIL, "kld", f"{tag}: mean {e['mean']:.4f} is {d:+.4f} over base {b['mean']:.4f}")
        for key, limit in (("p95", "max_kld_p95_ratio"), ("max", "max_kld_max_ratio")):
            r = ratio(e[key], b[key])
            if r is None:
                checks.add(FAIL, "kld", f"{tag}: {key} {e[key]:.4f} regressed from zero in base")
            elif r > th[limit]:
                checks.add(FAIL, "kld", f"{tag}: {key} {e[key]:.4f} is {r:.2f}x base {b[key]:.4f} "
                           f"(limit {th[limit]:.2f}x)")
    return {"max_mean_delta_vs_base": max(deltas)}


# ----------------------------------------------------------------- bench_ab

def check_bench(name, role, benches, th, checks, control_meta=frozenset()):
    """Validate every bench_ab file; return (per-run results, set of A-side comparison metadata)."""
    cand, runs, metas, sides = role == "candidate", [], set(control_meta), set()
    if not benches and cand:
        checks.add(INCOMPLETE, "bench_ab", f"{name}: no paired bench_ab.py result vs base")
    for label, b, err in benches:
        tag = f"{name}[{label}]"
        if err:
            checks.add(INCOMPLETE, "bench_ab", f"{tag}: {err}")
            continue
        if b["aa"] == cand:
            checks.add(INCOMPLETE, "bench_ab", f"{tag}: " + ("A/A run cannot compare the candidate with base"
                       if cand else "base bench_ab must be an --aa noise-floor run"))
            continue
        if b["pairs"] < th["min_bench_pairs"]:
            checks.add(INCOMPLETE, "bench_ab", f"{tag}: {b['pairs']:.0f} paired measurements < "
                       f"{th['min_bench_pairs']} (use bench_ab.py --pairs 2 or more)")
        if not b["ok"]:
            checks.add(FAIL if cand else INCOMPLETE, "bench_ab", f"{tag}: bench_ab.py verdict failed: "
                       + ("; ".join(b["reasons"]) or "no reasons recorded"))
        metas.add(b["meta"])
        sides.add(b["side_b"])
        runs.append({"file": label, "pairs": b["pairs"], "decode_pct_med": b["pct"], "decode_delta_min": b["lo"],
                     "decode_delta_max": b["hi"], "al_ratio": b["al_ratio"], "verdict_pass": b["ok"]})
        if not cand:
            continue
        if b["a_is_b"]:
            checks.add(WARN, "bench_ab", f"{tag}: B side (binary, drafter, extra args) equals A: not a tuple comparison")
        if b["pct"] < -th["max_decode_regress_pct"]:
            checks.add(FAIL, "bench_ab", f"{tag}: decode tok/s {b['pct']:+.1f}% vs base "
                       f"(limit -{th['max_decode_regress_pct']}%)")
        if b["al_ratio"] is None:
            checks.add(INCOMPLETE, "bench_ab", f"{tag}: no DFlash2 AL telemetry (were --dflash-a/-b set?)")
        elif b["al_ratio"] < th["min_al_ratio"]:
            checks.add(FAIL, "bench_ab", f"{tag}: AL {b['al_ratio']:.3f}x base (limit {th['min_al_ratio']})")
        if b["lo"] < 0 < b["hi"]:
            checks.add(WARN, "bench_ab", f"{tag}: decode delta range [{b['lo']:+.1f}, {b['hi']:+.1f}] tok/s "
                       "straddles zero: within noise")
    if len(metas) > 1:
        checks.add(INCOMPLETE, "bench_ab", f"{name}: bench_ab runs differ in settings or A side (unpaired)")
    if len(sides) > 1:
        checks.add(INCOMPLETE, "bench_ab", f"{name}: bench_ab runs record different B-side tuples")
    return runs, metas


# ------------------------------------------------------------------ drafter

def readme_drafter(readme: Path):
    try:
        m = RE_README_DRAFTER.search(readme.read_text(encoding="utf-8"))
    except OSError:
        return None
    return m.group(1) if m else None


def check_drafters(tuples, public, checks):
    ids = {}
    for t in tuples:
        d = t.get("drafter") or {}
        if not isinstance(d, dict) or not d:
            checks.add(INCOMPLETE, "drafter", f"{t['name']}: no drafter recorded (repo + model.safetensors sha256)")
            continue
        repo, sha = d.get("repo"), str(d.get("sha256") or "").lower()
        for prefix, known in KNOWN_DRAFTERS.items():
            if sha.startswith(prefix) and repo and norm_repo(repo) != norm_repo(known):
                checks.add(WARN, "drafter", f"{t['name']}: sha256 {sha[:12]} is {known}, but labelled {repo}")
        if not sha:
            checks.add(WARN, "drafter", f"{t['name']}: drafter {drafter_id(d)} has no sha256")
        ids.setdefault((norm_repo(repo), sha), []).append(t["name"])
        if public and t["role"] == "candidate" and norm_repo(repo) != norm_repo(public):
            checks.add(WARN, "drafter", f"{t['name']}: measured with {drafter_id(d)} but the public"
                       f" Quick Start drafter is {public}: align README to the measured tuple")
    if len(ids) > 1:
        desc = "; ".join(f"{r or '?'}{'@' + s[:12] if s else ''}: {', '.join(n)}" for (r, s), n in ids.items())
        checks.add(WARN, "drafter", f"tuples use different drafters ({desc}): AL/tok/s deltas mix drafter"
                   " and adapter effects")


# --------------------------------------------------------------------- gate

def evaluate(manifest, root: Path, readme: Path = None, only=None):
    if not isinstance(manifest, dict) or manifest.get("schema") != SCHEMA:
        raise ValueError(f"manifest schema must be {SCHEMA!r}")
    th = thresholds(manifest.get("thresholds"))
    tuples = manifest.get("tuples")
    if not isinstance(tuples, list) or not all(isinstance(t, dict) for t in tuples):
        raise ValueError("manifest tuples must be a list of objects")
    if any(t.get("role") not in ("base", "reference", "candidate") for t in tuples):
        raise ValueError("tuple role must be base, reference or candidate")
    names = [t.get("name") for t in tuples]
    if not all(isinstance(n, str) and n for n in names) or len(set(names)) != len(names):
        raise ValueError("every tuple needs a unique name")
    bases = [t for t in tuples if t["role"] == "base"]
    if len(bases) != 1:
        raise ValueError("manifest needs exactly one tuple with role 'base'")
    base, refs = bases[0], [t for t in tuples if t["role"] == "reference"]
    cands = [t for t in tuples if t["role"] == "candidate" and (only is None or t["name"] == only)]
    if not cands:
        raise ValueError(f"no candidate tuple{' named ' + only if only else ''}")
    data = {t["name"]: load_tuple(t, root) for t in [base] + refs + cands}  # never unselected candidates

    public = manifest.get("public_drafter") or (readme_drafter(readme) if readme else None)
    shared = Checks()
    B = data[base["name"]]
    summ = {}
    for t in [base] + refs:
        D = data[t["name"]]
        cs = check_coding(t["name"], t["role"], D["coding"], th, shared)
        ks = check_kld(t["name"], t["role"], D["kld"], th, shared)
        if t is not base:
            if cs and B["coding"][0] and not same_rows(t["name"], D["coding"][0], "base", B["coding"][0], shared):
                cs = None
            if ks and B["kld"][0]:
                same_kld(t["name"], D["kld"][0], "base", B["kld"][0], shared)
        summ[t["name"]] = cs, ks
    base_runs, base_meta = check_bench(base["name"], "base", B["bench"], th, shared)
    base_cs = summ[base["name"]][0]

    results = {}
    for t in cands:
        c, D = Checks(shared.items), data[t["name"]]
        check_drafters([base] + refs + [t], public, c)
        cs = check_coding(t["name"], "candidate", D["coding"], th, c)
        eff = {}
        if cs and base_cs and same_rows(t["name"], D["coding"][0], "base", B["coding"][0], c):
            eff = coding_gains(t["name"], cs, base_cs, [(r["name"], summ[r["name"]][0]) for r in refs], th, c)
        ks = check_kld(t["name"], "candidate", D["kld"], th, c) or {}
        if ks and B["kld"][0] and same_kld(t["name"], D["kld"][0], "base", B["kld"][0], c):
            ks.update(kld_deltas(t["name"], D["kld"][0], B["kld"][0], th, c))
        runs, _ = check_bench(t["name"], "candidate", D["bench"], th, c, base_meta)
        ab = {"runs": runs}
        if runs:
            ab.update(pairs=sum(r["pairs"] for r in runs), decode_pct_med_worst=min(r["decode_pct_med"] for r in runs),
                      al_ratio_min=min((r["al_ratio"] for r in runs if r["al_ratio"] is not None), default=None))
        results[t["name"]] = {"verdict": c.verdict(), "drafter": drafter_id(t.get("drafter")),
                              "adapter": (t.get("adapter") or {}).get("path", "none"),
                              "metrics": {"coding": cs or {}, "efficiency": eff, "kld": ks, "bench_ab": ab},
                              "checks": c.items}

    order = {PASS: 0, INCOMPLETE: 1, FAIL: 2}
    return {"schema": SCHEMA, "verdict": max((r["verdict"] for r in results.values()), key=order.get),
            "thresholds": th, "public_drafter": public,
            "base": {"name": base["name"], "drafter": drafter_id(base.get("drafter")), "coding": base_cs or {},
                     "kld": summ[base["name"]][1] or {}, "aa_runs": base_runs},
            "references": [r["name"] for r in refs], "candidates": results}


def markdown(report):
    lines = [f"## LoRA gate: **{report['verdict']}**", "",
             f"Base `{report['base']['name']}` (drafter `{report['base']['drafter']}`); "
             f"references: {', '.join(f'`{r}`' for r in report['references']) or 'none'}; "
             f"public Quick Start drafter: `{report['public_drafter'] or 'unknown'}`.", "",
             "| candidate | verdict | drafter | pass rate | Δ vs base | truncated | thinking × | "
             "completion × | KLD worst max | worst decode Δ% | min AL × | pairs |",
             "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for name, r in report["candidates"].items():
        cod, eff, kld, ab = (r["metrics"][k] for k in ("coding", "efficiency", "kld", "bench_ab"))
        pct = lambda v, spec="+.1f": "n/a" if v is None else format(v, spec)  # noqa: E731
        lines.append(f"| `{name}` | **{r['verdict']}** | `{r['drafter']}` | "
                     f"{pct(cod.get('pass_rate'), '.1%')} | {pct(eff.get('pass_gain_pp_vs_base'))} pp | "
                     f"{pct(cod.get('truncation_frac'), '.1%')} | {fmt(eff.get('thinking_ratio'), 2)} | "
                     f"{fmt(eff.get('completion_ratio'), 2)} | {fmt(kld.get('worst_max'), 3)} | "
                     f"{pct(ab.get('decode_pct_med_worst'))} | {fmt(ab.get('al_ratio_min'), 3)} | "
                     f"{fmt(ab.get('pairs'), 0)} |")
    for name, r in report["candidates"].items():
        lines += ["", f"### `{name}` findings", ""]
        lines += [f"- **{i['status']}** [{i['area']}] {i['msg']}" for i in r["checks"]] or ["- none"]
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------- self-test

def _fixture(tmp: Path):
    """Write a passing base/omp-v3/final bundle; return (manifest, helpers)."""
    inc = {"repo": "incoai/Qwen4-35B-A3B-DFlash2", "sha256": "9b707b7f542bedc1" + "0" * 48}

    def coding(fname, passes, think, comp, cap=4096, trunc=0, edit=None):
        rows = [{"task_id": f"t{i:02d}", "run": 0, "passed": i < passes and i >= trunc, "max_tokens": cap,
                 "completion_tokens": cap if i < trunc else comp, "reasoning_tokens": think,
                 "finish_reason": "length" if i < trunc else "stop", "answer_present": i >= trunc}
                for i in range(24)]
        if edit:
            edit(rows)
        (tmp / fname).write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
        return fname

    def kld(fname, scale=1.0, tail=1.0, edit=None):
        ents = []
        for p, c in (("code", 4096), ("chat", 4096), ("math", 4096), ("long32k", 32768)):
            ev = {"rows": 128, "vocab": 248320, "kld": 0.020 * scale, "p95": 0.08 * scale, "max": 0.30 * tail,
                  "top1_pct": 99.0, "top5_pct": 100.0, "limit": KLD_CEILING}
            if p == "long32k":  # consumed straight from an eval_kld.py output file
                (tmp / f"{fname}.long.json").write_text(json.dumps(ev), encoding="utf-8")
                ev = f"{fname}.long.json"
            ents.append({"prompt": p, "ctx_tokens": c, "gold": f"bf16-int8kv:{p}", "eval_kld": ev})
        if edit:
            edit(ents)
        (tmp / fname).write_text(json.dumps(ents), encoding="utf-8")
        return fname

    def bench(fname, quads=2, pct=1.0, al_b=2.7, aa=False, ok=True, drop=(), **meta):
        a = 200.0
        lo, hi = sorted((a * pct / 200, a * pct / 50))
        payload = {"aa_mode": aa, "verdict_pass": ok, "verdict_reasons": [] if ok else ["[KILL] decode"],
                   "model": "M", "temp": 0.0, "max_tokens": 512, "ctx": 4096, "kv_mode": "int4",
                   "effort": "off", "prompt_file": "code", "no_profile": True, "frozen_profile": "",
                   "bin_a": "./extensa", "dflash_a": "./dflash2", "extra_args_a": "",
                   "bin_b": "./extensa", "dflash_b": "./dflash2", "extra_args_b": "" if aa else "--lora final",
                   "summaries": {"decode_tok_s": {"n_pairs": 2.0 * quads, "a_med": a, "b_med": a * (1 + pct / 100),
                                                  "delta_med": a * pct / 100, "delta_min": lo,
                                                  "delta_max": hi, "pct_med": pct}},
                   "ratio_of_sums": {"A": {"al_tok_per_round": 2.7}, "B": {"al_tok_per_round": al_b}}}
        payload.update(meta)
        for key in drop:
            payload.pop(key)
        (tmp / fname).write_text(json.dumps(payload), encoding="utf-8")
        return fname

    manifest = {
        "schema": SCHEMA, "public_drafter": "incoai/Qwen4-35B-A3B-DFlash2",
        "tuples": [
            {"name": "base", "role": "base", "drafter": dict(inc), "adapter": None,
             "coding": coding("base.jsonl", 12, 800, 1600), "kld": kld("base_kld.json"),
             "bench_ab": [bench("base_aa.json", aa=True)]},
            {"name": "omp-v3", "role": "reference", "drafter": dict(inc), "adapter": {"path": "omp"},
             "coding": coding("omp.jsonl", 13, 850, 1650), "kld": kld("omp_kld.json")},
            {"name": "final", "role": "candidate", "drafter": dict(inc), "adapter": {"path": "final"},
             "coding": coding("final.jsonl", 16, 900, 1700), "kld": kld("final_kld.json"),
             "bench_ab": [bench("final_ab.json")]},
        ]}
    return manifest, (coding, kld, bench)


def self_test():
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)

        def case(label, mutate, expect, needle=None, only=None, name="final"):
            m, helpers = _fixture(tmp)
            mutate(m, *helpers)
            (tmp / "manifest.json").write_text(json.dumps(m), encoding="utf-8")
            rep = evaluate(load(tmp / "manifest.json"), tmp, only=only)
            r = rep["candidates"][name]
            assert r["verdict"] == expect, (expect, r["verdict"], r["checks"])
            assert not needle or any(needle in i["msg"] for i in r["checks"]), (needle, r["checks"])
            json.dumps(rep, allow_nan=False)
            assert f"**{expect}**" in markdown(rep)
            print(f"PASS {label} -> {expect}")
            return r

        names = {0: "base", 1: "omp", 2: "final"}

        def cod(i, *a, **kw):  # rewrite tuple i's coding JSONL
            return lambda m, c, k, b: m["tuples"][i].update(coding=c(f"{names[i]}.jsonl", *a, **kw))

        def kl(i, **kw):  # rewrite tuple i's KLD entries
            return lambda m, c, k, b: m["tuples"][i].update(kld=k(f"{names[i]}_kld.json", **kw))

        def ab(*runs):  # replace the candidate's bench_ab files: each run is a kwargs dict
            return lambda m, c, k, b: m["tuples"][2].update(
                bench_ab=[b(f"final_ab{j}.json", **kw) for j, kw in enumerate(runs)])

        def both(*fns):
            return lambda *a: [f(*a) for f in fns]

        def edit(fn):  # apply fn to the first row / entry
            return lambda rows: fn(rows[0])

        r = case("clean tuple", lambda *_: None, PASS)
        eff = r["metrics"]["efficiency"]
        assert abs(eff["thinking_ratio"] - 900 / 800) < 1e-9 and abs(eff["completion_ratio"] - 1700 / 1600) < 1e-9
        assert eff["pass_gain_pp_vs_base"] > 0 and not [i for i in r["checks"] if i["status"] != PASS]
        case("3x thinking bloat", cod(2, 16, 2400, 3200), FAIL, "verbosity bloat")
        case("4/24 answers hit max_tokens without an answer", cod(2, 16, 900, 1700, trunc=4), FAIL, "truncated at the cap")
        case("384-token caps", both(*(cod(i, 12 + 2 * i, 300, 380, cap=384) for i in range(3))), INCOMPLETE,
             "max_tokens 384")
        case("ties omp-v3 pass rate", cod(2, 13, 800, 1600), FAIL, "does not beat omp-v3")
        case("duplicate passing row", cod(2, 16, 900, 1700, edit=lambda rows: rows.append(dict(rows[0]))),
             INCOMPLETE, "duplicate coding row t00 run 0")
        case('string "false" for passed', cod(2, 16, 900, 1700, edit=edit(lambda r: r.update(passed="false"))),
             INCOMPLETE, "passed must be a JSON boolean")
        case("missing reasoning_tokens", cod(2, 16, 900, 1700, edit=edit(lambda r: r.pop("reasoning_tokens"))),
             INCOMPLETE, "reasoning_tokens must be an integer")
        case("missing finish_reason", cod(2, 16, 900, 1700, edit=edit(lambda r: r.pop("finish_reason"))),
             INCOMPLETE, "finish_reason must be a nonempty string")
        case("max_tokens swapped between rows", cod(2, 16, 900, 1700, edit=lambda rows: (
            rows[0].update(max_tokens=2048), rows[1].update(max_tokens=8192))), INCOMPLETE,
            "max_tokens differs from base on 2 rows")
        case("reference skips four tasks", cod(1, 13, 850, 1650, edit=lambda rows: rows.__delitem__(slice(20, None))),
             INCOMPLETE, "omp-v3: 4 task/run keys")
        case("base used 0 thinking tokens, candidate > 0", cod(0, 12, 0, 1600), FAIL, "where base used 0")

        case("bench_ab --pairs 1 (n=2 < 4)", ab(dict(quads=1)), INCOMPLETE, "2 paired measurements < 4")
        case("-8% decode and AL 0.81x base", ab(dict(pct=-8.0, al_b=2.2)), FAIL, "AL 0.815x")
        case("failed bench_ab.py verdict", ab(dict(ok=False)), FAIL, "bench_ab.py verdict failed: [KILL] decode")
        case("bench_ab runs with different ctx", ab({}, dict(ctx=8192)), INCOMPLETE, "differ in settings")
        case("bench_ab runs with different B-side drafters", ab({}, dict(dflash_b="./other")), INCOMPLETE,
             "different B-side tuples")
        case("bench_ab file without per-side args", ab(dict(drop=("dflash_b", "extra_args_b"))), INCOMPLETE,
             "lacks dflash_b, extra_args_b")
        case("candidate bench_ab A side differs from the base A/A", ab(dict(dflash_a="./x", dflash_b="./x")),
             INCOMPLETE, "differ in settings or A side")
        r = case("two bench_ab runs retained", ab({}, dict(pct=-2.0)), PASS)
        assert [x["decode_pct_med"] for x in r["metrics"]["bench_ab"]["runs"]] == [1.0, -2.0]
        assert r["metrics"]["bench_ab"]["decode_pct_med_worst"] == -2.0

        case("candidate tail 1.35 nats (4.5x base)", kl(2, tail=4.5), FAIL, "max tail")
        case("raw eval_kld.py output without tails", kl(2, edit=lambda es: [
            e.update(eval_kld={"rows": 128, "kld": 0.02}) for e in es]), INCOMPLETE, "p95 must be a finite number")
        case("NaN KLD mean", kl(2, edit=edit(lambda e: e["eval_kld"].update(kld=float("nan")))), INCOMPLETE,
             "non-finite number 'NaN'")
        case("p95 above max", kl(2, edit=edit(lambda e: e["eval_kld"].update(p95=0.5))), INCOMPLETE, "max >= p95")
        case("zero base tail, positive candidate tail", both(
            lambda m, *_: m.update(thresholds={"max_kld_mean_delta": 0.05}),
            kl(0, edit=edit(lambda e: e["eval_kld"].update(kld=0.0, p95=0.0, max=0.0)))),
            FAIL, "regressed from zero in base")
        r = case("base and candidate means 0.030 > 0.025", both(kl(0, scale=1.5), kl(2, scale=1.5)), FAIL,
                 "over the absolute ceiling 0.025")
        assert r["metrics"]["kld"]["max_mean_delta_vs_base"] < 1e-12
        case("KLD context differs from base", kl(2, edit=lambda es: es[3].update(ctx_tokens=16384)), INCOMPLETE,
             "identities differ from base")
        case("duplicate KLD prompt", kl(2, edit=lambda es: es.append(dict(es[0]))), INCOMPLETE,
             "duplicate KLD prompt code")
        case("KLD without gold provenance", kl(2, edit=edit(lambda e: e.pop("gold"))), INCOMPLETE,
             "gold must be a nonempty string")

        def other(m, *_):
            m["tuples"].append({"name": "other", "role": "candidate", "coding": "missing.jsonl"})
        case("--candidate final skips an unrelated missing candidate", other, PASS, only="final")
        case("unselected candidate is gated without --candidate", other, INCOMPLETE, name="other")
        for bad in ({"max_kld_mean_delta": float("nan")}, {"kld_abs_limit": 0.03}, {"min_coding_tasks": 2.5},
                    {"min_bench_pairs": True}, {"max_kld_p95_ratio": float("inf")}):
            try:
                evaluate({**_fixture(tmp)[0], "thresholds": bad}, tmp)
            except ValueError:
                continue
            raise AssertionError(f"bad thresholds accepted: {bad}")
        print("PASS NaN, Inf, raised ceiling, fractional and boolean thresholds -> rejected")

        radix = {"repo": "RadixArk/Qwen4-35B-A3B-Dflash2", "sha256": "50dd263e" + "1" * 56}
        case("incoai base vs RadixArk candidate (mismatch WARN)", lambda m, *_: (
            m["tuples"][2].update(drafter=radix), m.update(public_drafter=None)), PASS, "different drafters")
        r = case("incoai hash labelled RadixArk (mislabel WARN)", lambda m, *_: m["tuples"][2].update(
            drafter={**radix, "sha256": "9b707b7f542bedc1" + "0" * 48}), PASS, "is incoai/Qwen4-35B-A3B-DFlash2, but labelled")
        assert any("public Quick Start drafter" in i["msg"] for i in r["checks"])

        readme = tmp / "README.md"
        readme.write_text("hf download RadixArk/Qwen4-35B-A3B-Dflash2 --local-dir x\n", encoding="utf-8")
        assert readme_drafter(readme) == "RadixArk/Qwen4-35B-A3B-Dflash2"
        real_readme = Path(__file__).resolve().parent.parent / "README.md"
        if real_readme.is_file():
            print(f"PASS README.md Quick Start drafter parsed: {readme_drafter(real_readme)}")
        print("self-test OK")


# --------------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("manifest", type=Path, nargs="?")
    ap.add_argument("--candidate", help="Gate only this candidate tuple (others are not loaded)")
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
        report = evaluate(load(args.manifest), args.manifest.resolve().parent, args.readme, args.candidate)
        text_md, text_json = markdown(report), json.dumps(report, indent=2, allow_nan=False) + "\n"
    except (OSError, ValueError, KeyError, TypeError) as exc:
        ap.error(str(exc))
    print(text_md, end="")
    if args.out:
        args.out.with_suffix(".md").write_text(text_md, encoding="utf-8")
        args.out.with_suffix(".json").write_text(text_json, encoding="utf-8")
    return EXIT[report["verdict"]]


if __name__ == "__main__":
    sys.exit(main())
