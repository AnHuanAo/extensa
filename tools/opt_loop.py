#!/usr/bin/env python3
"""Zero-token headless verification + optimization runner for Extensa (stdlib-only, dev-only).

Runs the cheapest-first verification funnel on a candidate worktree and prints one
compact JSON scorecard (<= 26 lines) so agents never have to read raw build, test or
benchmark logs. Full logs stay on disk under `<worktree>/build/opt_loop/` (`log_dir`).

Funnel (stops at the first failing stage):
  1. protected_check  git diff vs merge-base(<base_ref>) must not touch `protected_paths`
  2. build            configure.py (only if build.ninja missing or configure.py/models changed) + ninja (at nice -n 19)
  3. cpu_test         ./build/extensa-test --cpu-only            (no GPU lock, parallel-safe)
  4. [flock gpu_lock_path]
       fast_screen    (optional --fast-screen) quiet-CPU gate + 1-pair T=0.0 --warmup pre-screen before GPU tests/KLD
       gpu_test       ./build/extensa-test
       kld_check      dump-logits vs gold logits -> tools/eval_kld.py (fail if kld > kld_limit)
       bench_ab       quiet-CPU gate + tools/bench_ab.py A/B/B/A (baseline vs candidate, or --aa noise floor)

Model/hardware specifics live in a target spec (`tools/targets/*.json`), so porting to a new
model or GPU only swaps the spec file.

  python3 tools/opt_loop.py verify --target tools/targets/qwen4_rtx5060.json --worktree ../wt \
      --baseline-bin ./build/extensa --stage-metric decode_round_ms --min-gain-ms 0.5 \
      --hypothesis "Fused foo epilogue" --record-dead-end
  python3 tools/opt_loop.py record-dead-end --title T --idea I --result R --root-cause C --rule U
  python3 tools/opt_loop.py --self-test

Exit codes: 0 = PASS, 1 = FAIL, 2 = usage/infrastructure error.
"""
import argparse
import contextlib
import fcntl
import hashlib
import json
import os
import re
import shlex
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

TOOLS_DIR = Path(__file__).resolve().parent
REPO_ROOT = TOOLS_DIR.parent
MAX_ERROR_LINES = 10
MAX_LINE_CHARS = 200
MAX_SCORECARD_LINES = 26
DEAD_END_STAGES = ("kld_check", "fast_screen", "bench_ab")  # parity / kill-line failures are dead ends; bugs are not
BUILD_NICE_LEVEL = 19
BUILD_PROC_NAMES = ("ninja", "nvcc", "g++", "cc1plus", "cicc", "ptxas", "cudafe++", "nvlink")

DEFAULT_TIMEOUTS = {
    "configure": 300, "build": 3600, "cpu_test": 900, "gpu_test": 1800,
    "dump_logits": 900, "eval_kld": 600, "fast_screen": 900, "bench_ab": 5400,
}
REQUIRED_KEYS = ("name", "models_flag", "model_dir", "vocab", "kld_limit", "gold_logits_path",
                 "gpu_lock_path", "bench_ab_args", "protected_paths")

COMPILER_ERROR_RE = re.compile(r"(fatal error:|error:|undefined reference to|error #\d+)", re.IGNORECASE)
TEST_FAIL_RE = re.compile(
    r"(\bFAIL|Assert|ASSERT|\berror\b|Aborted|Segmentation fault|terminate called|core dumped|CUDA error)",
    re.IGNORECASE)
TEST_PASS_RE = re.compile(r"(\[PASS\]|PASSED|\bPASS\b)")
DEAD_END_HEADING_RE = re.compile(r"^## (\d+)\. (.*?)\s*$")


class StageFail(Exception):
    def __init__(self, stage: str, errors: List[str]):
        super().__init__(stage)
        self.stage = stage
        self.errors = errors


class LockTimeout(Exception):
    pass


class QuietCpuTimeout(Exception):
    pass


# --------------------------------------------------------------------------- helpers

def expand(p: str) -> str:
    return os.path.abspath(os.path.expanduser(os.path.expandvars(p)))


def resolve_tool(p: Optional[str], default: Path) -> str:
    if not p:
        return str(default)
    p = os.path.expanduser(os.path.expandvars(p))
    return p if os.path.isabs(p) else str(REPO_ROOT / p)


def clip(line: str) -> str:
    line = line.rstrip()
    return line if len(line) <= MAX_LINE_CHARS else line[: MAX_LINE_CHARS - 3] + "..."


def fold_lines(text: str, pattern: "re.Pattern[str]", limit: int = MAX_ERROR_LINES,
               exclude: Optional["re.Pattern[str]"] = None) -> List[str]:
    """First `limit` unique lines matching `pattern`; fall back to the last `limit` non-empty lines."""
    seen, out = set(), []
    for raw in text.splitlines():
        line = raw.strip()
        if not line or not pattern.search(line) or (exclude is not None and exclude.search(line)):
            continue
        if line in seen:
            continue
        seen.add(line)
        out.append(clip(line))
        if len(out) >= limit:
            return out
    if out:
        return out
    tail = [clip(l.strip()) for l in text.splitlines() if l.strip()]
    return tail[-limit:]


def run_cmd(cmd: List[str], cwd: str, log_path: str, timeout: float,
            env: Optional[Dict[str, str]] = None, nice: Optional[int] = None) -> Tuple[int, str]:
    """Run cmd with stdout+stderr to log_path; kill the whole process group on timeout."""
    preexec = None
    if nice is not None and os.name == "posix" and hasattr(os, "nice"):
        def _apply_nice(target: int = nice) -> None:
            with contextlib.suppress(OSError):
                cur = os.nice(0)
                if target > cur:
                    os.nice(target - cur)
        preexec = _apply_nice
    with open(log_path, "w", encoding="utf-8", errors="replace") as log:
        prefix = f"nice -n {nice} " if preexec is not None else ""
        log.write("$ " + prefix + shlex.join(cmd) + "\n")
        log.flush()
        try:
            proc = subprocess.Popen(cmd, cwd=cwd, env=env, stdout=log, stderr=subprocess.STDOUT,
                                    stdin=subprocess.DEVNULL, start_new_session=True, preexec_fn=preexec)
        except OSError as exc:
            log.write(f"[opt_loop] exec failed: {exc}\n")
            rc = 127
        else:
            try:
                rc = proc.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                with contextlib.suppress(ProcessLookupError):
                    os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()
                log.write(f"\n[opt_loop] error: TIMEOUT after {timeout:.0f}s\n")
                rc = 124
            except BaseException:
                with contextlib.suppress(ProcessLookupError):
                    os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()
                raise
    with open(log_path, encoding="utf-8", errors="replace") as f:
        f.readline()  # skip the "$ cmd" header
        return rc, f.read()


def find_busy_build_procs(names: Tuple[str, ...] = BUILD_PROC_NAMES) -> List[str]:
    """Return active build processes matching `names` (skips self and zombie processes)."""
    if os.name != "posix":
        return []
    me = os.getpid()
    watch = set(names)
    found: List[str] = []
    if os.path.isdir("/proc"):
        try:
            entries = os.listdir("/proc")
        except OSError:
            entries = []
        for entry in entries:
            if not entry.isdigit():
                continue
            pid = int(entry)
            if pid == me:
                continue
            try:
                comm = Path("/proc", entry, "comm").read_text(encoding="utf-8", errors="replace").strip()
            except OSError:
                continue
            if comm not in watch:
                continue
            try:
                stat_txt = Path("/proc", entry, "stat").read_text(encoding="utf-8", errors="replace")
                rparen = stat_txt.rfind(")")
                if rparen != -1:
                    rest = stat_txt[rparen + 1:].lstrip()
                    if rest.startswith("Z"):
                        continue
            except OSError:
                continue
            found.append(f"{comm}({pid})")
        return sorted(found)
    for name in names:
        try:
            p = subprocess.run(["pgrep", "-x", name], capture_output=True, text=True, timeout=5)
        except (OSError, subprocess.SubprocessError):
            break
        if p.returncode == 0:
            for tok in p.stdout.split():
                if tok.isdigit() and int(tok) != me:
                    found.append(f"{name}({tok})")
    return sorted(found)


def _read_proc_stat_cpu() -> Optional[Tuple[int, int]]:
    try:
        with open("/proc/stat", encoding="utf-8") as f:
            line = f.readline()
    except OSError:
        return None
    parts = line.split()
    if len(parts) < 5 or parts[0] != "cpu":
        return None
    vals = [int(x) for x in parts[1:]]
    idle = vals[3] + (vals[4] if len(vals) > 4 else 0)
    return sum(vals), idle


def sample_cpu_util_pct(sample_s: float = 0.15) -> Optional[float]:
    """Sample instantaneous whole-host CPU busy percentage via /proc/stat."""
    s0 = _read_proc_stat_cpu()
    if s0 is None:
        return None
    time.sleep(sample_s)
    s1 = _read_proc_stat_cpu()
    if s1 is None:
        return None
    dt = s1[0] - s0[0]
    di = s1[1] - s0[1]
    if dt <= 0:
        return None
    return max(0.0, min(100.0, 100.0 * (dt - di) / dt))


def default_quiet_cpu_probe(max_load1: Optional[float] = None,
                            max_cpu_pct: Optional[float] = None,
                            sample_s: float = 0.15) -> Optional[str]:
    """Return a busy reason string if build processes or host CPU exceed thresholds, else None."""
    procs = find_busy_build_procs()
    if procs:
        return "active build process(es): " + ", ".join(procs[:6])
    if max_cpu_pct is not None:
        pct = sample_cpu_util_pct(sample_s)
        if pct is not None and pct > max_cpu_pct:
            return f"host CPU {pct:.1f}% > {max_cpu_pct:.1f}%"
    if max_load1 is not None and hasattr(os, "getloadavg"):
        with contextlib.suppress(OSError):
            load1 = os.getloadavg()[0]
            if load1 > max_load1:
                return f"1-min load {load1:.2f} > {max_load1:.2f}"
    return None


def wait_for_quiet_cpu(timeout_s: float, poll_s: float = 0.5,
                       max_load1: Optional[float] = None,
                       max_cpu_pct: Optional[float] = None,
                       probe_fn=None) -> float:
    """Wait until host CPU has no active build processes (and optional load/util <= limits)."""
    t0 = time.monotonic()
    while True:
        reason = (probe_fn() if probe_fn is not None
                  else default_quiet_cpu_probe(max_load1=max_load1, max_cpu_pct=max_cpu_pct))
        if reason is None:
            return time.monotonic() - t0
        elapsed = time.monotonic() - t0
        if elapsed >= timeout_s:
            raise QuietCpuTimeout(f"host CPU busy for > {timeout_s:.1f}s ({reason})")
        time.sleep(min(poll_s, max(0.01, timeout_s - elapsed)))


def git(worktree: str, *args: str) -> Tuple[int, str]:
    p = subprocess.run(["git", "-C", worktree, *args], capture_output=True, text=True)
    return p.returncode, p.stdout.strip() if p.returncode == 0 else p.stderr.strip()


def load_target(path: str) -> Dict[str, Any]:
    with open(path, encoding="utf-8") as f:
        spec = json.load(f)
    missing = [k for k in REQUIRED_KEYS if k not in spec]
    if missing:
        raise ValueError(f"target spec {path} missing keys: {', '.join(missing)}")
    if "kld_prompt" not in spec and "kld_prompt_file" not in spec:
        raise ValueError(f"target spec {path} needs kld_prompt or kld_prompt_file")
    timeouts = dict(DEFAULT_TIMEOUTS)
    timeouts.update(spec.get("timeouts_s", {}))
    spec["timeouts_s"] = timeouts
    return spec


@contextlib.contextmanager
def gpu_lock(path: str, timeout: float, poll: float = 0.1):
    """Exclusive OS flock on `path`; yields seconds waited. Released on exit (incl. exceptions)."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    fd = os.open(path, os.O_RDWR | os.O_CREAT, 0o666)
    t0 = time.monotonic()
    try:
        while True:
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                if time.monotonic() - t0 >= timeout:
                    raise LockTimeout(f"gpu lock {path} busy for > {timeout:.1f}s")
                time.sleep(poll)
        waited = time.monotonic() - t0
        with contextlib.suppress(OSError):
            os.ftruncate(fd, 0)
            os.write(fd, f"pid={os.getpid()} since={time.strftime('%Y-%m-%dT%H:%M:%S')}\n".encode())
        try:
            yield waited
        finally:
            fcntl.flock(fd, fcntl.LOCK_UN)
    finally:
        os.close(fd)


# --------------------------------------------------------------------------- stages

def changed_paths(worktree: str, base_ref: str) -> Tuple[List[str], Optional[str]]:
    rc, base = git(worktree, "merge-base", "HEAD", base_ref)
    note = None
    if rc != 0:
        base, note = "HEAD", f"merge-base with '{base_ref}' failed; checked uncommitted changes only"
    rc, diff = git(worktree, "diff", "--name-only", "--no-renames", base)
    if rc != 0:
        raise StageFail("protected_check", [clip(f"git diff failed: {diff}")])
    rc2, untracked = git(worktree, "ls-files", "--others", "--exclude-standard")
    paths = set(filter(None, diff.splitlines()))
    if rc2 == 0:
        paths.update(filter(None, untracked.splitlines()))
    return sorted(paths), note


def is_protected(path: str, protected: List[str]) -> bool:
    for p in protected:
        p = p.rstrip("/")
        if path == p or path.startswith(p + "/"):
            return True
    return False


def stage_protected(ctx: Dict[str, Any]) -> None:
    spec, args = ctx["spec"], ctx["args"]
    paths, note = changed_paths(ctx["worktree"], args.base_ref or spec.get("base_ref", "main"))
    if note:
        ctx["notes"].append(note)
    hits = [p for p in paths if is_protected(p, spec["protected_paths"])]
    if hits and not args.allow_protected:
        raise StageFail("protected_check", [f"protected path modified: {p}" for p in hits][:MAX_ERROR_LINES])
    if hits:
        ctx["notes"].append(f"--allow-protected: {len(hits)} protected path(s) modified")


def configure_stamp(worktree: str, models_flag: str, extra: List[str]) -> str:
    h = hashlib.sha256()
    with open(os.path.join(worktree, "configure.py"), "rb") as f:
        h.update(f.read())
    h.update(("\0" + models_flag + "\0" + "\0".join(extra)).encode())
    return h.hexdigest()


def stage_build(ctx: Dict[str, Any]) -> None:
    spec, args, wt, logs = ctx["spec"], ctx["args"], ctx["worktree"], ctx["log_dir"]
    timeouts = spec["timeouts_s"]
    t0 = time.monotonic()
    extra = list(spec.get("configure_args", []))
    stamp_path = os.path.join(wt, "build", ".opt_loop_configure.stamp")
    stamp = configure_stamp(wt, spec["models_flag"], extra)
    old = Path(stamp_path).read_text().strip() if os.path.isfile(stamp_path) else ""
    try:
        if args.reconfigure or not os.path.isfile(os.path.join(wt, "build.ninja")) or old != stamp:
            ctx["configured"] = True
            cmd = [sys.executable, "configure.py", f"--models={spec['models_flag']}", *extra]
            rc, out = run_cmd(cmd, wt, os.path.join(logs, "configure.log"), timeouts["configure"],
                              nice=BUILD_NICE_LEVEL)
            if rc != 0:
                raise StageFail("build", ["configure.py failed:"] + fold_lines(out, COMPILER_ERROR_RE,
                                                                               MAX_ERROR_LINES - 1))
            os.makedirs(os.path.dirname(stamp_path), exist_ok=True)
            Path(stamp_path).write_text(stamp + "\n")
        ninja = shlex.split(spec.get("ninja_cmd", "ninja"))
        if args.jobs:
            ninja += ["-j", str(args.jobs)]
        rc, out = run_cmd(ninja, wt, os.path.join(logs, "build.log"), timeouts["build"],
                          nice=BUILD_NICE_LEVEL)
        if rc != 0:
            raise StageFail("build", fold_lines(out, COMPILER_ERROR_RE))
        for exe in ("extensa", "extensa-test"):
            if not os.access(os.path.join(wt, "build", exe), os.X_OK):
                raise StageFail("build", [f"ninja succeeded but build/{exe} is missing"])
    finally:
        ctx["card"]["build_s"] = round(time.monotonic() - t0, 2)


def stage_test(ctx: Dict[str, Any], gpu: bool) -> None:
    name = "gpu_test" if gpu else "cpu_test"
    cmd = [os.path.join(ctx["worktree"], "build", "extensa-test")] + ([] if gpu else ["--cpu-only"])
    rc, out = run_cmd(cmd, ctx["worktree"], os.path.join(ctx["log_dir"], name + ".log"),
                      ctx["spec"]["timeouts_s"][name])
    ctx["card"][name + "_ok"] = rc == 0
    if rc != 0:
        raise StageFail(name, [f"{name} exit {rc}"] + fold_lines(out, TEST_FAIL_RE, MAX_ERROR_LINES - 1,
                                                                   exclude=TEST_PASS_RE))


def dump_logits_cmd(spec: Dict[str, Any], binary: str, out_path: str) -> List[str]:
    cmd = [binary, "dump-logits", expand(spec["model_dir"])]
    if spec.get("kld_prompt_file"):
        cmd += ["--prompt-file", resolve_tool(spec["kld_prompt_file"], REPO_ROOT)]
    else:
        cmd += ["--prompt", spec["kld_prompt"]]
    return cmd + ["--out", out_path] + [str(a) for a in spec.get("kld_dump_args", [])]


def stage_kld(ctx: Dict[str, Any]) -> None:
    spec, args, wt, logs = ctx["spec"], ctx["args"], ctx["worktree"], ctx["log_dir"]
    timeouts = spec["timeouts_s"]
    gold = expand(args.gold or spec["gold_logits_path"])
    gold_env_keys = dict(spec.get("gold_env", {"EXTENSA_DENSE_BF16": "1"}))
    cand_bin = os.path.join(wt, "build", "extensa")
    if not os.path.isfile(gold):
        if not args.build_gold:
            ctx["skips"]["kld_check"] = "gold missing (pass --build-gold)"
            return
        gold_bin = args.gold_bin or args.baseline_bin or cand_bin
        os.makedirs(os.path.dirname(gold), exist_ok=True)
        tmp_gold = f"{gold}.tmp.{os.getpid()}"
        env = dict(os.environ, **{k: str(v) for k, v in gold_env_keys.items()})
        rc, out = run_cmd(dump_logits_cmd(spec, gold_bin, tmp_gold), wt, os.path.join(logs, "gold_dump.log"),
                          timeouts["dump_logits"], env=env)
        if rc != 0 or not os.path.isfile(tmp_gold):
            with contextlib.suppress(OSError):
                os.unlink(tmp_gold)
            raise StageFail("kld_check", [f"gold dump-logits exit {rc}"] + fold_lines(out, TEST_FAIL_RE, 9))
        os.replace(tmp_gold, gold)
        ctx["notes"].append(f"built gold logits {gold}")
    cand_out = os.path.join(logs, "candidate_logits.f32")
    env = {k: v for k, v in os.environ.items() if k not in gold_env_keys}
    try:
        rc, out = run_cmd(dump_logits_cmd(spec, cand_bin, cand_out), wt, os.path.join(logs, "kld_dump.log"),
                          timeouts["dump_logits"], env=env)
        if rc != 0 or not os.path.isfile(cand_out):
            raise StageFail("kld_check", [f"candidate dump-logits exit {rc}"] + fold_lines(out, TEST_FAIL_RE, 9))
        script = resolve_tool(spec.get("eval_kld_script"), TOOLS_DIR / "eval_kld.py")
        cmd = [sys.executable, script, gold, cand_out, "--vocab", str(spec["vocab"])]
        rc, out = run_cmd(cmd, wt, os.path.join(logs, "eval_kld.log"), timeouts["eval_kld"])
    finally:
        if not args.keep_logits:
            with contextlib.suppress(OSError):
                os.unlink(cand_out)
    result = None
    for line in reversed(out.splitlines()):
        line = line.strip()
        if line.startswith("{"):
            with contextlib.suppress(ValueError):
                result = json.loads(line)
                break
    if result is None or "kld" not in result:
        raise StageFail("kld_check", [f"eval_kld exit {rc}, no JSON result"] + fold_lines(out, TEST_FAIL_RE, 9))
    card = ctx["card"]
    card["kld"] = round(float(result["kld"]), 6)
    card["top1_pct"] = round(float(result.get("top1_pct", 0.0)), 2)
    card["top5_pct"] = round(float(result.get("top5_pct", 0.0)), 2)
    limit = float(spec["kld_limit"])
    if rc != 0 or result["kld"] > limit:
        raise StageFail("kld_check", [f"KLD {result['kld']:.6f} > limit {limit} (eval_kld exit {rc}, "
                                      f"top1 {card['top1_pct']}%, top5 {card['top5_pct']}%)"])


def summarize_bench(payload: Dict[str, Any], stage_metric: Optional[str]) -> Dict[str, Any]:
    s = payload.get("summaries", {}) or {}
    r3 = lambda v: None if v is None else round(float(v), 3)  # noqa: E731
    out: Dict[str, Any] = {"mode": "aa" if payload.get("aa_mode") else "ab",
                           "pass": bool(payload.get("verdict_pass"))}
    if stage_metric and stage_metric in s:
        out["stage_metric"] = stage_metric
        out["gain_ms"] = r3(-s[stage_metric]["delta_med"])
    if "decode_tok_s" in s:
        d = s["decode_tok_s"]
        out.update(decode_tok_s_a=r3(d.get("a_med")), decode_tok_s_b=r3(d.get("b_med")),
                   decode_pct=r3(d.get("pct_med")))
    if "prefill_total_ms" in s:
        p = s["prefill_total_ms"]
        out.update(prefill_ms_a=r3(p.get("a_med")), prefill_ms_b=r3(p.get("b_med")))
    out["reasons"] = [clip(r) for r in payload.get("verdict_reasons", [])][:4]
    return out


def _override_bench_flags(base_args: List[str], kv_overrides: Dict[str, str],
                          ensure_flags: Tuple[str, ...]) -> List[str]:
    """Strip any existing occurrences of keys in `kv_overrides` and apply overrides + boolean flags."""
    out: List[str] = []
    i = 0
    while i < len(base_args):
        tok = str(base_args[i])
        if tok in kv_overrides:
            i += 2
            continue
        if any(tok.startswith(k + "=") for k in kv_overrides):
            i += 1
            continue
        out.append(tok)
        i += 1
    for flag in ensure_flags:
        if flag not in out:
            out.append(flag)
    for k, v in kv_overrides.items():
        out += [k, str(v)]
    return out


def ensure_quiet_cpu(ctx: Dict[str, Any]) -> None:
    spec, args = ctx["spec"], ctx["args"]
    if args.no_quiet_cpu_wait:
        return
    timeout_s = (args.quiet_cpu_timeout if args.quiet_cpu_timeout is not None
                 else float(spec.get("quiet_cpu_timeout_s", 300.0)))
    max_load1 = (args.quiet_cpu_max_load1 if args.quiet_cpu_max_load1 is not None
                 else spec.get("quiet_cpu_max_load1"))
    max_cpu_pct = (args.quiet_cpu_max_cpu_pct if args.quiet_cpu_max_cpu_pct is not None
                   else spec.get("quiet_cpu_max_cpu_pct"))
    poll_s = float(ctx.get("_quiet_cpu_poll_s", 0.5))
    try:
        waited = wait_for_quiet_cpu(timeout_s, poll_s=poll_s, max_load1=max_load1,
                                    max_cpu_pct=max_cpu_pct, probe_fn=ctx.get("_quiet_cpu_probe"))
    except QuietCpuTimeout as exc:
        raise StageFail("quiet_cpu", [str(exc)])
    ctx["_quiet_cpu_waited"] = float(ctx.get("_quiet_cpu_waited", 0.0)) + waited
    ctx["card"]["quiet_cpu_wait_s"] = round(ctx["_quiet_cpu_waited"], 2)


def _run_bench_stage(ctx: Dict[str, Any], *, fast_screen: bool) -> None:
    spec, args, wt, logs = ctx["spec"], ctx["args"], ctx["worktree"], ctx["log_dir"]
    stage_name = "fast_screen" if fast_screen else "bench_ab"
    cand_bin = os.path.join(wt, "build", "extensa")
    script = resolve_tool(spec.get("bench_ab_script"), TOOLS_DIR / "bench_ab.py")
    if args.baseline_bin:
        bins = ["--bin-a", expand(args.baseline_bin), "--bin-b", cand_bin]
    elif args.aa:
        if fast_screen:
            ctx["skips"][stage_name] = "--aa mode"
            return
        bins = ["--bin-a", cand_bin, "--aa"]
    else:
        ctx["skips"][stage_name] = "no --baseline-bin (pass --aa for noise floor)"
        return
    ensure_quiet_cpu(ctx)
    json_out = os.path.join(logs, stage_name + ".json")
    with contextlib.suppress(OSError):
        os.unlink(json_out)
    cmd = [sys.executable, script, *bins, "--model", expand(spec["model_dir"])]
    dflash = spec.get("dflash_dir")
    if dflash and not args.no_dflash and os.path.isdir(expand(dflash)):
        cmd += ["--dflash", expand(dflash)]
    if fast_screen:
        raw_args = [str(a) for a in (spec.get("fast_screen_args") or spec["bench_ab_args"])]
        for extra in args.bench_arg:
            raw_args += shlex.split(extra)
        cmd += _override_bench_flags(raw_args, {"--pairs": "1", "--temp": "0.0"}, ("--warmup", "--no-profile"))
        stage_metric = args.stage_metric if args.stage_metric is not None else (spec.get("stage_metric") or "decode_round_ms")
        if args.fast_screen_min_gain_ms is not None:
            fs_min_gain = args.fast_screen_min_gain_ms
        elif spec.get("fast_screen_min_gain_ms") is not None:
            fs_min_gain = float(spec["fast_screen_min_gain_ms"])
        elif args.min_gain_ms is not None:
            fs_min_gain = round(args.min_gain_ms * 0.5, 4)
        else:
            fs_min_gain = 0.0
        prompt_file = args.bench_prompt_file or spec.get("bench_prompt_file")
        if prompt_file:
            cmd += ["--prompt-file", expand(prompt_file)]
        cmd += ["--stage-metric", str(stage_metric), "--min-gain-ms", str(fs_min_gain)]
    else:
        cmd += [str(a) for a in spec["bench_ab_args"]]
        prompt_file = args.bench_prompt_file or spec.get("bench_prompt_file")
        if prompt_file:
            cmd += ["--prompt-file", expand(prompt_file)]
        stage_metric = args.stage_metric if args.stage_metric is not None else spec.get("stage_metric")
        for flag, val in (("--stage-metric", stage_metric), ("--min-gain-ms", args.min_gain_ms),
                          ("--min-decode-gain-pct", args.min_decode_gain_pct),
                          ("--max-decode-regress-pct", args.max_decode_regress_pct)):
            if val is not None:
                cmd += [flag, str(val)]
        for extra in args.bench_arg:
            cmd += shlex.split(extra)
    cmd += ["--json-out", json_out]
    rc, out = run_cmd(cmd, wt, os.path.join(logs, stage_name + ".log"), spec["timeouts_s"][stage_name])
    payload = None
    if os.path.isfile(json_out):
        with contextlib.suppress(ValueError, OSError):
            with open(json_out, encoding="utf-8") as f:
                payload = json.load(f)
    if payload is None:
        raise StageFail(stage_name, [f"{stage_name} exit {rc}, no JSON written"] + fold_lines(out, TEST_FAIL_RE, 9))
    summary = summarize_bench(payload, stage_metric)
    ctx["card"]["fast_screen" if fast_screen else "bench_summary"] = summary
    if rc != 0 or not summary["pass"]:
        kills = [r for r in summary["reasons"] if r.startswith("KILL")] or summary["reasons"]
        raise StageFail(stage_name, [f"{stage_name} exit {rc}"] + kills)


def stage_fast_screen(ctx: Dict[str, Any]) -> None:
    _run_bench_stage(ctx, fast_screen=True)


def stage_bench(ctx: Dict[str, Any]) -> None:
    _run_bench_stage(ctx, fast_screen=False)


# --------------------------------------------------------------------------- dead ends

def _one_line(s: str) -> str:
    return " ".join(str(s).split())


def _norm_title(s: str) -> str:
    return _one_line(s).casefold().rstrip(" .")


def append_dead_end(path: str, title: str, idea: str, result: str, root_cause: str, rule: str,
                    lock_timeout: float = 60.0) -> Tuple[int, bool]:
    """Append a numbered `## N. Title` section in DEAD_ENDS.md style. Returns (number, created)."""
    title = _one_line(title)
    if not title:
        raise ValueError("dead-end title must be non-empty")
    with gpu_lock(path + ".lock", lock_timeout):
        with open(path, encoding="utf-8") as f:
            text = f.read()
        lines = text.split("\n")
        heads = [(i, int(m.group(1)), m.group(2)) for i, l in enumerate(lines)
                 if (m := DEAD_END_HEADING_RE.match(l))]
        for _, num, existing in heads:
            if _norm_title(existing) == _norm_title(title):
                return num, False
        number = max((n for _, n, _ in heads), default=0) + 1
        if heads:
            j = heads[-1][0] + 1
            while j < len(lines):
                l = lines[j]
                if l.strip() == "---" or l.startswith("# ") or (l.startswith("## ")
                                                               and not DEAD_END_HEADING_RE.match(l)):
                    break
                j += 1
        else:
            j = next((i for i, l in enumerate(lines) if l.startswith("## Logging")), len(lines))
        head, tail = lines[:j], lines[j:]
        while head and not head[-1].strip():
            head.pop()
        entry = [
            f"## {number}. {title}",
            "",
            f"- **Idea:** {_one_line(idea)}",
            f"- **Observed Result:** {_one_line(result)}",
            f"- **Root Cause:** {_one_line(root_cause)}",
            f"- **Rule:** {_one_line(rule)}",
            "",
        ]
        new_lines = head + [""] + entry + tail
        new_text = "\n".join(new_lines)
        if not new_text.endswith("\n"):
            new_text += "\n"
        d = os.path.dirname(os.path.abspath(path))
        fd, tmp = tempfile.mkstemp(prefix=".dead_ends.", dir=d)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                f.write(new_text)
                f.flush()
                os.fsync(f.fileno())
            with contextlib.suppress(OSError):
                os.chmod(tmp, os.stat(path).st_mode & 0o7777)
            os.replace(tmp, path)
        except BaseException:
            with contextlib.suppress(OSError):
                os.unlink(tmp)
            raise
        return number, True


def dead_end_from_card(card: Dict[str, Any], args: argparse.Namespace) -> Tuple[str, str, str, str]:
    where = f"branch `{card.get('branch')}` @ `{card.get('head')}`"
    idea = f"{(args.idea or args.hypothesis).rstrip('. ')} ({where})."
    if card["failed_stage"] == "kld_check":
        result = (f"Parity failure: KLD `{card.get('kld')}` vs limit `{card.get('kld_limit')}` "
                  f"(top-1 `{card.get('top1_pct')}%`, top-5 `{card.get('top5_pct')}%`).")
    else:
        b = (card.get("fast_screen") if card["failed_stage"] == "fast_screen" else card.get("bench_summary")) or {}
        parts = [r for r in b.get("reasons", []) if r.startswith("KILL")] or card["errors"][:3]
        nums = []
        if "decode_tok_s_a" in b:
            nums.append(f"decode `{b['decode_tok_s_a']} -> {b['decode_tok_s_b']} tok/s` ({b['decode_pct']:+}%)")
        if "prefill_ms_a" in b:
            nums.append(f"prefill `{b['prefill_ms_a']} -> {b['prefill_ms_b']} ms`")
        label = "fast-screen `A/B/B/A`" if card["failed_stage"] == "fast_screen" else "`A/B/B/A`"
        result = f"Missed {label} kill line: " + "; ".join(parts + nums) + "."
    root = args.root_cause or ("TBD: auto-recorded by `tools/opt_loop.py`; replace with the "
                               "hardware/memory/occupancy explanation.")
    rule = args.rule or "Do not re-attempt this lever without a new hypothesis that addresses the root cause above."
    return idea, result, root, rule


# --------------------------------------------------------------------------- verify

def format_scorecard(card: Dict[str, Any], one_line: bool) -> str:
    if one_line:
        return json.dumps(card, separators=(",", ":"))
    body = ",\n".join(f"  {json.dumps(k)}: {json.dumps(v, separators=(', ', ': '))}" for k, v in card.items())
    return "{\n" + body + "\n}"


def cmd_verify(args: argparse.Namespace, *, _quiet_cpu_probe=None,
               _quiet_cpu_poll_s: float = 0.5) -> Tuple[Dict[str, Any], int]:
    t_start = time.monotonic()
    spec = load_target(args.target)
    wt = expand(args.worktree)
    log_dir = expand(args.log_dir) if args.log_dir else os.path.join(wt, "build", "opt_loop")
    os.makedirs(log_dir, exist_ok=True)
    _, head = git(wt, "rev-parse", "--short", "HEAD")
    _, branch = git(wt, "rev-parse", "--abbrev-ref", "HEAD")
    card: Dict[str, Any] = {
        "verdict": "FAIL", "failed_stage": None, "target": spec["name"], "branch": branch, "head": head,
        "hypothesis": args.hypothesis, "duration_s": 0.0, "build_s": None, "configured": False,
        "cpu_test_ok": None, "gpu_test_ok": None, "gpu_lock_wait_s": None, "quiet_cpu_wait_s": None,
        "kld": None, "top1_pct": None, "top5_pct": None, "kld_limit": spec["kld_limit"],
        "fast_screen": None, "bench_summary": None, "stages": {}, "errors": [], "notes": [], "dead_end": None,
        "log_dir": log_dir,
    }
    ctx = {"spec": spec, "args": args, "worktree": wt, "log_dir": log_dir, "card": card,
           "notes": card["notes"], "skips": {}, "_quiet_cpu_probe": _quiet_cpu_probe,
           "_quiet_cpu_poll_s": _quiet_cpu_poll_s}

    def run_stage(name: str, fn, *fargs) -> None:
        fn(ctx, *fargs)
        card["stages"][name] = ("skip: " + ctx["skips"][name]) if name in ctx["skips"] else "pass"

    def skip(name: str, why: str) -> None:
        card["stages"][name] = "skip: " + why

    try:
        run_stage("protected_check", stage_protected)
        run_stage("build", stage_build)
        card["configured"] = bool(ctx.get("configured"))
        run_stage("cpu_test", stage_test, False)
        gpu_stages: List[Tuple[str, bool, Any]] = []
        if args.fast_screen:
            gpu_stages.append(("fast_screen", args.skip_bench or args.no_gpu, stage_fast_screen))
        gpu_stages += [("gpu_test", args.skip_gpu or args.no_gpu, lambda c: stage_test(c, True)),
                       ("kld_check", args.skip_kld or args.no_gpu, stage_kld),
                       ("bench_ab", args.skip_bench or args.no_gpu, stage_bench)]
        if all(skipped for _, skipped, _ in gpu_stages):
            for name, _, _ in gpu_stages:
                skip(name, "flag")
        else:
            timeout = args.gpu_lock_timeout if args.gpu_lock_timeout is not None else \
                float(spec.get("gpu_lock_timeout_s", 3600))
            try:
                with gpu_lock(expand(spec["gpu_lock_path"]), timeout) as waited:
                    card["gpu_lock_wait_s"] = round(waited, 2)
                    for name, skipped, fn in gpu_stages:
                        if skipped:
                            skip(name, "flag")
                        else:
                            run_stage(name, fn)
            except LockTimeout as exc:
                raise StageFail("gpu_lock", [str(exc)])
        card["verdict"] = "PASS"
    except StageFail as exc:
        card["failed_stage"] = exc.stage
        card["stages"][exc.stage] = "fail"
        card["errors"] = [clip(e) for e in exc.errors][:MAX_ERROR_LINES]
    finally:
        card["configured"] = bool(ctx.get("configured"))
        card["duration_s"] = round(time.monotonic() - t_start, 2)

    if (args.record_dead_end and card["verdict"] == "FAIL" and args.hypothesis
            and card["failed_stage"] in DEAD_END_STAGES):
        path = resolve_tool(args.dead_ends or spec.get("dead_ends_path"), REPO_ROOT / "docs" / "DEAD_ENDS.md")
        num, created = append_dead_end(path, args.hypothesis, *dead_end_from_card(card, args))
        card["dead_end"] = {"number": num, "created": created}
    elif args.record_dead_end and card["verdict"] == "FAIL":
        card["notes"].append("dead end not recorded (needs --hypothesis and a kld_check/fast_screen/bench_ab failure)")
    if not args.fast_screen and card["fast_screen"] is None:
        del card["fast_screen"]
    if not card["notes"]:
        del card["notes"]
    return card, 0 if card["verdict"] == "PASS" else 1


# --------------------------------------------------------------------------- CLI

def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--self-test", action="store_true", help="Run the built-in non-GPU self-test and exit")
    sub = ap.add_subparsers(dest="cmd")

    v = sub.add_parser("verify", help="Run the cheapest-first verification funnel on a candidate worktree")
    v.add_argument("--target", default=str(TOOLS_DIR / "targets" / "qwen4_rtx5060.json"))
    v.add_argument("--worktree", default=".")
    v.add_argument("--baseline-bin", default=None, help="Incumbent extensa binary for bench_ab (A side)")
    v.add_argument("--aa", action="store_true", help="Without --baseline-bin: A/A noise floor on the candidate")
    v.add_argument("--hypothesis", default=None, help="Short lever title (used as the DEAD_ENDS.md heading)")
    v.add_argument("--stage-metric", default=None)
    v.add_argument("--min-gain-ms", type=float, default=None)
    v.add_argument("--min-decode-gain-pct", type=float, default=None)
    v.add_argument("--max-decode-regress-pct", type=float, default=None)
    v.add_argument("--bench-prompt-file", default=None)
    v.add_argument("--bench-arg", action="append", default=[], help="Extra bench_ab.py args (repeatable)")
    v.add_argument("--fast-screen", action="store_true",
                   help="Run a 1-pair T=0.0 --warmup pre-screen before gpu_test, kld_check, and full bench_ab")
    v.add_argument("--fast-screen-min-gain-ms", type=float, default=None,
                   help="Kill line for --fast-screen (default: spec fast_screen_min_gain_ms, else half --min-gain-ms, else 0.0)")
    v.add_argument("--no-dflash", action="store_true", help="Do not pass the spec's dflash_dir to bench_ab")
    v.add_argument("--quiet-cpu-timeout", type=float, default=None,
                   help="Max seconds to wait for build processes / host CPU to settle before bench_ab (default: spec)")
    v.add_argument("--quiet-cpu-max-load1", type=float, default=None,
                   help="Optional 1-min load average ceiling for quiet-CPU gate")
    v.add_argument("--quiet-cpu-max-cpu-pct", type=float, default=None,
                   help="Optional instantaneous host CPU%% ceiling for quiet-CPU gate (default: spec)")
    v.add_argument("--no-quiet-cpu-wait", action="store_true",
                   help="Skip waiting for quiet host CPU before fast_screen/bench_ab")
    v.add_argument("--skip-gpu", action="store_true", help="Skip the full GPU extensa-test")
    v.add_argument("--skip-kld", action="store_true")
    v.add_argument("--skip-bench", action="store_true")
    v.add_argument("--no-gpu", action="store_true", help="Skip every GPU stage (gpu_test, kld_check, bench_ab)")
    v.add_argument("--build-gold", action="store_true", help="Create gold logits if missing (EXTENSA_DENSE_BF16=1)")
    v.add_argument("--gold", default=None, help="Override the spec's gold_logits_path")
    v.add_argument("--gold-bin", default=None, help="Binary for --build-gold (default: baseline, else candidate)")
    v.add_argument("--keep-logits", action="store_true", help="Keep candidate_logits.f32 in log_dir")
    v.add_argument("--allow-protected", action="store_true")
    v.add_argument("--base-ref", default=None, help="Ref for the protected-path diff (default: spec base_ref)")
    v.add_argument("--reconfigure", action="store_true", help="Force configure.py")
    v.add_argument("--jobs", type=int, default=None, help="ninja -j")
    v.add_argument("--gpu-lock-timeout", type=float, default=None)
    v.add_argument("--log-dir", default=None)
    v.add_argument("--record-dead-end", action="store_true",
                   help="On kld_check/bench_ab FAIL with --hypothesis, append a DEAD_ENDS.md entry")
    v.add_argument("--dead-ends", default=None, help="DEAD_ENDS.md path (default: this repo's docs/DEAD_ENDS.md)")
    v.add_argument("--idea", default=None)
    v.add_argument("--root-cause", default=None)
    v.add_argument("--rule", default=None)
    v.add_argument("--json", action="store_true", help="Single-line JSON scorecard")
    v.add_argument("--scorecard-out", default=None, help="Also write the scorecard JSON here")

    r = sub.add_parser("record-dead-end", help="Append a numbered DEAD_ENDS.md entry (dedups by title)")
    r.add_argument("--dead-ends", default=str(REPO_ROOT / "docs" / "DEAD_ENDS.md"))
    r.add_argument("--title", required=True)
    r.add_argument("--idea", required=True)
    r.add_argument("--result", required=True)
    r.add_argument("--root-cause", required=True)
    r.add_argument("--rule", required=True)

    h = sub.add_parser("_hold-lock", help=argparse.SUPPRESS)  # self-test helper
    h.add_argument("path")
    h.add_argument("hold", type=float)
    h.add_argument("log")
    return ap


def main(argv: Optional[List[str]] = None) -> int:
    ap = build_parser()
    args = ap.parse_args(argv)
    if args.self_test:
        return run_self_test()
    if args.cmd == "verify":
        try:
            card, rc = cmd_verify(args)
        except (OSError, ValueError) as exc:
            print(json.dumps({"verdict": "ERROR", "errors": [clip(str(exc))]}))
            return 2
        text = format_scorecard(card, args.json)
        if args.scorecard_out:
            Path(args.scorecard_out).write_text(json.dumps(card, indent=1) + "\n")
        print(text)
        return rc
    if args.cmd == "record-dead-end":
        num, created = append_dead_end(args.dead_ends, args.title, args.idea, args.result,
                                       args.root_cause, args.rule)
        print(json.dumps({"number": num, "created": created, "path": args.dead_ends}))
        return 0
    if args.cmd == "_hold-lock":
        with gpu_lock(args.path, 60.0):
            t0 = time.time()
            with open(args.log, "a") as f:
                f.write(f"acquired {t0:.6f}\n")
            time.sleep(args.hold)
            with open(args.log, "a") as f:
                f.write(f"released {time.time():.6f} {t0:.6f}\n")
        return 0
    ap.print_help()
    return 2


# --------------------------------------------------------------------------- self-test

MOCK_NINJA = r'''
import os, shutil, sys
log = os.environ["MOCK_LOG"]
open(log, "a").write("ninja\n")
if os.environ.get("MOCK_NICE_LOG") and hasattr(os, "nice"):
    open(os.environ["MOCK_NICE_LOG"], "a").write(f"ninja nice={os.nice(0)}\n")
mode = os.environ.get("MOCK_BUILD_FAIL", "")
if mode == "errors":
    for i in range(40):
        print(f"[{i}/40] nvcc src/ops/k{i}.cu")
        if i % 2:
            print(f"src/ops/k{i}.cu({i}): error: identifier \"foo{i}\" is undefined")
    print("ninja: build stopped: subcommand failed.")
    sys.exit(1)
if mode == "noerr":
    for i in range(30):
        print(f"step {i}")
    sys.exit(1)
os.makedirs("build", exist_ok=True)
for exe in ("extensa", "extensa-test"):
    shutil.copy(os.path.join(os.environ["MOCK_DIR"], exe), os.path.join("build", exe))
    os.chmod(os.path.join("build", exe), 0o755)
'''

MOCK_EXTENSA_TEST = r'''
import os, sys
open(os.environ["MOCK_LOG"], "a").write("extensa-test " + " ".join(sys.argv[1:]) + "\n")
cpu = "--cpu-only" in sys.argv
if cpu and os.environ.get("MOCK_CPU_FAIL"):
    print("[PASS] sleeping weights ownership, fingerprint, pressure, fatal error and shutdown")
    for i in range(15):
        print(f"FAIL: case {i} mismatch")
        print(f"  detail {i}")
    sys.exit(1)
if not cpu and os.environ.get("MOCK_GPU_FAIL"):
    print("CUDA error: illegal memory access")
    sys.exit(1)
print("ALL EXTENSA UNIT TESTS PASSED!")
'''

MOCK_EXTENSA = r'''
import os, sys
open(os.environ["MOCK_LOG"], "a").write("extensa " + " ".join(sys.argv[1:]) + "\n")
if sys.argv[1] == "dump-logits":
    out = sys.argv[sys.argv.index("--out") + 1]
    val = "gold" if os.environ.get("EXTENSA_DENSE_BF16") == "1" else os.environ.get("MOCK_KLD", "0.001")
    open(out, "w").write(val)
'''

MOCK_EVAL_KLD = r'''
import json, os, sys
open(os.environ["MOCK_LOG"], "a").write("eval_kld\n")
gold, cand = sys.argv[1], sys.argv[2]
assert open(gold).read() == "gold", "bad gold"
kld = float(open(cand).read())
print(json.dumps({"rows": 3, "vocab": int(sys.argv[4]), "kld": kld, "top1_pct": 100.0 if kld < 0.01 else 66.67,
                  "top5_pct": 100.0, "limit": 0.025}))
sys.exit(int(kld > 0.025))
'''

MOCK_BENCH = r'''
import json, os, sys
open(os.environ["MOCK_LOG"], "a").write("bench_ab " + " ".join(sys.argv[1:]) + "\n")
a = sys.argv
out = a[a.index("--json-out") + 1]
aa = "--aa" in a
ok = aa or os.environ.get("MOCK_BENCH", "pass") == "pass"
gain = 12.0 if ok else 0.4
s = {"decode_round_ms": {"a_med": 30.0, "b_med": 30.0 - gain, "delta_med": -gain, "pct_med": -gain / 0.3},
     "decode_tok_s": {"a_med": 140.0, "b_med": 150.0 if ok else 139.0, "delta_med": 10.0 if ok else -1.0,
                      "pct_med": 7.142857 if ok else -0.714286},
     "prefill_total_ms": {"a_med": 2530.0, "b_med": 2500.0, "delta_med": -30.0, "pct_med": -1.19}}
reasons = (["A/A noise-floor run complete (no kill line applied)."] if aa else
           [f"PASS: decode_round_ms gain +{gain:.2f} ms >= min-gain 5.00 ms"] if ok else
           [f"KILL: decode_round_ms gain +{gain:.2f} ms < min-gain 5.00 ms"])
for i in range(200):
    print(f"noisy bench log line {i}")
json.dump({"aa_mode": aa, "summaries": s, "verdict_pass": ok, "verdict_reasons": reasons}, open(out, "w"))
sys.exit(0 if ok else 1)
'''

MOCK_CONFIGURE = r'''
import os, sys
open(os.environ["MOCK_LOG"], "a").write("configure " + " ".join(sys.argv[1:]) + "\n")
if os.environ.get("MOCK_NICE_LOG") and hasattr(os, "nice"):
    open(os.environ["MOCK_NICE_LOG"], "a").write(f"configure nice={os.nice(0)}\n")
open("build.ninja", "w").write("# mock\n")
'''

SAMPLE_DEAD_ENDS = """# Extensa Dead Ends & Verified Traps

Intro paragraph.

---

## 1. First Trap

- **Idea:** a
- **Observed Result:** b
- **Root Cause:** c
- **Rule:** d

## 2. Second Trap (`EXTENSA_X=1`)

- **Idea:** a
- **Observed Result:** b
- **Root Cause:** c
- **Rule:** d

---

## Retired environment switches

Text.

## Logging Future Dead Ends

1. **Idea**
"""


def run_self_test() -> int:
    results: List[Tuple[str, bool, str]] = []
    saved_env = dict(os.environ)
    tmp = tempfile.mkdtemp(prefix="opt_loop_selftest_")
    py = sys.executable

    def write_exe(path: str, body: str) -> str:
        with open(path, "w") as f:
            f.write(f"#!{py}\n{body}")
        os.chmod(path, 0o755)
        return path

    def log_lines() -> List[str]:
        p = os.environ["MOCK_LOG"]
        return open(p).read().splitlines() if os.path.exists(p) else []

    def reset_log() -> None:
        with contextlib.suppress(FileNotFoundError):
            os.unlink(os.environ["MOCK_LOG"])

    def set_env(**kw: str) -> None:
        for k in ("MOCK_BUILD_FAIL", "MOCK_CPU_FAIL", "MOCK_GPU_FAIL", "MOCK_KLD", "MOCK_BENCH"):
            os.environ.pop(k, None)
        os.environ.update(kw)

    try:
        mock_dir = os.path.join(tmp, "mock")
        os.makedirs(mock_dir)
        ninja = write_exe(os.path.join(mock_dir, "ninja"), MOCK_NINJA)
        write_exe(os.path.join(mock_dir, "extensa-test"), MOCK_EXTENSA_TEST)
        base_bin = write_exe(os.path.join(mock_dir, "extensa"), MOCK_EXTENSA)
        eval_kld = write_exe(os.path.join(mock_dir, "eval_kld.py"), MOCK_EVAL_KLD)
        bench = write_exe(os.path.join(mock_dir, "bench_ab.py"), MOCK_BENCH)
        os.environ.pop("EXTENSA_DENSE_BF16", None)
        os.environ["MOCK_DIR"] = mock_dir
        os.environ["MOCK_LOG"] = os.path.join(tmp, "calls.log")

        repo = os.path.join(tmp, "repo")
        os.makedirs(os.path.join(repo, "tools"))
        os.makedirs(os.path.join(repo, "docs"))
        os.makedirs(os.path.join(repo, "src"))
        Path(repo, "configure.py").write_text(MOCK_CONFIGURE)
        Path(repo, "tools", "eval_kld.py").write_text("# real\n")
        Path(repo, "tools", "bench_ab.py").write_text("# real\n")
        Path(repo, "docs", "DEAD_ENDS.md").write_text(SAMPLE_DEAD_ENDS)
        Path(repo, "src", "a.cpp").write_text("int a;\n")
        Path(repo, ".gitignore").write_text("build/\nbuild.ninja\n")
        genv = dict(os.environ, GIT_AUTHOR_NAME="t", GIT_AUTHOR_EMAIL="t@example.invalid",
                    GIT_COMMITTER_NAME="t", GIT_COMMITTER_EMAIL="t@example.invalid")

        def g(*a: str) -> None:
            subprocess.run(["git", "-C", repo, *a], check=True, capture_output=True, env=genv)

        g("init", "-q", "-b", "main")
        g("add", "-A")
        g("commit", "-q", "-m", "init")
        g("checkout", "-q", "-b", "cand")

        dead_ends = os.path.join(tmp, "DEAD_ENDS.md")
        Path(dead_ends).write_text(SAMPLE_DEAD_ENDS)
        gold = os.path.join(tmp, "cache", "gold.f32")
        lock_path = os.path.join(tmp, "locks", "gpu.lock")
        spec = {
            "name": "selftest", "models_flag": "qwen4_moe,inkling2_mini", "model_dir": os.path.join(tmp, "model"),
            "dflash_dir": os.path.join(tmp, "dflash"), "vocab": 248320, "kld_limit": 0.025,
            "kld_prompt": "hello", "kld_dump_args": ["--kv-mode", "int8"], "gold_logits_path": gold,
            "gpu_lock_path": lock_path, "bench_ab_args": ["--no-profile", "--pairs", "1"],
            "protected_paths": ["tools/bench_ab.py", "tools/eval_kld.py", "tools/opt_loop.py", "docs/DEAD_ENDS.md"],
            "ninja_cmd": ninja, "eval_kld_script": eval_kld, "bench_ab_script": bench,
            "dead_ends_path": dead_ends, "gpu_lock_timeout_s": 30,
        }
        spec_path = os.path.join(tmp, "spec.json")
        Path(spec_path).write_text(json.dumps(spec))
        os.makedirs(os.path.join(tmp, "dflash"))

        def verify(*extra: str, spec_file: str = spec_path,
                   quiet_cpu_probe=lambda: None, quiet_cpu_poll_s: float = 0.02) -> Tuple[Dict[str, Any], int, str]:
            args = build_parser().parse_args(["verify", "--target", spec_file, "--worktree", repo, *extra])
            card, rc = cmd_verify(args, _quiet_cpu_probe=quiet_cpu_probe, _quiet_cpu_poll_s=quiet_cpu_poll_s)
            text = format_scorecard(card, False)
            assert len(text.splitlines()) <= MAX_SCORECARD_LINES, f"scorecard {len(text.splitlines())} lines"
            assert json.loads(text) == card
            assert len(card["errors"]) <= MAX_ERROR_LINES
            return card, rc, text

        def check(name: str, fn) -> None:
            try:
                detail = fn() or ""
                results.append((name, True, detail))
            except Exception as exc:  # noqa: BLE001
                import traceback
                results.append((name, False, f"{type(exc).__name__}: {exc}\n{traceback.format_exc()}"))

        # ---------------------------------------------------------------- 1. protected-path guard
        def t_protected() -> str:
            set_env()
            reset_log()
            Path(repo, "tools", "eval_kld.py").write_text("# tampered\n")
            card, rc, _ = verify("--no-gpu")
            assert rc == 1 and card["failed_stage"] == "protected_check", card
            assert card["errors"] == ["protected path modified: tools/eval_kld.py"], card["errors"]
            assert "ninja" not in log_lines(), "build ran after protected failure"
            card, rc, _ = verify("--no-gpu", "--allow-protected")
            assert rc == 0 and card["verdict"] == "PASS", card
            g("checkout", "-q", "--", "tools/eval_kld.py")
            # committed tamper on the branch + untracked new protected file
            Path(repo, "docs", "DEAD_ENDS.md").write_text(SAMPLE_DEAD_ENDS + "\nhack\n")
            g("commit", "-qam", "tamper")
            Path(repo, "tools", "opt_loop.py").write_text("# new\n")
            card, rc, _ = verify("--no-gpu")
            assert card["failed_stage"] == "protected_check"
            assert card["errors"] == ["protected path modified: docs/DEAD_ENDS.md",
                                      "protected path modified: tools/opt_loop.py"], card["errors"]
            os.unlink(os.path.join(repo, "tools", "opt_loop.py"))
            g("reset", "-q", "--hard", "main")
            Path(repo, "src", "a.cpp").write_text("int a = 1;\n")  # unprotected edit is fine
            card, rc, _ = verify("--no-gpu")
            assert rc == 0 and card["stages"]["protected_check"] == "pass", card
            return "tamper (uncommitted, committed, untracked) blocked; --allow-protected + unprotected edits pass"

        # ---------------------------------------------------------------- 2. build error folding
        def t_build() -> str:
            set_env(MOCK_BUILD_FAIL="errors")
            with contextlib.suppress(FileNotFoundError):
                os.unlink(os.path.join(repo, "build.ninja"))
            shutil_rm(os.path.join(repo, "build"))
            reset_log()
            card, rc, _ = verify("--no-gpu")
            assert rc == 1 and card["failed_stage"] == "build", card
            assert len(card["errors"]) == 10 and all("error:" in e for e in card["errors"]), card["errors"]
            assert card["errors"][0].startswith("src/ops/k1.cu(1): error:"), card["errors"][0]
            assert card["cpu_test_ok"] is None and "cpu_test" not in card["stages"]
            assert card["configured"] is True and card["build_s"] is not None
            assert [l for l in log_lines() if l.startswith("configure")] == \
                ["configure --models=qwen4_moe,inkling2_mini"], log_lines()
            set_env(MOCK_BUILD_FAIL="noerr")
            reset_log()
            card, rc, _ = verify("--no-gpu")
            assert card["failed_stage"] == "build" and card["configured"] is False, card
            assert card["errors"] == [f"step {i}" for i in range(20, 30)], card["errors"]
            assert not any(l.startswith("configure") for l in log_lines()), "reconfigured without change"
            set_env()
            Path(repo, "configure.py").write_text(MOCK_CONFIGURE + "# changed\n")
            reset_log()
            card, rc, _ = verify("--no-gpu")
            assert rc == 0 and card["configured"] is True, card
            assert sum(l.startswith("configure") for l in log_lines()) == 1
            g("checkout", "-q", "--", "configure.py")
            return "10 compiler error lines folded from 40-step log; tail fallback; configure only on change"

        # ---------------------------------------------------------------- 3. cpu-test short-circuit
        def t_cpu() -> str:
            set_env(MOCK_CPU_FAIL="1")
            shutil_rm(os.path.dirname(lock_path))
            reset_log()
            card, rc, _ = verify("--build-gold", "--baseline-bin", base_bin)
            assert rc == 1 and card["failed_stage"] == "cpu_test" and card["cpu_test_ok"] is False, card
            assert len(card["errors"]) == 10 and card["errors"][0] == "cpu_test exit 1", card["errors"]
            assert all(e.startswith("FAIL: case") for e in card["errors"][1:]), card["errors"]
            calls = log_lines()
            assert [l for l in calls if l.startswith("extensa-test")] == ["extensa-test --cpu-only"], calls
            assert not any(l.startswith(("extensa ", "bench_ab", "eval_kld")) for l in calls), calls
            assert not os.path.exists(lock_path), "GPU lock taken after CPU test failure"
            assert card["gpu_test_ok"] is None and card["gpu_lock_wait_s"] is None
            set_env(MOCK_GPU_FAIL="1")
            card, rc, _ = verify("--skip-kld", "--skip-bench")
            assert card["failed_stage"] == "gpu_test" and card["cpu_test_ok"] is True
            assert card["errors"] == ["gpu_test exit 1", "CUDA error: illegal memory access"], card["errors"]
            return "cpu_test failure stops before GPU lock/tests/KLD/bench; gpu_test failure folded"

        # ---------------------------------------------------------------- 4. flock serialization
        def t_flock() -> str:
            lp = os.path.join(tmp, "flock", "gpu.lock")
            hold_log = os.path.join(tmp, "flock", "hold.log")
            os.makedirs(os.path.dirname(lp), exist_ok=True)
            me = str(Path(__file__).resolve())

            def holder(hold: float) -> subprocess.Popen:
                return subprocess.Popen([py, me, "_hold-lock", lp, str(hold), hold_log])

            def wait_acquired(n: int) -> None:
                deadline = time.time() + 10
                while time.time() < deadline:
                    if os.path.exists(hold_log) and open(hold_log).read().count("acquired") >= n:
                        return
                    time.sleep(0.02)
                raise AssertionError("holder never acquired lock")

            p = holder(1.0)
            wait_acquired(1)
            try:
                with gpu_lock(lp, 0.2):
                    raise AssertionError("acquired a held lock")
            except LockTimeout:
                pass
            with gpu_lock(lp, 10.0) as waited:
                assert waited >= 0.3, waited
                assert "released" in open(hold_log).read()
            p.wait()
            # exception inside the with-block must release the lock
            with contextlib.suppress(RuntimeError):
                with gpu_lock(lp, 1.0):
                    raise RuntimeError("boom")
            with gpu_lock(lp, 0.5):
                pass
            # N concurrent holders never overlap
            os.unlink(hold_log)
            procs = [holder(0.25) for _ in range(4)]
            for q in procs:
                assert q.wait(timeout=30) == 0
            spans = sorted((float(l.split()[2]), float(l.split()[1]))
                           for l in open(hold_log).read().splitlines() if l.startswith("released"))
            assert len(spans) == 4
            for (s0, e0), (s1, _) in zip(spans, spans[1:]):
                assert s1 >= e0, f"overlap {spans}"
            # verify waits on a held GPU lock, and fails cleanly on lock timeout
            set_env()
            os.unlink(hold_log)
            p = subprocess.Popen([py, me, "_hold-lock", lock_path, "0.8", hold_log])
            wait_acquired(1)
            card, rc, _ = verify("--skip-kld", "--skip-bench", "--gpu-lock-timeout", "0.2")
            assert card["failed_stage"] == "gpu_lock" and "busy" in card["errors"][0], card
            card, rc, _ = verify("--skip-kld", "--skip-bench")
            assert rc == 0 and card["gpu_lock_wait_s"] >= 0.3 and card["gpu_test_ok"] is True, card
            p.wait()
            return f"timeout, release-on-exception, 4 holders serialized, verify waited {card['gpu_lock_wait_s']}s"

        # ---------------------------------------------------------------- 5. KLD gating
        def t_kld() -> str:
            set_env()
            shutil_rm(os.path.dirname(gold))
            reset_log()
            card, rc, _ = verify("--skip-bench")
            assert rc == 0 and card["kld"] is None, card
            assert card["stages"]["kld_check"].startswith("skip: gold missing"), card["stages"]
            card, rc, _ = verify("--skip-bench", "--build-gold", "--baseline-bin", base_bin)
            assert rc == 0 and open(gold).read() == "gold", card
            assert card["kld"] == 0.001 and card["top1_pct"] == 100.0 and card["stages"]["kld_check"] == "pass"
            dumps = [l for l in log_lines() if l.startswith("extensa dump-logits")]
            assert dumps[-1].endswith("--kv-mode int8") and "--prompt hello" in dumps[-1], dumps
            assert not os.path.exists(os.path.join(card["log_dir"], "candidate_logits.f32"))
            set_env(MOCK_KLD="0.08")
            card, rc, _ = verify("--skip-bench")
            assert rc == 1 and card["failed_stage"] == "kld_check" and card["kld"] == 0.08, card
            assert card["errors"][0].startswith("KLD 0.080000 > limit 0.025 (eval_kld exit 1"), card["errors"]
            tight = dict(spec, kld_limit=0.01)
            tight_path = os.path.join(tmp, "spec_tight.json")
            Path(tight_path).write_text(json.dumps(tight))
            set_env(MOCK_KLD="0.02")
            card, rc, _ = verify("--skip-bench", spec_file=tight_path)
            assert rc == 1 and card["failed_stage"] == "kld_check", card  # eval exit 0 but > spec limit
            card, rc, _ = verify("--skip-bench")
            assert rc == 0 and card["kld"] == 0.02, card
            return "gold skip, --build-gold, pass 0.001, fail 0.08 (exit 1), fail 0.02 > spec limit 0.01"

        # ---------------------------------------------------------------- 6. bench_ab scorecard
        def t_bench() -> str:
            set_env(MOCK_BENCH="pass")
            reset_log()
            card, rc, text = verify("--skip-kld", "--baseline-bin", base_bin, "--stage-metric", "decode_round_ms",
                                    "--min-gain-ms", "5")
            b = card["bench_summary"]
            assert rc == 0 and card["verdict"] == "PASS" and b["pass"] and b["mode"] == "ab", card
            assert b["gain_ms"] == 12.0 and b["decode_tok_s_b"] == 150.0 and b["decode_pct"] == 7.143, b
            call = [l for l in log_lines() if l.startswith("bench_ab")][-1]
            for frag in (f"--bin-a {base_bin}", "--bin-b ", "--min-gain-ms 5.0", "--stage-metric decode_round_ms",
                         "--no-profile --pairs 1", f"--dflash {os.path.join(tmp, 'dflash')}"):
                assert frag in call, (frag, call)
            n_lines = len(text.splitlines())
            set_env(MOCK_BENCH="kill")
            card, rc, one = verify("--skip-kld", "--baseline-bin", base_bin, "--stage-metric", "decode_round_ms",
                                   "--min-gain-ms", "5")
            assert rc == 1 and card["failed_stage"] == "bench_ab" and card["bench_summary"]["pass"] is False
            assert card["errors"] == ["bench_ab exit 1", "KILL: decode_round_ms gain +0.40 ms < min-gain 5.00 ms"]
            card, rc, _ = verify("--skip-kld", "--aa")
            assert rc == 0 and card["bench_summary"]["mode"] == "aa", card
            assert "--aa" in [l for l in log_lines() if l.startswith("bench_ab")][-1]
            card, rc, _ = verify("--skip-kld")
            assert rc == 0 and card["stages"]["bench_ab"].startswith("skip: no --baseline-bin"), card
            one_line = format_scorecard(card, True)
            assert "\n" not in one_line and json.loads(one_line) == card
            return f"PASS/KILL/AA/skip scorecards valid JSON ({n_lines} lines <= {MAX_SCORECARD_LINES})"

        # ---------------------------------------------------------------- 7. DEAD_ENDS.md formatting
        def t_dead_ends() -> str:
            Path(dead_ends).write_text(SAMPLE_DEAD_ENDS)
            set_env(MOCK_BENCH="kill")
            card, rc, _ = verify("--skip-kld", "--baseline-bin", base_bin, "--stage-metric", "decode_round_ms",
                                 "--min-gain-ms", "5", "--hypothesis", "Fused `foo` Epilogue (`EXTENSA_FOO=1`)",
                                 "--record-dead-end", "--root-cause", "Power cap.")
            assert card["dead_end"] == {"number": 3, "created": True}, card
            text = open(dead_ends).read()
            i = text.index("## 3. Fused `foo` Epilogue (`EXTENSA_FOO=1`)")
            seg = text[i:].split("\n")
            assert seg[1] == "" and seg[2].startswith("- **Idea:** Fused `foo` Epilogue") and "branch `" in seg[2]
            assert seg[3].startswith("- **Observed Result:** Missed `A/B/B/A` kill line: KILL: decode_round_ms")
            assert "decode `140.0 -> 139.0 tok/s` (-0.714%)" in seg[3], seg[3]
            assert seg[4] == "- **Root Cause:** Power cap." and seg[5].startswith("- **Rule:** ")
            assert seg[6] == "" and seg[7] == "---" and seg[9] == "## Retired environment switches", seg[:10]
            assert text[:i].endswith("- **Rule:** d\n\n"), repr(text[i - 20:i])
            # duplicate title (case/whitespace-insensitive) is not re-appended
            card, rc, _ = verify("--skip-kld", "--baseline-bin", base_bin, "--stage-metric", "decode_round_ms",
                                 "--min-gain-ms", "5", "--hypothesis", "fused  `foo` epilogue (`EXTENSA_FOO=1`)",
                                 "--record-dead-end")
            assert card["dead_end"] == {"number": 3, "created": False}
            assert open(dead_ends).read() == text
            # PASS and non-dead-end stages never record
            set_env(MOCK_BENCH="pass")
            card, _, _ = verify("--skip-kld", "--baseline-bin", base_bin, "--hypothesis", "Passing lever",
                                "--record-dead-end")
            assert card["dead_end"] is None and open(dead_ends).read() == text
            set_env(MOCK_CPU_FAIL="1")
            card, _, _ = verify("--hypothesis", "Buggy lever", "--record-dead-end")
            assert card["dead_end"] is None and open(dead_ends).read() == text
            # KLD failure records a parity entry
            set_env(MOCK_KLD="0.5")
            card, _, _ = verify("--skip-bench", "--hypothesis", "Lossy INT4 lm_head", "--record-dead-end")
            assert card["dead_end"] == {"number": 4, "created": True}
            assert "- **Observed Result:** Parity failure: KLD `0.5` vs limit `0.025`" in open(dead_ends).read()
            # concurrent record-dead-end subprocesses get unique contiguous numbers
            me = str(Path(__file__).resolve())
            procs = [subprocess.Popen([py, me, "record-dead-end", "--dead-ends", dead_ends, "--title", f"Lever {k}",
                                       "--idea", "i", "--result", "r", "--root-cause", "c", "--rule", "u"],
                                      stdout=subprocess.PIPE, text=True) for k in range(4)]
            nums = sorted(json.loads(q.communicate()[0])["number"] for q in procs)
            assert nums == [5, 6, 7, 8], nums
            final = open(dead_ends).read()
            heads = [int(m.group(1)) for l in final.split("\n") if (m := DEAD_END_HEADING_RE.match(l))]
            assert heads == list(range(1, 9)), heads
            assert "\n\n\n" not in final and final.endswith("1. **Idea**\n")
            # against a copy of the real repo file: next number = max + 1, inserted before the trailer
            real = REPO_ROOT / "docs" / "DEAD_ENDS.md"
            if real.is_file():
                copy = os.path.join(tmp, "REAL_DEAD_ENDS.md")
                Path(copy).write_text(real.read_text())
                top = max(int(m.group(1)) for l in real.read_text().split("\n")
                          if (m := DEAD_END_HEADING_RE.match(l)))
                n, created = append_dead_end(copy, "Selftest Lever", "i", "r", "c", "u")
                after = open(copy).read()
                assert created and n == top + 1, (n, top)
                assert after.index(f"## {n}. Selftest Lever") < after.index("## Retired environment switches")
                assert f"- **Rule:** u\n\n---\n\n## Retired" in after
                assert after.replace(f"## {n}. Selftest Lever\n\n- **Idea:** i\n- **Observed Result:** r\n"
                                     f"- **Root Cause:** c\n- **Rule:** u\n\n", "") == real.read_text()
                return f"#3/#4 via verify, dedup, 4 concurrent -> 5..8; real file next = #{n}"
            return "#3/#4 via verify, dedup, 4 concurrent -> 5..8"

        # ---------------------------------------------------------------- 8. nice -n 19 build execution
        def t_nice_build() -> str:
            set_env()
            nice_log = os.path.join(tmp, "nice.log")
            with contextlib.suppress(FileNotFoundError):
                os.unlink(nice_log)
            os.environ["MOCK_NICE_LOG"] = nice_log
            try:
                card, rc, _ = verify("--no-gpu", "--reconfigure")
                assert rc == 0 and card["configured"] is True, card
            finally:
                os.environ.pop("MOCK_NICE_LOG", None)
            if os.name == "posix" and hasattr(os, "nice"):
                lines = open(nice_log).read().splitlines()
                assert len(lines) == 2, lines
                cfg_n = int(lines[0].split("nice=")[1])
                nin_n = int(lines[1].split("nice=")[1])
                assert cfg_n >= BUILD_NICE_LEVEL and nin_n >= BUILD_NICE_LEVEL, lines
                return f"configure nice={cfg_n}, ninja nice={nin_n} (>= {BUILD_NICE_LEVEL})"
            return "non-POSIX guard passed"

        # ---------------------------------------------------------------- 9. quiet-CPU gate
        def t_quiet_cpu() -> str:
            set_env(MOCK_BENCH="pass")
            # clean pass
            reset_log()
            card, rc, _ = verify("--skip-kld", "--baseline-bin", base_bin,
                                 quiet_cpu_probe=lambda: None)
            assert rc == 0 and card["quiet_cpu_wait_s"] == 0.0, card
            # busy-then-quiet wait
            calls = {"n": 0}
            def busy_twice():
                calls["n"] += 1
                return "active build process(es): ninja(4242)" if calls["n"] <= 2 else None
            card, rc, _ = verify("--skip-kld", "--baseline-bin", base_bin,
                                 "--quiet-cpu-timeout", "5.0",
                                 quiet_cpu_probe=busy_twice, quiet_cpu_poll_s=0.05)
            assert rc == 0 and calls["n"] == 3 and card["quiet_cpu_wait_s"] >= 0.05, (calls, card)
            # timeout fails at quiet_cpu BEFORE bench_ab runs
            reset_log()
            card, rc, _ = verify("--skip-kld", "--baseline-bin", base_bin,
                                 "--quiet-cpu-timeout", "0.08",
                                 quiet_cpu_probe=lambda: "active build process(es): nvcc(9999)",
                                 quiet_cpu_poll_s=0.02)
            assert rc == 1 and card["failed_stage"] == "quiet_cpu", card
            assert "nvcc(9999)" in card["errors"][0], card["errors"]
            assert not any(l.startswith("bench_ab") for l in log_lines()), log_lines()
            # --no-quiet-cpu-wait bypasses busy probe
            reset_log()
            card, rc, _ = verify("--skip-kld", "--baseline-bin", base_bin, "--no-quiet-cpu-wait",
                                 quiet_cpu_probe=lambda: "active build process(es): ptxas(7777)")
            assert rc == 0 and card["quiet_cpu_wait_s"] is None, card
            assert any(l.startswith("bench_ab") for l in log_lines()), log_lines()
            # smoke test real /proc scanner
            assert isinstance(find_busy_build_procs(), list)
            return "clean pass, busy->quiet wait, timeout blocks bench_ab, --no-quiet-cpu-wait escape hatch"

        # ---------------------------------------------------------------- 10. --fast-screen pre-screen
        def t_fast_screen() -> str:
            Path(dead_ends).write_text(SAMPLE_DEAD_ENDS)
            # FAIL short-circuits BEFORE gpu_test, kld_check, and full bench_ab (and records dead end)
            set_env(MOCK_BENCH="kill")
            reset_log()
            card, rc, _ = verify("--fast-screen", "--baseline-bin", base_bin, "--min-gain-ms", "0.5",
                                 "--hypothesis", "Fast-Screened Trap", "--record-dead-end")
            assert rc == 1 and card["failed_stage"] == "fast_screen", card
            assert card["gpu_test_ok"] is None and card["kld"] is None and card["bench_summary"] is None, card
            assert card["fast_screen"] is not None and card["fast_screen"]["pass"] is False, card
            assert card["dead_end"] == {"number": 3, "created": True}, card
            assert "Missed fast-screen `A/B/B/A` kill line" in open(dead_ends).read()
            calls = log_lines()
            assert [l for l in calls if l.startswith("extensa-test")] == ["extensa-test --cpu-only"], calls
            assert not any(l.startswith("eval_kld") for l in calls), calls
            bench_calls = [l for l in calls if l.startswith("bench_ab")]
            assert len(bench_calls) == 1, bench_calls
            for frag in ("--pairs 1", "--temp 0.0", "--warmup", "--no-profile",
                         "--stage-metric decode_round_ms", "--min-gain-ms 0.25"):
                assert frag in bench_calls[0], (frag, bench_calls[0])
            # PASS proceeds through gpu_test -> kld_check -> full bench_ab
            set_env(MOCK_BENCH="pass")
            reset_log()
            card, rc, text = verify("--fast-screen", "--fast-screen-min-gain-ms", "0.1",
                                    "--baseline-bin", base_bin, "--min-gain-ms", "0.5")
            assert rc == 0 and card["verdict"] == "PASS", card
            assert card["stages"]["fast_screen"] == "pass" and card["stages"]["gpu_test"] == "pass"
            assert card["stages"]["kld_check"] == "pass" and card["stages"]["bench_ab"] == "pass"
            assert card["fast_screen"]["pass"] is True and card["bench_summary"]["pass"] is True
            assert len(text.splitlines()) <= MAX_SCORECARD_LINES
            calls = log_lines()
            bench_calls = [l for l in calls if l.startswith("bench_ab")]
            assert len(bench_calls) == 2, bench_calls
            assert "--min-gain-ms 0.1" in bench_calls[0] and "--min-gain-ms 0.5" in bench_calls[1], bench_calls
            assert calls.index(bench_calls[0]) < calls.index("extensa-test ") < calls.index("eval_kld") < calls.index(bench_calls[1]), calls
            return "FAIL short-circuits before gpu_test/kld + logs dead end; PASS runs fast_screen->gpu_test->kld->bench_ab"

        # ---------------------------------------------------------------- 11. default target spec validation
        def t_default_spec() -> str:
            real_spec_path = str(TOOLS_DIR / "targets" / "qwen4_rtx5060.json")
            real_spec = load_target(real_spec_path)
            bargs = [str(a) for a in real_spec["bench_ab_args"]]
            fargs = [str(a) for a in real_spec.get("fast_screen_args", [])]
            assert "--temp" in bargs and bargs[bargs.index("--temp") + 1] == "0.0", bargs
            assert "--warmup" in bargs and "--no-profile" in bargs, bargs
            assert real_spec.get("stage_metric") == "decode_round_ms", real_spec
            assert float(real_spec.get("quiet_cpu_timeout_s", 0)) > 0, real_spec
            assert "--pairs" in fargs and fargs[fargs.index("--pairs") + 1] == "1", fargs
            assert "--temp" in fargs and fargs[fargs.index("--temp") + 1] == "0.0", fargs
            assert "--warmup" in fargs and "--no-profile" in fargs, fargs
            # spec default stage_metric is passed to bench_ab when --stage-metric is omitted
            spec_with_metric = dict(spec, stage_metric="decode_round_ms",
                                    bench_ab_args=["--no-profile", "--temp", "0.0", "--warmup", "--pairs", "2"])
            sm_path = os.path.join(tmp, "spec_metric.json")
            Path(sm_path).write_text(json.dumps(spec_with_metric))
            set_env(MOCK_BENCH="pass")
            reset_log()
            card, rc, _ = verify("--skip-kld", "--baseline-bin", base_bin, spec_file=sm_path)
            assert rc == 0 and card["bench_summary"]["stage_metric"] == "decode_round_ms", card
            bcall = [l for l in log_lines() if l.startswith("bench_ab")][-1]
            for frag in ("--temp 0.0", "--warmup", "--stage-metric decode_round_ms"):
                assert frag in bcall, (frag, bcall)
            return "qwen4_rtx5060.json defaults to T=0.0 + --warmup + decode_round_ms + quiet_cpu + fast_screen"

        def shutil_rm(p: str) -> None:
            import shutil
            shutil.rmtree(p, ignore_errors=True)

        check("protected-path guard", t_protected)
        check("build failure error folding (<= 10 lines)", t_build)
        check("cpu-test short-circuit", t_cpu)
        check("flock serialization", t_flock)
        check("KLD pass/fail gating", t_kld)
        check("bench_ab pass/fail scorecard JSON", t_bench)
        check("DEAD_ENDS.md formatting & auto-numbering", t_dead_ends)
        check("nice -n 19 build execution", t_nice_build)
        check("quiet-CPU wait gate & escape hatch", t_quiet_cpu)
        check("--fast-screen pre-screen short-circuit & pass", t_fast_screen)
        check("default target spec (T=0.0 + --warmup + decode_round_ms)", t_default_spec)
    finally:
        os.environ.clear()
        os.environ.update(saved_env)
        import shutil
        shutil.rmtree(tmp, ignore_errors=True)

    for name, ok, detail in results:
        print(f"{'PASS' if ok else 'FAIL'} {name}: {detail.strip()}")
    n_ok = sum(ok for _, ok, _ in results)
    print(f"opt_loop self-test: {n_ok}/{len(results)} PASS")
    return 0 if n_ok == len(results) else 1


if __name__ == "__main__":
    sys.exit(main())
