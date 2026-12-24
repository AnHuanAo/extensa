#!/usr/bin/env python3
"""Interleaved A/B/B/A benchmark judge for Extensa (dev-only, stdlib-only).

Runs paired interleaved (A, B, B, A) benchmarks of two `extensa` binaries (or A/A
noise-floor runs via --aa) with GPU idle/thermal cooldown checks, parses per-stage
prefill and decode timings + pinned host RAM + DFlash2/verify/join/wall telemetry,
computes paired B - A median/min/max deltas (canceling linear thermal drift) and
ratio-of-sums suite metrics, and enforces optional kill-line exit codes.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Tuple


DEFAULT_MODEL = os.path.expanduser("~/.local/share/models/qwen4-35b-a3b-nvfp4")

# Regexes matching Extensa stderr telemetry (src/main.cpp, engine_prefill.cpp, weights.cpp)
RE_PREFILL = re.compile(
    r"\[extensa\]\s+prefill:\s+(\d+)\s+tok\s+in\s+([0-9.]+)s\s+\(([0-9.]+)\s+tok/s"
)
RE_PREFILL_GPU = re.compile(
    r"\[prefill-gpu\s+B=(\d+)\s+borrow=(\d+)\s+streamed=([0-9.]+)GB([^\]]*)\]\s+"
    r"setup=([0-9.]+)ms\s+pref=([0-9.]+)ms\s+ple=([0-9.]+)ms\s+hc=([0-9.]+)ms\s+"
    r"gdn=([0-9.]+)ms\s+qsa=([0-9.]+)ms\s+moe=([0-9.]+)ms\s+restore=([0-9.]+)ms"
)
RE_DECODE = re.compile(
    r"\[extensa\]\s+decode:\s+(\d+)\s+tok\s+in\s+([0-9.]+)s\s+\(([0-9.]+)\s+tok/s"
    r"(?:\s*\|\s*cache hit\s+([0-9.]+)%)?"
    r"(?:\s*\|\s*ple_io\s+([0-9.]+)ms)?"
    r"(?:\s*\|\s*miss_cpu\s+([0-9.]+)ms)?\)"
    r"(?:\s*\|\s*dflash2=([0-9.]+)\s+tok/round\s+\(accept\s+([0-9.]+)%,\s*(\d+)\s+rounds)?"
)
RE_DFLASH_ROUND = re.compile(
    r"\[dflash2\s+ms/round\]\s+draft=([0-9.]+)\s+verify=([0-9.]+)\s+"
    r"rollback=([0-9.]+)\s+commit=([0-9.]+)\s+total=([0-9.]+)"
)
RE_DFLASH_WALL = re.compile(
    r"\[dflash2-wall\s+ms/round\]\s+draft=([0-9.]+)\s+target_fwd=([0-9.]+)\s+"
    r"accept=([0-9.]+)\s+verify=([0-9.]+)\s+rollback=([0-9.]+)\s+"
    r"commit=([0-9.]+)\s+total=([0-9.]+)\s+miss_cpu=([0-9.]+)\s+"
    r"decode_hit=([0-9.]+)%\s+pcie_split=([0-9.]+)/r\s+inplace=([0-9.]+)/r"
    r"(?:\s+accepted=(\d+)\s+drafted=(\d+))?"
)
RE_VERIFY_ROUND = re.compile(
    r"\[verify\s+ms/round\]\s+hc=([0-9.]+)\s+gdn=([0-9.]+)\s+qsa=([0-9.]+)\s+"
    r"moe_all=([0-9.]+)\s+lm_head=([0-9.]+)\s+ple_gpu=([0-9.]+)\s+miss_cpu=([0-9.]+)"
    r"(?:\s+decode_hit=([0-9.]+)%)?"
    r"(?:\s+pcie_split=([0-9.]+)/r)?"
    r"(?:\s+inplace=([0-9.]+)/r)?"
)
RE_JOINS_ROUND = re.compile(
    r"\[joins\s+ms/round\]\s+cpu_bubble=([0-9.]+)\s+gpu_excess=([0-9.]+)\s+"
    r"cpu_arm=([0-9.]+)\s+cpu_miss=([0-9.]+)\s*\|\s*"
    r"unique hits/round=([0-9.]+)\s+misses/round=([0-9.]+)"
)
RE_PARTIAL_PIN = re.compile(
    r"partial 2 MiB THP expert pin active:\s+([0-9.]+)\s*/\s*([0-9.]+)\s+GiB\s+pinned"
)
RE_PARTIAL_PIN_NOTE = re.compile(
    r"using partial 2 MiB THP pinning \(([0-9.]+)\s+GiB\s*/\s*([0-9.]+)\s+GiB\s+pinned"
)
RE_PAGEABLE_NOTE = re.compile(r"using laptop-safe pageable THP expert arena")

STAGE_KEYS = ("setup", "pref", "ple", "hc", "gdn", "qsa", "moe", "restore")


@dataclass
class RunMetrics:
    label: str
    run_idx: int
    exit_code: int = 0
    wall_sec: float = 0.0
    profiled: bool = False
    gpu_temp_pre_c: Optional[int] = None
    gpu_mem_pre_mib: Optional[int] = None
    gpu_telemetry_pre: Optional[Dict[str, Any]] = None
    gpu_telemetry_post: Optional[Dict[str, Any]] = None
    prefill_tokens: int = 0
    prefill_wall_ms: Optional[float] = None
    prefill_tok_s: Optional[float] = None
    prefill_stage_sum_ms: Optional[float] = None
    prefill_stage_tok_s: Optional[float] = None
    stages_ms: Dict[str, float] = field(default_factory=dict)
    streamed_gb: float = 0.0
    pageable_flag: bool = False
    decode_tokens: int = 0
    decode_wall_ms: Optional[float] = None
    decode_tok_s: Optional[float] = None
    decode_overall_hit_pct: Optional[float] = None
    ple_io_ms: Optional[float] = None
    decode_miss_cpu_total_ms: Optional[float] = None
    spec_rounds: int = 0
    spec_accepted_tokens: Optional[int] = None
    spec_drafted_tokens: Optional[int] = None
    spec_accept_pct: Optional[float] = None
    al_tok_per_round: Optional[float] = None
    decode_round_ms: Optional[float] = None
    dflash_draft_ms: Optional[float] = None
    dflash_target_fwd_ms: Optional[float] = None
    dflash_accept_ms: Optional[float] = None
    dflash_verify_ms: Optional[float] = None
    dflash_rollback_ms: Optional[float] = None
    dflash_commit_ms: Optional[float] = None
    dflash_total_ms: Optional[float] = None
    verify_hc_ms: Optional[float] = None
    verify_gdn_ms: Optional[float] = None
    verify_qsa_ms: Optional[float] = None
    verify_moe_all_ms: Optional[float] = None
    verify_lm_head_ms: Optional[float] = None
    verify_ple_gpu_ms: Optional[float] = None
    verify_miss_cpu_ms: Optional[float] = None
    verify_decode_hit_pct: Optional[float] = None
    verify_pcie_split_per_r: Optional[float] = None
    verify_inplace_per_r: Optional[float] = None
    join_cpu_bubble_ms: Optional[float] = None
    join_gpu_excess_ms: Optional[float] = None
    join_cpu_arm_ms: Optional[float] = None
    join_cpu_miss_ms: Optional[float] = None
    join_unique_hits_per_r: Optional[float] = None
    join_unique_misses_per_r: Optional[float] = None
    pinned_gib: Optional[float] = None
    pinned_total_gib: Optional[float] = None
    pin_status: str = "full"

    def effective_prefill_ms(self) -> Optional[float]:
        if self.prefill_stage_sum_ms is not None and self.prefill_stage_sum_ms > 0.0:
            return self.prefill_stage_sum_ms
        return self.prefill_wall_ms

    def get_metric(self, name: str) -> Optional[float]:
        direct = {
            "prefill_total_ms": self.effective_prefill_ms(),
            "prefill_wall_ms": self.prefill_wall_ms,
            "prefill_tok_s": self.prefill_stage_tok_s if self.prefill_stage_tok_s is not None else self.prefill_tok_s,
            "decode_tok_s": self.decode_tok_s,
            "decode_round_ms": self.decode_round_ms,
            "al_tok_per_round": self.al_tok_per_round,
            "spec_accept_pct": self.spec_accept_pct,
            "ple_io_ms": self.ple_io_ms,
            "decode_miss_cpu_total_ms": self.decode_miss_cpu_total_ms,
            "dflash_draft_ms": self.dflash_draft_ms,
            "dflash_target_fwd_ms": self.dflash_target_fwd_ms,
            "dflash_accept_ms": self.dflash_accept_ms,
            "dflash_verify_ms": self.dflash_verify_ms,
            "dflash_rollback_ms": self.dflash_rollback_ms,
            "dflash_commit_ms": self.dflash_commit_ms,
            "dflash_total_ms": self.dflash_total_ms,
            "verify_hc_ms": self.verify_hc_ms,
            "verify_gdn_ms": self.verify_gdn_ms,
            "verify_qsa_ms": self.verify_qsa_ms,
            "verify_moe_all_ms": self.verify_moe_all_ms,
            "verify_lm_head_ms": self.verify_lm_head_ms,
            "verify_ple_gpu_ms": self.verify_ple_gpu_ms,
            "verify_miss_cpu_ms": self.verify_miss_cpu_ms,
            "verify_decode_hit_pct": self.verify_decode_hit_pct,
            "verify_pcie_split_per_r": self.verify_pcie_split_per_r,
            "verify_inplace_per_r": self.verify_inplace_per_r,
            "join_cpu_bubble_ms": self.join_cpu_bubble_ms,
            "join_gpu_excess_ms": self.join_gpu_excess_ms,
            "join_cpu_arm_ms": self.join_cpu_arm_ms,
            "join_cpu_miss_ms": self.join_cpu_miss_ms,
            "join_unique_hits_per_r": self.join_unique_hits_per_r,
            "join_unique_misses_per_r": self.join_unique_misses_per_r,
            "pinned_gib": self.pinned_gib,
        }
        if name in direct:
            return direct[name]
        key = name[:-3] if name.endswith("_ms") else name
        if key in self.stages_ms:
            return self.stages_ms[key]
        return None


def parse_extensa_output(stderr_text: str, label: str = "A", run_idx: int = 0) -> RunMetrics:
    m = RunMetrics(label=label, run_idx=run_idx)

    pf = RE_PREFILL.search(stderr_text)
    if pf:
        m.prefill_tokens = int(pf.group(1))
        m.prefill_wall_ms = float(pf.group(2)) * 1000.0
        m.prefill_tok_s = float(pf.group(3))

    stage_totals: Dict[str, float] = {k: 0.0 for k in STAGE_KEYS}
    gpu_matches = list(RE_PREFILL_GPU.finditer(stderr_text))
    if gpu_matches:
        for gm in gpu_matches:
            m.streamed_gb += float(gm.group(3))
            if "pageable" in gm.group(4):
                m.pageable_flag = True
            vals = [float(gm.group(i)) for i in range(5, 13)]
            for k, v in zip(STAGE_KEYS, vals):
                stage_totals[k] += v
        m.stages_ms = stage_totals
        m.prefill_stage_sum_ms = sum(stage_totals.values())
        if m.prefill_tokens > 0 and m.prefill_stage_sum_ms > 0.0:
            m.prefill_stage_tok_s = m.prefill_tokens / (m.prefill_stage_sum_ms / 1000.0)

    dec = RE_DECODE.search(stderr_text)
    if dec:
        m.decode_tokens = int(dec.group(1))
        m.decode_wall_ms = float(dec.group(2)) * 1000.0
        m.decode_tok_s = float(dec.group(3))
        if dec.group(4) is not None:
            m.decode_overall_hit_pct = float(dec.group(4))
        if dec.group(5) is not None:
            m.ple_io_ms = float(dec.group(5))
        if dec.group(6) is not None:
            m.decode_miss_cpu_total_ms = float(dec.group(6))
        if dec.group(7) is not None:
            m.al_tok_per_round = float(dec.group(7))
        if dec.group(8) is not None:
            m.spec_accept_pct = float(dec.group(8))
        if dec.group(9) is not None:
            m.spec_rounds = int(dec.group(9))
        if m.spec_rounds > 0 and m.decode_wall_ms is not None:
            m.decode_round_ms = m.decode_wall_ms / float(m.spec_rounds)
        if m.spec_rounds > 0 and m.al_tok_per_round is not None:
            m.spec_accepted_tokens = int(round(max(0.0, m.al_tok_per_round - 1.0) * m.spec_rounds))

    df = RE_DFLASH_ROUND.search(stderr_text)
    if df:
        m.profiled = True
        m.dflash_draft_ms = float(df.group(1))
        m.dflash_verify_ms = float(df.group(2))
        m.dflash_rollback_ms = float(df.group(3))
        m.dflash_commit_ms = float(df.group(4))
        m.dflash_total_ms = float(df.group(5))

    dw = RE_DFLASH_WALL.search(stderr_text)
    if dw:
        m.dflash_draft_ms = float(dw.group(1))
        m.dflash_target_fwd_ms = float(dw.group(2))
        m.dflash_accept_ms = float(dw.group(3))
        m.dflash_verify_ms = float(dw.group(4))
        m.dflash_rollback_ms = float(dw.group(5))
        m.dflash_commit_ms = float(dw.group(6))
        m.dflash_total_ms = float(dw.group(7))
        m.verify_miss_cpu_ms = float(dw.group(8))
        m.verify_decode_hit_pct = float(dw.group(9))
        m.verify_pcie_split_per_r = float(dw.group(10))
        m.verify_inplace_per_r = float(dw.group(11))
        if dw.group(12) is not None:
            m.spec_accepted_tokens = int(dw.group(12))
        if dw.group(13) is not None:
            m.spec_drafted_tokens = int(dw.group(13))

    if m.decode_round_ms is None and m.dflash_total_ms is not None:
        m.decode_round_ms = m.dflash_total_ms

    vf = RE_VERIFY_ROUND.search(stderr_text)
    if vf:
        m.profiled = True
        m.verify_hc_ms = float(vf.group(1))
        m.verify_gdn_ms = float(vf.group(2))
        m.verify_qsa_ms = float(vf.group(3))
        m.verify_moe_all_ms = float(vf.group(4))
        m.verify_lm_head_ms = float(vf.group(5))
        m.verify_ple_gpu_ms = float(vf.group(6))
        m.verify_miss_cpu_ms = float(vf.group(7))
        if vf.group(8) is not None:
            m.verify_decode_hit_pct = float(vf.group(8))
        if vf.group(9) is not None:
            m.verify_pcie_split_per_r = float(vf.group(9))
        if vf.group(10) is not None:
            m.verify_inplace_per_r = float(vf.group(10))

    jn = RE_JOINS_ROUND.search(stderr_text)
    if jn:
        m.profiled = True
        m.join_cpu_bubble_ms = float(jn.group(1))
        m.join_gpu_excess_ms = float(jn.group(2))
        m.join_cpu_arm_ms = float(jn.group(3))
        m.join_cpu_miss_ms = float(jn.group(4))
        m.join_unique_hits_per_r = float(jn.group(5))
        m.join_unique_misses_per_r = float(jn.group(6))

    pm = RE_PARTIAL_PIN.search(stderr_text) or RE_PARTIAL_PIN_NOTE.search(stderr_text)
    if pm:
        m.pinned_gib = float(pm.group(1))
        m.pinned_total_gib = float(pm.group(2))
        m.pin_status = f"{m.pinned_gib:.2f}/{m.pinned_total_gib:.2f} GiB"
    elif RE_PAGEABLE_NOTE.search(stderr_text) or m.pageable_flag:
        m.pinned_gib = 0.0
        m.pin_status = "pageable (0.00 GiB)"
    else:
        m.pin_status = "full"

    return m


def _opt_float(token: str) -> Optional[float]:
    s = token.strip()
    if not s or s.upper() in ("N/A", "[N/A]", "ERR"):
        return None
    try:
        return float(s)
    except ValueError:
        return None


def _opt_int(token: str) -> Optional[int]:
    val = _opt_float(token)
    if val is None:
        return None
    return int(round(val))


def parse_gpu_query_line(line: str) -> Tuple[int, int]:
    """Parse one `nvidia-smi --query-gpu=temperature.gpu,memory.used` CSV line.

    Newer NVIDIA drivers (e.g. 620.x) may report `temperature.gpu` as a float
    such as `47.78` rather than an integer.
    """
    parts = line.split(",")
    if len(parts) < 2:
        raise ValueError(f"unexpected nvidia-smi line: {line!r}")
    temp_c = int(round(float(parts[0].strip())))
    mem_mib = int(round(float(parts[1].strip())))
    return temp_c, mem_mib


def parse_gpu_telemetry_line(line: str) -> Dict[str, Any]:
    """Parse lightweight nvidia-smi arm telemetry CSV line.

    Expected fields:
    temperature.gpu,memory.used,power.draw,power.limit,clocks.sm,clocks.mem,
    pcie.link.gen.current,pcie.link.gen.max,pcie.link.width.current,pcie.link.width.max
    """
    parts = [p.strip() for p in line.split(",")]
    if len(parts) < 10:
        raise ValueError(f"unexpected nvidia-smi telemetry line ({len(parts)} fields): {line!r}")
    return {
        "temp_c": _opt_int(parts[0]),
        "mem_used_mib": _opt_int(parts[1]),
        "power_draw_w": _opt_float(parts[2]),
        "power_limit_w": _opt_float(parts[3]),
        "sm_clock_mhz": _opt_int(parts[4]),
        "mem_clock_mhz": _opt_int(parts[5]),
        "pcie_gen_cur": _opt_int(parts[6]),
        "pcie_gen_max": _opt_int(parts[7]),
        "pcie_width_cur": _opt_int(parts[8]),
        "pcie_width_max": _opt_int(parts[9]),
    }


def query_gpu_telemetry() -> Optional[Dict[str, Any]]:
    """Sample power, clocks, PCIe gen/width, temperature, and memory via nvidia-smi."""
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=temperature.gpu,memory.used,power.draw,power.limit,"
                "clocks.sm,clocks.mem,pcie.link.gen.current,pcie.link.gen.max,"
                "pcie.link.width.current,pcie.link.width.max",
                "--format=csv,noheader,nounits",
            ],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=5,
        ).strip()
        if not out:
            return None
        return parse_gpu_telemetry_line(out.splitlines()[0])
    except Exception:
        return None


def query_gpu_state() -> Tuple[Optional[int], Optional[int], List[str]]:
    """Return (temp_c, mem_used_mib, compute_pids) via nvidia-smi."""
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=temperature.gpu,memory.used",
                "--format=csv,noheader,nounits",
            ],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=5,
        ).strip()
        temp_c, mem_mib = parse_gpu_query_line(out.splitlines()[0])
    except Exception:
        return None, None, []

    pids: List[str] = []
    try:
        pout = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-compute-apps=pid,process_name",
                "--format=csv,noheader",
            ],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=5,
        ).strip()
        for line in pout.splitlines():
            s = line.strip()
            if s:
                pids.append(s)
    except Exception:
        pass
    return temp_c, mem_mib, pids


def wait_for_gpu_ready(
    max_temp_c: int,
    max_mem_mib: int,
    timeout_s: float,
    min_pause_s: float,
    allow_busy_gpu: bool = False,
) -> Tuple[Optional[int], Optional[int]]:
    if min_pause_s > 0.0:
        time.sleep(min_pause_s)
    deadline = time.monotonic() + max(timeout_s, 1.0)
    last_temp: Optional[int] = None
    last_mem: Optional[int] = None
    warned = False
    while True:
        temp_c, mem_mib, pids = query_gpu_state()
        last_temp, last_mem = temp_c, mem_mib
        if temp_c is None:
            return None, None
        temp_ok = temp_c <= max_temp_c
        mem_ok = (mem_mib is None or mem_mib <= max_mem_mib) and len(pids) == 0
        if temp_ok and mem_ok:
            return temp_c, mem_mib
        if time.monotonic() >= deadline:
            if len(pids) > 0 and not allow_busy_gpu:
                raise RuntimeError(
                    f"[bench_ab] GPU remained busy past cooldown timeout "
                    f"(temp={temp_c}C, mem={mem_mib}MiB, apps={pids}); stop competing GPU apps or pass --allow-busy-gpu"
                )
            print(
                f"[bench_ab] warning: cooldown timeout reached "
                f"(temp={temp_c}C, mem={mem_mib}MiB, apps={pids}); proceeding",
                file=sys.stderr,
            )
            return temp_c, mem_mib
        if not warned:
            print(
                f"[bench_ab] waiting for GPU cooldown/idle "
                f"(temp={temp_c}C <= {max_temp_c}C, mem={mem_mib}MiB <= {max_mem_mib}MiB, apps={len(pids)})...",
                file=sys.stderr,
            )
            warned = True
        time.sleep(2.0)


def parse_env_overrides(items: List[str]) -> Dict[str, str]:
    out: Dict[str, str] = {}
    for item in items:
        if "=" not in item:
            raise ValueError(f"invalid env override '{item}' (expected KEY=VAL)")
        k, v = item.split("=", 1)
        out[k] = v
    return out


def prepare_frozen_profile_copy(src_path: str) -> str:
    """Copy a frozen expert profile to a fresh temp file for one isolated process run."""
    fd, tmp_path = tempfile.mkstemp(prefix="extensa-frozen-profile-", suffix=".bin")
    os.close(fd)
    try:
        shutil.copyfile(src_path, tmp_path)
    except Exception:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass
        raise
    return tmp_path


def resolve_sides(args: argparse.Namespace) -> Dict[str, Tuple[str, str]]:
    """Per-side (drafter dir, extra CLI args): --dflash-a/-b override --dflash, --extra-args-a/-b
    append to --extra-args. In --aa mode B is A, so B-side options are rejected."""
    if args.aa and (args.dflash_b is not None or args.extra_args_b):
        raise ValueError("--dflash-b/--extra-args-b contradict --aa (B runs the A tuple)")

    def side(dflash: Optional[str], extra: str) -> Tuple[str, str]:
        return (args.dflash if dflash is None else dflash, " ".join(x for x in (args.extra_args, extra) if x))

    a = side(args.dflash_a, args.extra_args_a)
    return {"A": a, "W": a, "B": a if args.aa else side(args.dflash_b, args.extra_args_b)}


def build_command(
    bin_path: str,
    args: argparse.Namespace,
    frozen_profile_copy: Optional[str] = None,
    side: Optional[Tuple[str, str]] = None,
) -> List[str]:
    dflash, extra_args = side if side is not None else (args.dflash, args.extra_args)
    cmd = [bin_path, "generate", args.model]
    if dflash:
        cmd += ["--dflash", dflash]
    if args.prompt_ids_file:
        cmd += ["--prompt-ids-file", args.prompt_ids_file]
    elif args.prompt is not None:
        cmd += ["--prompt", args.prompt]
    else:
        cmd += ["--prompt-file", args.prompt_file]
    cmd += [
        "--kv-mode",
        args.kv_mode,
        "--ctx",
        str(args.ctx),
        "--effort",
        args.effort,
        "--temp",
        str(args.temp),
        "--max-tokens",
        str(args.max_tokens),
        "--seed",
        str(args.seed),
    ]
    if frozen_profile_copy:
        cmd += ["--expert-profile", frozen_profile_copy, "--prefix-cache-disk-mib", "0"]
    if not getattr(args, "no_profile", False):
        cmd.append("--profile")
    if extra_args:
        cmd += shlex.split(extra_args)
    return cmd


def run_once(
    label: str,
    run_idx: int,
    bin_path: str,
    args: argparse.Namespace,
    env_extra: Dict[str, str],
) -> RunMetrics:
    temp_pre, mem_pre = (None, None)
    if not args.no_gpu_wait:
        temp_pre, mem_pre = wait_for_gpu_ready(
            args.max_gpu_temp,
            args.max_gpu_mem_mib,
            args.cooldown_timeout_s,
            args.cooldown_sec if run_idx > 0 else 0.0,
            allow_busy_gpu=getattr(args, "allow_busy_gpu", False),
        )

    telemetry_pre = query_gpu_telemetry() if not args.no_gpu_wait else None

    # Strip ambient EXTENSA_* variables so shell state cannot silently contaminate A/B runs.
    env = {k: v for k, v in os.environ.items() if not k.startswith("EXTENSA_")}
    if args.cuda_lib_dir and os.path.isdir(args.cuda_lib_dir):
        cur_ld = env.get("LD_LIBRARY_PATH", "")
        parts = [p for p in cur_ld.split(":") if p]
        if args.cuda_lib_dir not in parts:
            env["LD_LIBRARY_PATH"] = f"{args.cuda_lib_dir}:{cur_ld}" if cur_ld else args.cuda_lib_dir
    env.update(env_extra)

    frozen_copy: Optional[str] = None
    try:
        if getattr(args, "frozen_profile", ""):
            frozen_copy = prepare_frozen_profile_copy(args.frozen_profile)
        sides = getattr(args, "sides", None)
        cmd = build_command(bin_path, args, frozen_profile_copy=frozen_copy, side=sides[label] if sides else None)
        t0 = time.monotonic()
        proc = subprocess.run(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            errors="replace",
            env=env,
        )
        wall = time.monotonic() - t0
    finally:
        if frozen_copy and os.path.exists(frozen_copy):
            try:
                os.unlink(frozen_copy)
            except OSError:
                pass

    telemetry_post = query_gpu_telemetry() if not args.no_gpu_wait else None

    metrics = parse_extensa_output(proc.stderr, label=label, run_idx=run_idx)
    metrics.exit_code = proc.returncode
    metrics.wall_sec = wall
    metrics.gpu_temp_pre_c = temp_pre
    metrics.gpu_mem_pre_mib = mem_pre
    metrics.gpu_telemetry_pre = telemetry_pre
    metrics.gpu_telemetry_post = telemetry_post
    if proc.returncode != 0:
        tail = "\n".join(proc.stderr.splitlines()[-15:])
        raise RuntimeError(f"run {run_idx} ({label}) failed with exit code {proc.returncode}:\n{tail}")
    return metrics


def pair_abba_runs(runs: List[RunMetrics]) -> List[Tuple[RunMetrics, RunMetrics]]:
    """Pair interleaved [A1, B1, B2, A2, ...] quads into [(A1, B1), (A2, B2), ...].

    In each ABBA quad, (B1 - A1) and (B2 - A2) have opposite linear time-drift signs
    (+dt and -dt), so their average/median cancels linear thermal or cache drift.
    """
    if len(runs) % 4 != 0:
        raise ValueError(f"expected a multiple of 4 ABBA runs, got {len(runs)}")
    pairs: List[Tuple[RunMetrics, RunMetrics]] = []
    for base in range(0, len(runs), 4):
        a1, b1, b2, a2 = runs[base : base + 4]
        if a1.label != "A" or b1.label != "B" or b2.label != "B" or a2.label != "A":
            raise ValueError(
                f"expected ABBA quad at index {base}, got {[r.label for r in (a1, b1, b2, a2)]}"
            )
        pairs.append((a1, b1))
        pairs.append((a2, b2))
    return pairs


def compute_ratio_of_sums(runs: List[RunMetrics]) -> Dict[str, Optional[float]]:
    """Compute suite ratio-of-sums metrics across runs (never mean of per-run ratios)."""
    total_decode_tokens = sum(r.decode_tokens for r in runs)
    total_decode_wall_ms = sum(r.decode_wall_ms for r in runs if r.decode_wall_ms is not None)
    round_runs = [r for r in runs if r.spec_rounds > 0]
    total_spec_rounds = sum(r.spec_rounds for r in round_runs)
    round_wall_ms = sum(r.decode_wall_ms for r in round_runs if r.decode_wall_ms is not None)
    acc_runs = [r for r in round_runs if r.spec_accepted_tokens is not None]
    total_accepted = sum(r.spec_accepted_tokens for r in acc_runs if r.spec_accepted_tokens is not None)
    acc_rounds = sum(r.spec_rounds for r in acc_runs)

    decode_tok_s = (
        total_decode_tokens / (total_decode_wall_ms / 1000.0)
        if total_decode_tokens > 0 and total_decode_wall_ms > 0.0
        else None
    )
    decode_round_ms = (
        round_wall_ms / float(total_spec_rounds)
        if total_spec_rounds > 0 and round_wall_ms > 0.0
        else None
    )
    al_tok_per_round = (
        1.0 + float(total_accepted) / float(acc_rounds)
        if acc_rounds > 0
        else None
    )
    return {
        "n_runs": float(len(runs)),
        "total_decode_tokens": float(total_decode_tokens),
        "total_decode_wall_ms": total_decode_wall_ms,
        "total_spec_rounds": float(total_spec_rounds),
        "total_accepted_tokens": float(total_accepted),
        "decode_tok_s": decode_tok_s,
        "decode_round_ms": decode_round_ms,
        "al_tok_per_round": al_tok_per_round,
    }


def summarize_paired_metric(
    pairs: List[Tuple[RunMetrics, RunMetrics]],
    metric_name: str,
) -> Optional[Dict[str, float]]:
    a_vals: List[float] = []
    b_vals: List[float] = []
    deltas: List[float] = []
    pct_deltas: List[float] = []
    for a_run, b_run in pairs:
        av = a_run.get_metric(metric_name)
        bv = b_run.get_metric(metric_name)
        if av is None or bv is None:
            continue
        a_vals.append(av)
        b_vals.append(bv)
        d = bv - av
        deltas.append(d)
        if av != 0.0:
            pct_deltas.append(100.0 * d / av)
    if not deltas:
        return None
    return {
        "n_pairs": float(len(deltas)),
        "a_med": statistics.median(a_vals),
        "b_med": statistics.median(b_vals),
        "delta_med": statistics.median(deltas),
        "delta_mean": statistics.mean(deltas),
        "delta_min": min(deltas),
        "delta_max": max(deltas),
        "abs_delta_med": statistics.median(abs(d) for d in deltas),
        "abs_delta_max": max(abs(d) for d in deltas),
        "pct_med": statistics.median(pct_deltas) if pct_deltas else 0.0,
    }


def format_report(
    pairs: List[Tuple[RunMetrics, RunMetrics]],
    runs: List[RunMetrics],
    aa_mode: bool,
) -> Tuple[str, Dict[str, Dict[str, float]]]:
    lines: List[str] = []
    header = "A/A Noise Floor Report (Interleaved A, A, A, A)" if aa_mode else "Interleaved A/B/B/A Paired Report"
    lines.append(f"\n=== {header} ({len(pairs)} pairs, {len(runs)} runs) ===")
    lines.append("Per-run summary:")
    for r in runs:
        pf_ms = r.effective_prefill_ms()
        pf_str = f"{pf_ms:7.1f}ms" if pf_ms is not None else "    n/a"
        pft_str = f"{r.get_metric('prefill_tok_s'):7.1f}" if r.get_metric("prefill_tok_s") is not None else "    n/a"
        dec_str = f"{r.decode_tok_s:6.2f}" if r.decode_tok_s is not None else "   n/a"
        rnd_str = f"{r.decode_round_ms:5.2f}ms/r" if r.decode_round_ms is not None else "   n/a"
        al_str = f"{r.al_tok_per_round:4.2f}" if r.al_tok_per_round is not None else " n/a"
        t_str = f"{r.gpu_temp_pre_c}C" if r.gpu_temp_pre_c is not None else "n/a"
        telem_str = ""
        if r.gpu_telemetry_pre:
            tp = r.gpu_telemetry_pre
            telem_str = (
                f" | pwr={tp.get('power_draw_w')}/{tp.get('power_limit_w')}W "
                f"clk={tp.get('sm_clock_mhz')}/{tp.get('mem_clock_mhz')}MHz "
                f"pcie=Gen{tp.get('pcie_gen_cur')}(max{tp.get('pcie_gen_max')})x{tp.get('pcie_width_cur')}"
            )
        lines.append(
            f"  #{r.run_idx:02d} [{r.label}] prefill={pf_str} ({pft_str} tok/s) "
            f"decode={dec_str} tok/s ({rnd_str}, AL={al_str}, rounds={r.spec_rounds}) "
            f"| pin={r.pin_status} | pre_temp={t_str}{telem_str}"
        )

    ros_a = compute_ratio_of_sums([ar for ar, _ in pairs])
    ros_b = compute_ratio_of_sums([br for _, br in pairs])
    if ros_a["decode_round_ms"] is not None or ros_b["decode_round_ms"] is not None:
        lines.append(
            f"Ratio-of-sums A: decode_round_ms={ros_a['decode_round_ms']:.3f}ms "
            f"AL={ros_a['al_tok_per_round'] or 0.0:.3f} tok/r "
            f"decode={ros_a['decode_tok_s'] or 0.0:.2f} tok/s "
            f"(rounds={int(ros_a['total_spec_rounds'] or 0)})"
            if ros_a["decode_round_ms"] is not None
            else "Ratio-of-sums A: n/a"
        )
        lines.append(
            f"Ratio-of-sums B: decode_round_ms={ros_b['decode_round_ms']:.3f}ms "
            f"AL={ros_b['al_tok_per_round'] or 0.0:.3f} tok/r "
            f"decode={ros_b['decode_tok_s'] or 0.0:.2f} tok/s "
            f"(rounds={int(ros_b['total_spec_rounds'] or 0)})"
            if ros_b["decode_round_ms"] is not None
            else "Ratio-of-sums B: n/a"
        )

    # Check for pinning drift between A and B
    pin_warnings: List[str] = []
    for idx, (ar, br) in enumerate(pairs):
        if ar.pinned_gib is not None and br.pinned_gib is not None:
            if abs(ar.pinned_gib - br.pinned_gib) > 0.5:
                pin_warnings.append(
                    f"pair {idx}: pinned GiB drifted ({ar.pinned_gib:.2f} vs {br.pinned_gib:.2f} GiB)"
                )
        elif (ar.pinned_gib is None) != (br.pinned_gib is None):
            pin_warnings.append(f"pair {idx}: pin mode changed ({ar.pin_status} vs {br.pin_status})")
    for w in pin_warnings:
        lines.append(f"  WARNING: {w}")

    metrics_spec = [
        ("prefill_total_ms", "prefill_total", "ms"),
        ("ple", "ple", "ms"),
        ("hc", "hc", "ms"),
        ("gdn", "gdn", "ms"),
        ("qsa", "qsa", "ms"),
        ("moe", "moe", "ms"),
        ("restore", "restore", "ms"),
        ("setup", "setup", "ms"),
        ("pref", "pref", "ms"),
        ("prefill_tok_s", "prefill_tok/s", "tok/s"),
        ("decode_tok_s", "decode_tok/s", "tok/s"),
        ("decode_round_ms", "decode_round", "ms"),
        ("al_tok_per_round", "AL", "tok/r"),
        ("dflash_draft_ms", "df_draft", "ms"),
        ("dflash_target_fwd_ms", "df_tgt_fwd", "ms"),
        ("dflash_accept_ms", "df_accept", "ms"),
        ("dflash_verify_ms", "df_verify", "ms"),
        ("dflash_rollback_ms", "df_rollback", "ms"),
        ("dflash_commit_ms", "df_commit", "ms"),
        ("dflash_total_ms", "dflash_round", "ms"),
        ("verify_hc_ms", "v_hc", "ms"),
        ("verify_gdn_ms", "v_gdn", "ms"),
        ("verify_qsa_ms", "v_qsa", "ms"),
        ("verify_moe_all_ms", "v_moe_all", "ms"),
        ("verify_lm_head_ms", "verify_lm_head", "ms"),
        ("verify_ple_gpu_ms", "v_ple_gpu", "ms"),
        ("verify_miss_cpu_ms", "v_miss_cpu", "ms"),
        ("verify_decode_hit_pct", "v_decode_hit", "%"),
        ("verify_pcie_split_per_r", "v_pcie_split", "/r"),
        ("verify_inplace_per_r", "v_inplace", "/r"),
        ("join_cpu_bubble_ms", "j_cpu_bubble", "ms"),
        ("join_gpu_excess_ms", "j_gpu_excess", "ms"),
        ("join_cpu_arm_ms", "j_cpu_arm", "ms"),
        ("join_cpu_miss_ms", "j_cpu_miss", "ms"),
        ("join_unique_hits_per_r", "j_uhits", "/r"),
        ("join_unique_misses_per_r", "j_umiss", "/r"),
    ]

    lines.append("")
    lines.append(
        f"{'Metric':<20} {'A med':>10} {'B med':>10} {'B-A med':>11} "
        f"{'[min, max]':>21} {'% delta':>9}"
    )
    lines.append("-" * 86)
    summaries: Dict[str, Dict[str, float]] = {}
    for key, label, unit in metrics_spec:
        s = summarize_paired_metric(pairs, key)
        if s is None:
            continue
        summaries[key] = s
        rng = f"[{s['delta_min']:+.2f}, {s['delta_max']:+.2f}]"
        lines.append(
            f"{label + ' (' + unit + ')':<20} "
            f"{s['a_med']:>10.2f} {s['b_med']:>10.2f} {s['delta_med']:>+11.2f} "
            f"{rng:>21} {s['pct_med']:>+8.2f}%"
        )

    if aa_mode and "prefill_total_ms" in summaries:
        s = summaries["prefill_total_ms"]
        lines.append(
            f"\nA/A Noise Floor (prefill_total): median |B-A| = {s['abs_delta_med']:.2f} ms, "
            f"max |B-A| = {s['abs_delta_max']:.2f} ms"
        )
        if "decode_round_ms" in summaries:
            rs = summaries["decode_round_ms"]
            lines.append(
                f"A/A Noise Floor (decode_round):  median |B-A| = {rs['abs_delta_med']:.3f} ms, "
                f"max |B-A| = {rs['abs_delta_max']:.3f} ms"
            )
        if "decode_tok_s" in summaries:
            ds = summaries["decode_tok_s"]
            lines.append(
                f"A/A Noise Floor (decode_tok/s):  median |B-A| = {ds['abs_delta_med']:.2f} tok/s, "
                f"max |B-A| = {ds['abs_delta_max']:.2f} tok/s"
            )
    return "\n".join(lines), summaries


def evaluate_kill_lines(
    summaries: Dict[str, Dict[str, float]],
    stage_metric: str,
    min_gain_ms: Optional[float],
    min_decode_gain_pct: Optional[float],
    max_decode_regress_pct: Optional[float],
    aa_mode: bool,
) -> Tuple[bool, List[str]]:
    if aa_mode:
        return True, ["A/A noise-floor run complete (no kill line applied)."]

    ok = True
    reasons: List[str] = []

    if min_gain_ms is not None:
        s = summaries.get(stage_metric)
        if s is None:
            ok = False
            reasons.append(f"KILL: metric '{stage_metric}' missing from parsed output")
        else:
            gain_ms = -s["delta_med"]  # lower ms is faster -> positive gain = A - B
            if gain_ms >= min_gain_ms:
                reasons.append(
                    f"PASS: {stage_metric} gain {gain_ms:+.2f} ms >= min-gain {min_gain_ms:.2f} ms"
                )
            else:
                ok = False
                reasons.append(
                    f"KILL: {stage_metric} gain {gain_ms:+.2f} ms < min-gain {min_gain_ms:.2f} ms"
                )

    if min_decode_gain_pct is not None:
        ds = summaries.get("decode_tok_s")
        if ds is None:
            ok = False
            reasons.append("KILL: metric 'decode_tok_s' missing from parsed output")
        elif ds["pct_med"] >= min_decode_gain_pct:
            reasons.append(
                f"PASS: decode_tok_s delta {ds['pct_med']:+.2f}% >= min-decode-gain {min_decode_gain_pct:.2f}%"
            )
        else:
            ok = False
            reasons.append(
                f"KILL: decode_tok_s delta {ds['pct_med']:+.2f}% < min-decode-gain {min_decode_gain_pct:.2f}%"
            )

    if max_decode_regress_pct is not None:
        ds = summaries.get("decode_tok_s")
        if ds is not None and ds["pct_med"] < -abs(max_decode_regress_pct):
            ok = False
            reasons.append(
                f"KILL: decode_tok_s regressed {ds['pct_med']:+.2f}% "
                f"(exceeds -{abs(max_decode_regress_pct):.2f}% guard)"
            )

    if not reasons:
        reasons.append("DONE: no kill line specified (informational A/B/B/A).")
    return ok, reasons


def run_self_test() -> int:
    # 1. Profiled telemetry parser + ABBA linear drift cancellation
    sample_a1 = """
[extensa] partial 2 MiB THP expert pin active: 14.50 / 16.90 GiB pinned (29 slabs)
[prefill-gpu B=8406 borrow=512 streamed=9.81GB fp8tc fp4tc] setup=45.0ms pref=12.0ms ple=240.0ms hc=293.0ms gdn=540.0ms qsa=700.0ms moe=640.0ms restore=60.0ms
[extensa] prefill: 8406 tok in 2.53s (3322.5 tok/s, cache hit 28.4%)
[extensa] decode: 64 tok in 0.450s (142.22 tok/s | cache hit 78.0% | ple_io 1.0ms | miss_cpu 12.0ms) | dflash2=4.10 tok/round (accept 52.0%, 15 rounds)
[dflash2 ms/round] draft=1.72 verify=21.40 rollback=0.05 commit=0.12 total=23.29
[verify  ms/round] hc=1.20 gdn=3.10 qsa=2.40 moe_all=12.50 lm_head=1.14 ple_gpu=0.40 miss_cpu=5.20 decode_hit=78.0% pcie_split=0.5/r inplace=0.2/r
[joins  ms/round] cpu_bubble=1.80 gpu_excess=0.35 cpu_arm=4.10 cpu_miss=5.20 | unique hits/round=14.3 misses/round=2.7
"""
    # Simulate linear thermal drift (+20ms per run) + true -200ms QSA speedup in B!
    sample_b1 = (
        sample_a1.replace("qsa=700.0ms", "qsa=520.0ms")
        .replace("2.53s (3322.5 tok/s", "2.35s (3577.0 tok/s")
        .replace("0.450s (142.22 tok/s", "0.420s (152.38 tok/s")
    )
    sample_b2 = (
        sample_a1.replace("qsa=700.0ms", "qsa=540.0ms")
        .replace("2.53s (3322.5 tok/s", "2.37s (3546.8 tok/s")
        .replace("0.450s (142.22 tok/s", "0.426s (150.23 tok/s")
    )
    sample_a2 = (
        sample_a1.replace("qsa=700.0ms", "qsa=760.0ms")
        .replace("2.53s (3322.5 tok/s", "2.59s (3245.6 tok/s")
        .replace("0.450s (142.22 tok/s", "0.456s (140.35 tok/s")
    )

    runs = [
        parse_extensa_output(sample_a1, "A", 0),
        parse_extensa_output(sample_b1, "B", 1),
        parse_extensa_output(sample_b2, "B", 2),
        parse_extensa_output(sample_a2, "A", 3),
    ]
    r0 = runs[0]
    assert r0.profiled is True
    assert r0.pinned_gib == 14.50 and r0.pinned_total_gib == 16.90
    assert abs(r0.stages_ms["qsa"] - 700.0) < 1e-6
    assert abs((r0.prefill_stage_sum_ms or 0.0) - 2530.0) < 1e-6
    assert r0.spec_rounds == 15
    assert abs((r0.al_tok_per_round or 0.0) - 4.10) < 1e-6
    assert abs((r0.spec_accept_pct or 0.0) - 52.0) < 1e-6
    assert abs((r0.decode_round_ms or 0.0) - 30.0) < 1e-6  # 450ms / 15 rounds
    assert abs((r0.dflash_draft_ms or 0.0) - 1.72) < 1e-6
    assert abs((r0.dflash_verify_ms or 0.0) - 21.40) < 1e-6
    assert abs((r0.dflash_rollback_ms or 0.0) - 0.05) < 1e-6
    assert abs((r0.dflash_commit_ms or 0.0) - 0.12) < 1e-6
    assert abs((r0.verify_hc_ms or 0.0) - 1.20) < 1e-6
    assert abs((r0.verify_gdn_ms or 0.0) - 3.10) < 1e-6
    assert abs((r0.verify_qsa_ms or 0.0) - 2.40) < 1e-6
    assert abs((r0.verify_moe_all_ms or 0.0) - 12.50) < 1e-6
    assert abs((r0.verify_lm_head_ms or 0.0) - 1.14) < 1e-6
    assert abs((r0.verify_ple_gpu_ms or 0.0) - 0.40) < 1e-6
    assert abs((r0.verify_miss_cpu_ms or 0.0) - 5.20) < 1e-6
    assert abs((r0.verify_decode_hit_pct or 0.0) - 78.0) < 1e-6
    assert abs((r0.verify_pcie_split_per_r or 0.0) - 0.5) < 1e-6
    assert abs((r0.verify_inplace_per_r or 0.0) - 0.2) < 1e-6
    assert abs((r0.join_cpu_bubble_ms or 0.0) - 1.80) < 1e-6
    assert abs((r0.join_gpu_excess_ms or 0.0) - 0.35) < 1e-6
    assert abs((r0.join_cpu_arm_ms or 0.0) - 4.10) < 1e-6
    assert abs((r0.join_cpu_miss_ms or 0.0) - 5.20) < 1e-6
    assert abs((r0.join_unique_hits_per_r or 0.0) - 14.3) < 1e-6
    assert abs((r0.join_unique_misses_per_r or 0.0) - 2.7) < 1e-6

    pairs = pair_abba_runs(runs)
    qsa_summary = summarize_paired_metric(pairs, "qsa")
    assert qsa_summary is not None
    assert abs(qsa_summary["delta_med"] - (-200.0)) < 1e-6
    assert abs(qsa_summary["delta_min"] - (-220.0)) < 1e-6
    assert abs(qsa_summary["delta_max"] - (-180.0)) < 1e-6

    _, summaries = format_report(pairs, runs, aa_mode=False)
    ok_pass, _ = evaluate_kill_lines(summaries, "prefill_total_ms", 150.0, None, 2.0, False)
    assert ok_pass
    ok_kill, _ = evaluate_kill_lines(summaries, "prefill_total_ms", 250.0, None, 2.0, False)
    assert not ok_kill

    # decode_round_ms kill-line check: A=(30.0, 30.4), B=(28.0, 28.4) -> gain = +2.0 ms/r
    ok_rnd_pass, _ = evaluate_kill_lines(summaries, "decode_round_ms", 1.5, None, 2.0, False)
    assert ok_rnd_pass
    ok_rnd_kill, _ = evaluate_kill_lines(summaries, "decode_round_ms", 2.5, None, 2.0, False)
    assert not ok_rnd_kill

    # 2. Unprofiled wall telemetry parser
    sample_wall = """
[extensa] decode: 256 tok in 1.546s (165.59 tok/s | cache hit 86.2% | ple_io 61.0ms | miss_cpu 220.0ms) | dflash2=2.91 tok/round (accept 62.1%, 100 rounds)
[dflash2-wall ms/round] draft=1.65 target_fwd=12.40 accept=0.32 verify=12.72 rollback=0.06 commit=0.11 total=14.54 miss_cpu=2.20 decode_hit=86.2% pcie_split=0.8/r inplace=0.4/r accepted=191 drafted=307
"""
    rw = parse_extensa_output(sample_wall, "A", 0)
    assert rw.profiled is False
    assert rw.spec_rounds == 100
    assert rw.spec_accepted_tokens == 191
    assert rw.spec_drafted_tokens == 307
    assert abs((rw.decode_round_ms or 0.0) - 15.46) < 1e-6
    assert abs((rw.dflash_target_fwd_ms or 0.0) - 12.40) < 1e-6
    assert abs((rw.dflash_accept_ms or 0.0) - 0.32) < 1e-6
    assert abs((rw.verify_pcie_split_per_r or 0.0) - 0.8) < 1e-6
    assert abs((rw.verify_inplace_per_r or 0.0) - 0.4) < 1e-6

    # 3. Ratio-of-sums vs naive average-of-ratios
    ros_runs = [
        parse_extensa_output(
            "[extensa] decode: 20 tok in 0.200s (100.0 tok/s) | dflash2=2.00 tok/round (accept 50.0%, 10 rounds)\n"
            "[dflash2-wall ms/round] draft=1.0 target_fwd=10.0 accept=0.2 verify=10.2 rollback=0.1 commit=0.1 total=11.4 miss_cpu=1.0 decode_hit=80.0% pcie_split=0.0/r inplace=0.0/r accepted=10 drafted=20\n",
            "A",
            0,
        ),
        parse_extensa_output(
            "[extensa] decode: 270 tok in 0.900s (300.0 tok/s) | dflash2=4.00 tok/round (accept 75.0%, 90 rounds)\n"
            "[dflash2-wall ms/round] draft=1.0 target_fwd=8.0 accept=0.2 verify=8.2 rollback=0.1 commit=0.1 total=9.4 miss_cpu=1.0 decode_hit=90.0% pcie_split=0.0/r inplace=0.0/r accepted=270 drafted=360\n",
            "A",
            1,
        ),
    ]
    ros = compute_ratio_of_sums(ros_runs)
    # Ratio-of-sums: (200 + 900) / (10 + 90) = 11.0 ms/r (NOT naive mean (20 + 10)/2 = 15.0 ms/r!)
    assert abs((ros["decode_round_ms"] or 0.0) - 11.0) < 1e-6
    # AL: 1 + (10 + 270) / (10 + 90) = 3.80 (NOT naive mean (2 + 4)/2 = 3.0!)
    assert abs((ros["al_tok_per_round"] or 0.0) - 3.80) < 1e-6

    # 4. --no-profile & --frozen-profile command building and temp-copy isolation
    with tempfile.TemporaryDirectory() as td:
        orig_prof = os.path.join(td, "frozen.bin")
        with open(orig_prof, "wb") as f:
            f.write(b"FROZEN_PROFILE_BYTES_12345")

        ns_prof = argparse.Namespace(
            model="M",
            dflash="D",
            prompt_ids_file="",
            prompt="hi",
            prompt_file="",
            kv_mode="int4",
            ctx=131072,
            effort="off",
            temp=0.7,
            max_tokens=64,
            seed=100,
            no_profile=False,
            frozen_profile="",
            extra_args="",
        )
        cmd_prof = build_command("./extensa", ns_prof)
        assert "--profile" in cmd_prof
        assert "--expert-profile" not in cmd_prof

        ns_unprof = argparse.Namespace(**vars(ns_prof))
        ns_unprof.no_profile = True
        ns_unprof.frozen_profile = orig_prof
        tmp_copy = prepare_frozen_profile_copy(orig_prof)
        assert tmp_copy != orig_prof and os.path.exists(tmp_copy)
        cmd_unprof = build_command("./extensa", ns_unprof, frozen_profile_copy=tmp_copy)
        assert "--profile" not in cmd_unprof
        idx_ep = cmd_unprof.index("--expert-profile")
        assert cmd_unprof[idx_ep + 1] == tmp_copy
        idx_pc = cmd_unprof.index("--prefix-cache-disk-mib")
        assert cmd_unprof[idx_pc + 1] == "0"
        with open(tmp_copy, "wb") as f:
            f.write(b"MUTATED_BY_CHILD_PROCESS")
        with open(orig_prof, "rb") as f:
            assert f.read() == b"FROZEN_PROFILE_BYTES_12345"
        os.unlink(tmp_copy)

        # Also test run_once cleans up its temp copy on a fake python binary
        fake_bin = os.path.join(td, "fake_extensa.py")
        seen_path_file = os.path.join(td, "seen_path.txt")
        with open(fake_bin, "w", encoding="utf-8") as f:
            f.write(
                "#!/usr/bin/env python3\n"
                "import sys\n"
                "args = sys.argv[1:]\n"
                "assert '--profile' not in args, f'unexpected --profile in {args}'\n"
                "ep = args[args.index('--expert-profile') + 1]\n"
                "pc = args[args.index('--prefix-cache-disk-mib') + 1]\n"
                "assert pc == '0'\n"
                f"open({seen_path_file!r}, 'w').write(ep)\n"
                "open(ep, 'wb').write(b'CHILD_OVERWRITE')\n"
                "sys.stderr.write('[extensa] decode: 10 tok in 0.100s (100.0 tok/s) | dflash2=2.00 tok/round (accept 50.0%, 10 rounds)\\n')\n"
            )
        os.chmod(fake_bin, 0o755)
        ns_unprof.no_gpu_wait = True
        ns_unprof.cuda_lib_dir = ""
        rm = run_once("A", 0, fake_bin, ns_unprof, {})
        assert rm.spec_rounds == 10
        with open(seen_path_file, "r", encoding="utf-8") as f:
            used_tmp = f.read().strip()
        assert used_tmp != orig_prof
        assert not os.path.exists(used_tmp), "temp frozen profile copy was not cleaned up"
        with open(orig_prof, "rb") as f:
            assert f.read() == b"FROZEN_PROFILE_BYTES_12345"

    # 4b. Per-side drafter / extra args: recorded explicitly instead of hidden in wrapper scripts
    ns_side = argparse.Namespace(**vars(ns_prof))
    for k, v in dict(aa=False, dflash="D", dflash_a=None, dflash_b="D2", extra_args="--kv-mode int8",
                     extra_args_a="", extra_args_b="--lora 'my adapter'").items():
        setattr(ns_side, k, v)
    sides = resolve_sides(ns_side)
    assert sides["A"] == sides["W"] == ("D", "--kv-mode int8")
    assert sides["B"] == ("D2", "--kv-mode int8 --lora 'my adapter'")
    cmd_b = build_command("./extensa", ns_side, side=sides["B"])
    assert cmd_b[cmd_b.index("--dflash") + 1] == "D2" and cmd_b[-2:] == ["--lora", "my adapter"]
    cmd_a = build_command("./extensa", ns_side, side=sides["A"])
    assert cmd_a[cmd_a.index("--dflash") + 1] == "D" and "--lora" not in cmd_a
    ns_side.dflash_a = ""  # explicit empty disables the drafter on A only
    assert resolve_sides(ns_side)["A"][0] == "" and "--dflash" not in build_command("./extensa", ns_side,
                                                                                      side=resolve_sides(ns_side)["A"])
    ns_side.aa = True
    try:
        resolve_sides(ns_side)
    except ValueError:
        pass
    else:
        raise AssertionError("--aa with B-side options accepted")
    ns_side.dflash_b, ns_side.extra_args_b = None, ""
    assert resolve_sides(ns_side)["B"] == resolve_sides(ns_side)["A"]

    # 5. GPU query & telemetry CSV parsing
    assert parse_gpu_query_line("47.78, 2") == (48, 2)
    assert parse_gpu_query_line("52, 512") == (52, 512)
    assert parse_gpu_query_line("44.34, 12.6") == (44, 13)
    telem = parse_gpu_telemetry_line("51.2, 6400, 58.4, 60.0, 2400, 12001, 5, 5, 8, 8")
    assert telem["power_draw_w"] == 58.4 and telem["power_limit_w"] == 60.0
    assert telem["sm_clock_mhz"] == 2400 and telem["mem_clock_mhz"] == 12001
    assert telem["pcie_gen_cur"] == 5 and telem["pcie_width_cur"] == 8

    # 6. Suite manifest sanity check (if present)
    suite_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "suites", "chat_6prompt.json")
    assert os.path.isfile(suite_path), f"missing suite manifest: {suite_path}"
    with open(suite_path, "r", encoding="utf-8") as f:
        suite = json.load(f)
    assert suite["temperature"] == 0.7
    assert len(suite["prompts"]) == 6
    assert [p["seed"] for p in suite["prompts"]] == [100, 101, 102, 103, 104, 105]
    assert [p["id"] for p in suite["prompts"]] == [
        "coding_1",
        "coding_2",
        "tech_qa_1",
        "tech_qa_2",
        "reasoning_1",
        "creative_1",
    ]

    print(
        "[PASS] bench_ab.py self-test (parser, wall/joins telemetry, --no-profile, "
        "--frozen-profile cleanup, per-side drafter/extra args, ratio-of-sums, decode_round_ms kill-line, nvidia-smi telemetry, suite manifest)"
    )
    return 0


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(
        description="Interleaved A/B/B/A benchmark judge for Extensa (stdlib-only, dev-only)."
    )
    ap.add_argument("--bin-a", help="Incumbent extensa binary path")
    ap.add_argument("--bin-b", help="Candidate extensa binary path (omitted in --aa mode)")
    ap.add_argument("--aa", action="store_true", help="Run A/A noise-floor measurement using --bin-a")
    ap.add_argument("--model", default=DEFAULT_MODEL, help="Model directory path")
    ap.add_argument("--dflash", default="", help="Optional DFlash2 drafter directory (both sides)")
    ap.add_argument("--dflash-a", default=None, help="Drafter directory for A only (overrides --dflash; '' = none)")
    ap.add_argument("--dflash-b", default=None, help="Drafter directory for B only (overrides --dflash; '' = none)")
    ap.add_argument("--prompt-file", default="", help="Prompt file path")
    ap.add_argument("--prompt-ids-file", default="", help="Optional pre-tokenized IDs file")
    ap.add_argument("--prompt", default=None, help="Optional inline prompt text")
    ap.add_argument("--kv-mode", default="int4", choices=("int4", "int8", "auto"))
    ap.add_argument("--ctx", type=int, default=131072)
    ap.add_argument("--effort", default="off")
    ap.add_argument("--temp", type=float, default=0.0)
    ap.add_argument("--max-tokens", type=int, default=64)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument(
        "--pairs",
        type=int,
        default=1,
        help="Number of ABBA quads (1 quad = A,B,B,A = 2 paired measurements; default 1)",
    )
    ap.add_argument("--warmup", action="store_true", help="Run one discarded A warmup before ABBA")
    ap.add_argument(
        "--no-profile",
        action="store_true",
        help="Omit --profile so unprofiled production paths (overlap/probing/deferred combine) are measured",
    )
    ap.add_argument(
        "--frozen-profile",
        default="",
        help="Copy PATH to a fresh temp file per run, passing --expert-profile <tmp> --prefix-cache-disk-mib 0",
    )
    ap.add_argument(
        "--stage-metric",
        default="prefill_total_ms",
        help="Metric checked by --min-gain-ms (prefill_total_ms, decode_round_ms, qsa, gdn, moe, hc, ple, restore, dflash_total_ms, verify_lm_head_ms, etc.)",
    )
    ap.add_argument(
        "--min-gain-ms",
        type=float,
        default=None,
        help="Kill line: require median (A - B) >= X ms on --stage-metric (exit 1 if missed)",
    )
    ap.add_argument(
        "--min-decode-gain-pct",
        type=float,
        default=None,
        help="Kill line: require median decode tok/s gain >= X%% (exit 1 if missed)",
    )
    ap.add_argument(
        "--max-decode-regress-pct",
        type=float,
        default=None,
        help="Regression guard: fail if median decode tok/s drops by more than X%%",
    )
    ap.add_argument("--max-gpu-temp", type=int, default=60, help="Wait until GPU temp <= C before each run")
    ap.add_argument("--max-gpu-mem-mib", type=int, default=600, help="Wait until GPU mem <= MiB and 0 compute apps")
    ap.add_argument("--cooldown-timeout-s", type=float, default=90.0, help="Max wait seconds for GPU cooldown")
    ap.add_argument("--cooldown-sec", type=float, default=3.0, help="Min pause seconds between runs")
    ap.add_argument("--no-gpu-wait", action="store_true", help="Skip nvidia-smi cooldown/idle wait")
    ap.add_argument(
        "--allow-busy-gpu",
        action="store_true",
        help="Proceed with a warning instead of failing if compute apps still hold GPU memory after cooldown timeout",
    )
    ap.add_argument("--cuda-lib-dir", default="/opt/cuda/lib64", help="Prepended to LD_LIBRARY_PATH if present")
    ap.add_argument("--env-a", action="append", default=[], help="Extra KEY=VAL env for A (repeatable)")
    ap.add_argument("--env-b", action="append", default=[], help="Extra KEY=VAL env for B (repeatable)")
    ap.add_argument("--extra-args", default="", help="Extra CLI args forwarded to both binaries")
    ap.add_argument("--extra-args-a", default="", help="Extra CLI args for A only, after --extra-args")
    ap.add_argument("--extra-args-b", default="", help="Extra CLI args for B only, after --extra-args (e.g. '--lora DIR')")
    ap.add_argument("--json-out", default="", help="Optional path to write full JSON results")
    ap.add_argument("--self-test", action="store_true", help="Run built-in non-GPU parser/math self-test and exit")
    args = ap.parse_args(argv)

    if args.self_test:
        return run_self_test()

    if not args.bin_a:
        ap.error("--bin-a is required")
    bin_b = args.bin_a if args.aa else args.bin_b
    if not bin_b:
        ap.error("--bin-b is required unless --aa is set")
    if args.pairs < 1:
        ap.error("--pairs must be >= 1")
    if args.frozen_profile and not os.path.isfile(args.frozen_profile):
        ap.error(f"--frozen-profile not found: {args.frozen_profile}")
    try:
        args.sides = resolve_sides(args)
    except ValueError as exc:
        ap.error(str(exc))

    env_a = parse_env_overrides(args.env_a)
    env_b = env_a if args.aa else parse_env_overrides(args.env_b)

    if args.warmup:
        print("[bench_ab] running discarded warmup (A)...", file=sys.stderr)
        run_once("W", -1, args.bin_a, args, env_a)

    schedule: List[Tuple[str, str, Dict[str, str]]] = []
    for _ in range(args.pairs):
        schedule.extend(
            [
                ("A", args.bin_a, env_a),
                ("B", bin_b, env_b),
                ("B", bin_b, env_b),
                ("A", args.bin_a, env_a),
            ]
        )

    runs: List[RunMetrics] = []
    for idx, (lbl, bpath, eovr) in enumerate(schedule):
        print(f"[bench_ab] run {idx + 1}/{len(schedule)} [{lbl}] ({os.path.basename(bpath)})...", file=sys.stderr)
        runs.append(run_once(lbl, idx, bpath, args, eovr))

    pairs = pair_abba_runs(runs)
    report_txt, summaries = format_report(pairs, runs, aa_mode=args.aa)
    print(report_txt)

    ok, reasons = evaluate_kill_lines(
        summaries,
        stage_metric=args.stage_metric,
        min_gain_ms=args.min_gain_ms,
        min_decode_gain_pct=args.min_decode_gain_pct,
        max_decode_regress_pct=args.max_decode_regress_pct,
        aa_mode=args.aa,
    )
    print("\nVerdict:")
    for r in reasons:
        print(f"  {r}")

    if args.json_out:
        payload = {
            "aa_mode": args.aa,
            "no_profile": args.no_profile,
            "frozen_profile": args.frozen_profile,
            "bin_a": args.bin_a,
            "bin_b": bin_b,
            "model": args.model,
            "dflash": args.dflash,
            "extra_args": args.extra_args,
            "dflash_a": args.sides["A"][0],
            "dflash_b": args.sides["B"][0],
            "extra_args_a": args.sides["A"][1],
            "extra_args_b": args.sides["B"][1],
            "prompt_ids_file": args.prompt_ids_file,
            "seed": args.seed,
            "prompt_file": args.prompt_file,
            "kv_mode": args.kv_mode,
            "ctx": args.ctx,
            "effort": args.effort,
            "temp": args.temp,
            "max_tokens": args.max_tokens,
            "runs": [asdict(r) for r in runs],
            "ratio_of_sums": {
                "A": compute_ratio_of_sums([ar for ar, _ in pairs]),
                "B": compute_ratio_of_sums([br for _, br in pairs]),
            },
            "summaries": summaries,
            "verdict_pass": ok,
            "verdict_reasons": reasons,
        }
        with open(args.json_out, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)

    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
