#!/usr/bin/env python3
"""Compare aligned dump-logits files (requires NumPy).

python3 tools/eval_kld.py gold.f32 candidate.f32
Use the same prompt IDs, vocabulary and row order. Extensa writes headerless
native float32 rows. For whitespace text use .txt or --format text, one row
per line. Top-k is the percentage of gold winners in the candidate's top k.
p95 (linear interpolation) and max are per-row KL tails; --per-row-out PATH
also writes one row KL per line.
"""
import argparse
import itertools
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np

LIMIT = 0.025


def rows(path, vocab, fmt, stride=1, offset=0):
    first = offset + stride - 1
    if fmt == "text" or (fmt == "auto" and path.suffix.lower() == ".txt"):
        with path.open(encoding="utf-8") as stream:
            for i, line in enumerate(stream):
                if i >= first and (i - first) % stride == 0:
                    yield np.array(line.split(), dtype=np.float64)
    else:
        row_bytes = 4 * vocab
        count, remainder = divmod(path.stat().st_size, row_bytes)
        if remainder:
            raise ValueError(f"{path}: incomplete float32 row")
        with path.open("rb") as stream:
            for i in range(first, count, stride):
                if stride != 1 or i == first:
                    stream.seek(i * row_bytes)
                yield np.fromfile(stream, dtype="=f4", count=vocab).astype(np.float64)


def evaluate(gold, candidate, vocab, fmt, gold_stride=1, gold_offset=0):
    top1 = top5 = count = 0
    kls = []
    selected = rows(gold, vocab, fmt, gold_stride, gold_offset)
    for p, q in itertools.zip_longest(selected, rows(candidate, vocab, fmt)):
        if p is None or q is None or p.size != vocab or q.size != vocab:
            raise ValueError(f"mismatched or malformed row {count}")
        if not (np.isfinite(p).all() and np.isfinite(q).all()):
            raise ValueError(f"nonfinite logits at row {count}")
        winner = p.argmax()
        # Stable tie break by vocabulary index, without sorting the whole vocabulary.
        rank = np.count_nonzero(q > q[winner]) + np.count_nonzero(q[:winner] == q[winner])
        top1 += int(rank == 0)
        top5 += int(rank < 5)
        p -= p.max()
        q -= q.max()
        prob = np.exp(p)
        z = prob.sum()
        kl = (prob * (p - q)).sum() / z + (math.log(np.exp(q).sum()) - math.log(z))
        if not math.isfinite(kl):
            raise ValueError(f"nonfinite KL at row {count}")
        kls.append(max(0.0, float(kl)))
        count += 1
    if not count:
        raise ValueError("empty logits")
    k = np.array(kls)
    return dict(rows=count, vocab=vocab, kld=float(k.mean()), p95=float(np.percentile(k, 95)),
                max=float(k.max()), top1_pct=100 * top1 / count, top5_pct=100 * top5 / count,
                limit=LIMIT), kls


def self_test():
    with tempfile.TemporaryDirectory() as tmp:
        gold, other = Path(tmp) / "gold.f32", Path(tmp) / "other.txt"
        np.zeros((2, 6), dtype=np.float32).tofile(gold)

        def run(path, expected, *extra):
            proc = subprocess.run([sys.executable, __file__, str(gold), str(path), "--vocab", "6", *extra],
                                  capture_output=True, text=True)
            assert proc.returncode == expected, (proc.returncode, proc.stderr)
            return json.loads(proc.stdout) if expected != 2 else None

        same = run(gold, 0)
        assert "gold_stride" not in same and "gold_offset" not in same
        assert same["kld"] == same["p95"] == same["max"] == 0 and same["top1_pct"] == same["top5_pct"] == 100
        print("PASS identical float32 rows, KL=0, top-1/top-5=100%, exit 0")
        for shift, code in [(0.1, 0), (3.0, 1)]:
            other.write_text(f"0 {shift} {shift} {shift} {shift} {shift}\n" * 2)
            result = run(other, code)
            exact = math.log((1 + 5 * math.exp(shift)) / 6) - 5 * shift / 6
            assert abs(result["kld"] - exact) < 1e-6 and result["top5_pct"] == 0
            assert abs(result["p95"] - exact) < 1e-6 and abs(result["max"] - exact) < 1e-6
            print(f"PASS analytic KL={exact:.9f}, exit {code}")
        exact = [math.log((1 + 5 * math.exp(s)) / 6) - 5 * s / 6 for s in (0.1, 3.0)]
        other.write_text("".join(f"0 {s} {s} {s} {s} {s}\n" for s in (0.1, 3.0)))
        per_row = Path(tmp) / "rows.txt"
        result = run(other, 1, "--per-row-out", str(per_row))
        assert abs(result["kld"] - sum(exact) / 2) < 1e-6 and abs(result["max"] - exact[1]) < 1e-6
        assert abs(result["p95"] - (exact[0] + 0.95 * (exact[1] - exact[0]))) < 1e-6
        assert [abs(float(x) - e) < 1e-6 for x, e in zip(per_row.read_text().split(), exact)] == [True, True]
        print(f"PASS p95={result['p95']:.6f} max={result['max']:.6f} over two analytic rows, --per-row-out")

        # Offset 1 and stride 2 select rows 2 and 4, leaving row 5 unused.
        full = np.eye(6, dtype=np.float32) * 5
        full[[2, 4]] = 0
        full.tofile(gold)
        flags = ("--gold-stride", "2", "--gold-offset", "1")
        sampled = run(other, 1, *flags)
        assert sampled["gold_stride"] == 2 and sampled["gold_offset"] == 1
        assert sampled["rows"] == 2 and abs(sampled["kld"] - sum(exact) / 2) < 1e-6
        for n in (1, 3):
            other.write_text("0 0 0 0 0 0\n" * n)
            run(other, 2, *flags)
        print("PASS analytic strided KL with offset, short and extra candidates rejected")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("gold", type=Path, nargs="?")
    parser.add_argument("candidate", type=Path, nargs="?")
    parser.add_argument("--vocab", type=int, default=248320)
    parser.add_argument("--gold-stride", type=int, default=1, metavar="N",
                        help="Compare gold rows R+N-1, R+2N-1, ... to consecutive candidate rows (default 1)")
    parser.add_argument("--gold-offset", type=int, default=0, metavar="R",
                        help="Skip R gold rows before applying the stride (default 0)")
    parser.add_argument("--format", choices=["auto", "f32", "text"], default="auto")
    parser.add_argument("--per-row-out", type=Path, help="Also write each row's KL, one per line")
    parser.add_argument("--limit", type=float, default=LIMIT, metavar="F",
                        help=f"Mean-KLD pass limit for the exit code (default {LIMIT}, the decode gate; "
                             "docs/STABILITY.md sets the prefill limits)")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return 0
    if not args.gold or not args.candidate or args.vocab <= 0:
        parser.error("provide both files and a positive vocabulary size")
    if not (math.isfinite(args.limit) and args.limit > 0):
        parser.error("--limit must be a positive number")
    if args.gold_stride < 1 or args.gold_offset < 0:
        parser.error("--gold-stride must be positive and --gold-offset nonnegative")
    try:
        result, kls = evaluate(args.gold, args.candidate, args.vocab, args.format, args.gold_stride, args.gold_offset)
        result["limit"] = args.limit
        if args.gold_stride != 1:
            result["gold_stride"] = args.gold_stride
        if args.gold_offset != 0:
            result["gold_offset"] = args.gold_offset
        if args.per_row_out:
            args.per_row_out.write_text("".join(f"{k!r}\n" for k in kls), encoding="utf-8")
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, allow_nan=False))
    return int(result["kld"] > args.limit)


if __name__ == "__main__":
    sys.exit(main())
