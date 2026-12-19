#!/usr/bin/env python3
"""Compare aligned dump-logits files (requires NumPy).

python3 tools/eval_kld.py gold.f32 candidate.f32
Use the same prompt IDs, vocabulary and row order. Extensa writes headerless
native float32 rows. For whitespace text use .txt or --format text, one row
per line. Top-k is the percentage of gold winners in the candidate's top k.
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


def rows(path, vocab, fmt):
    if fmt == "text" or (fmt == "auto" and path.suffix.lower() == ".txt"):
        with path.open(encoding="utf-8") as stream:
            for line in stream:
                yield np.array(line.split(), dtype=np.float64)
    else:
        if path.stat().st_size % (4 * vocab):
            raise ValueError(f"{path}: incomplete float32 row")
        with path.open("rb") as stream:
            while (row := np.fromfile(stream, dtype="=f4", count=vocab)).size:
                yield row.astype(np.float64)


def evaluate(gold, candidate, vocab, fmt):
    total = top1 = top5 = count = 0
    for p, q in itertools.zip_longest(rows(gold, vocab, fmt), rows(candidate, vocab, fmt)):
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
        total += max(0.0, float(kl))
        count += 1
    if not count:
        raise ValueError("empty logits")
    return dict(rows=count, vocab=vocab, kld=total / count, top1_pct=100 * top1 / count,
                top5_pct=100 * top5 / count, limit=LIMIT)


def self_test():
    with tempfile.TemporaryDirectory() as tmp:
        gold, other = Path(tmp) / "gold.f32", Path(tmp) / "other.txt"
        np.zeros((2, 6), dtype=np.float32).tofile(gold)

        def run(path, expected):
            proc = subprocess.run([sys.executable, __file__, str(gold), str(path), "--vocab", "6"],
                                  capture_output=True, text=True)
            assert proc.returncode == expected, (proc.returncode, proc.stderr)
            return json.loads(proc.stdout)

        same = run(gold, 0)
        assert same["kld"] == 0 and same["top1_pct"] == same["top5_pct"] == 100
        print("PASS identical float32 rows, KL=0, top-1/top-5=100%, exit 0")
        for shift, code in [(0.1, 0), (3.0, 1)]:
            other.write_text(f"0 {shift} {shift} {shift} {shift} {shift}\n" * 2)
            result = run(other, code)
            exact = math.log((1 + 5 * math.exp(shift)) / 6) - 5 * shift / 6
            assert abs(result["kld"] - exact) < 1e-6 and result["top5_pct"] == 0
            print(f"PASS analytic KL={exact:.9f}, exit {code}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("gold", type=Path, nargs="?")
    parser.add_argument("candidate", type=Path, nargs="?")
    parser.add_argument("--vocab", type=int, default=248320)
    parser.add_argument("--format", choices=["auto", "f32", "text"], default="auto")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return 0
    if not args.gold or not args.candidate or args.vocab <= 0:
        parser.error("provide both files and a positive vocabulary size")
    try:
        result = evaluate(args.gold, args.candidate, args.vocab, args.format)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, allow_nan=False))
    return int(result["kld"] > LIMIT)


if __name__ == "__main__":
    sys.exit(main())
