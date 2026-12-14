"""Token length stats for the SFT data, using the model's chat template.

    uv run check_lengths.py
"""

import argparse
import json
import math
import statistics

from transformers import AutoTokenizer


def load(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def percentile(sorted_vals, p):
    k = (len(sorted_vals) - 1) * p / 100
    lo, hi = math.floor(k), math.ceil(k)
    return sorted_vals[lo] + (sorted_vals[hi] - sorted_vals[lo]) * (k - lo)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-4B-Instruct-2507")
    ap.add_argument("--files", nargs="+", default=["data/train/train.jsonl", "data/eval/eval.jsonl"])
    ap.add_argument("--outliers", type=int, default=5, help="how many of the longest examples to list")
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(args.model)
    everything = []
    for path in args.files:
        rows = load(path)
        lengths = []
        for i, row in enumerate(rows):
            ids = tok.apply_chat_template(row["messages"], tokenize=True)
            if isinstance(ids, dict) or hasattr(ids, "input_ids"):
                ids = ids["input_ids"]
            answer = tok(row["messages"][-1]["content"], add_special_tokens=False)["input_ids"]
            lengths.append(len(ids))
            everything.append((len(ids), len(answer), path, i + 1))
        s = sorted(lengths)
        print(f"{path}: n={len(s)}  min={s[0]}  median={statistics.median(s):.0f}  "
              f"p95={percentile(s, 95):.0f}  max={s[-1]}")

    allv = sorted(x[0] for x in everything)
    print(f"ALL: n={len(allv)}  min={allv[0]}  median={statistics.median(allv):.0f}  "
          f"p95={percentile(allv, 95):.0f}  max={allv[-1]}")
    answers = sorted(x[1] for x in everything)
    print(f"Answer tokens only: median={statistics.median(answers):.0f}  max={answers[-1]}")

    print(f"\nLongest {args.outliers} examples (total tokens, answer tokens, file, line):")
    for n, a, path, line in sorted(everything, reverse=True)[: args.outliers]:
        print(f"  {n:6d}  {a:4d}  {path}:{line}")

    rec = math.ceil(allv[-1] / 1024) * 1024
    print(f"\nmax_length covering every example: {rec}")


if __name__ == "__main__":
    main()
