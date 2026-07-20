#!/usr/bin/env python3
"""Tokenize the training split with a model's own chat template and report the
token-length distribution -- so you can set max_length / seq len correctly and
estimate epoch cost before renting a GPU.

Usage:
    pip install transformers
    python3 scripts/token_report.py                       # Qwen2.5-7B-Instruct
    python3 scripts/token_report.py --model meta-llama/Llama-3.1-8B-Instruct
    python3 scripts/token_report.py --max-length 4096 8192

Prints, per file (train/val) and combined: count, total tokens, mean/median,
p90/p95/p99/max, and how many examples would be truncated at each --max-length.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DIR = PROJECT_ROOT / "DataMed" / "training"


def pct(sorted_vals: list[int], p: float) -> int:
    if not sorted_vals:
        return 0
    k = max(0, min(len(sorted_vals) - 1, round((p / 100) * (len(sorted_vals) - 1))))
    return sorted_vals[k]


def token_lengths(path: Path, tok) -> list[int]:
    lengths = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        msgs = json.loads(line)["messages"]
        # render with the chat template, then tokenize the string. (Doing it in
        # two steps is robust across transformers versions, where tokenize=True
        # may return a dict rather than a flat list of ids.)
        text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False)
        ids = tok(text, add_special_tokens=False)["input_ids"]
        lengths.append(len(ids))
    return lengths


def report(name: str, lengths: list[int], thresholds: list[int]) -> None:
    if not lengths:
        print(f"\n[{name}] no examples")
        return
    s = sorted(lengths)
    total = sum(s)
    print(f"\n[{name}]  examples={len(s)}  total_tokens={total:,}")
    print(f"  mean={total/len(s):.0f}  median={pct(s,50)}  "
          f"p90={pct(s,90)}  p95={pct(s,95)}  p99={pct(s,99)}  max={s[-1]}")
    for t in thresholds:
        over = sum(1 for x in s if x > t)
        print(f"  > {t:>6} tokens: {over:5d} examples ({over/len(s)*100:.1f}%) would truncate")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct")
    ap.add_argument("--dir", type=Path, default=DEFAULT_DIR)
    ap.add_argument("--max-length", type=int, nargs="+", default=[2048, 4096, 8192])
    ap.add_argument("--epochs", type=int, default=3)
    args = ap.parse_args()

    try:
        from transformers import AutoTokenizer
    except ImportError:
        print("Install transformers first:  pip install transformers")
        return 1

    print(f"Loading tokenizer: {args.model} ...")
    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)

    combined: list[int] = []
    for split in ("train", "val"):
        path = args.dir / f"{split}.jsonl"
        if not path.exists():
            print(f"  (missing {path})")
            continue
        lengths = token_lengths(path, tok)
        report(split, lengths, args.max_length)
        combined += lengths

    report("combined", combined, args.max_length)
    if combined:
        train_path = args.dir / "train.jsonl"
        train_tokens = sum(token_lengths(train_path, tok)) if train_path.exists() else 0
        print(f"\nTraining tokens/epoch (train split): {train_tokens:,}")
        print(f"Over {args.epochs} epochs: ~{train_tokens*args.epochs:,} tokens seen")
        print("Pick seq_len >= p95 (packing reuses the tail, so p95 wastes little).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
