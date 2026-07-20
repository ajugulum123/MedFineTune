#!/usr/bin/env python3
"""Curate the parsed DataMed JSONL into a training-ready SFT dataset.

Target: an open-weights (Hugging Face) model fine-tuned as a **medical knowledge
assistant**. Reads DataMed/jsonl/combined.records.jsonl (the canonical structured
records produced by parse_datamed.py), applies a curation policy, rebuilds chat
messages, deduplicates, shuffles, and writes a stratified train/val split.

Output (DataMed/training/):
  train.jsonl        {"messages":[system,user,assistant]}  -- HF chat format
  val.jsonl          same format
  stats.json         composition + token estimate

The messages format is the "conversational" format consumed directly by
HF TRL SFTTrainer, Unsloth, and Axolotl -- they apply the model's own chat
template at train time, so no template is hard-coded here.

Curation policy (medical knowledge assistant):
  keep  table_entry (disease/drug facts)          -- core
  keep  transcript (exam narration)               -- core
  keep  nbme_item ONLY if it has a real answer     -- secondary, with reasoning
  keep  exam_question ONLY source_kind=="answers"  -- carries per-option rationale
  keep  resource, non-Netter passages
  drop  answerless exams (question-only files)     -- weak signal (parrots choices)
  drop  Netter atlas passages                      -- label soup (enable with flag)

Flags let you change the policy without editing code.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from parse_datamed import (  # reuse the single source of truth for messages
    chat_from_table, chat_from_exam, chat_from_resource,
    chat_from_nbme, chat_from_passage, chat_from_transcript,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RECORDS = PROJECT_ROOT / "DataMed" / "jsonl" / "combined.records.jsonl"
OUT_DIR = PROJECT_ROOT / "DataMed" / "training"


def is_netter(rec: dict) -> bool:
    return "netter" in (rec.get("label", "") + rec.get("source", "")).lower()


def keep(rec: dict, args) -> bool:
    t = rec["type"]
    if t == "table_entry":
        return bool(rec.get("fields"))
    if t == "transcript":
        return True
    if t == "resource":
        return True
    if t == "nbme_item":
        return args.include_answerless or rec.get("correct_answer") is not None
    if t == "exam_question":
        return args.include_answerless or rec.get("source_kind") == "answers"
    if t == "passage":
        return args.include_netter or not is_netter(rec)
    return False


def to_messages(rec: dict) -> dict | None:
    t = rec["type"]
    fn = {
        "table_entry": chat_from_table,
        "transcript": chat_from_transcript,
        "resource": chat_from_resource,
        "nbme_item": chat_from_nbme,
        "exam_question": chat_from_exam,
        "passage": chat_from_passage,
    }[t]
    return fn(rec)


def normalize(msg: dict) -> dict:
    for m in msg["messages"]:
        c = m["content"].replace("\r", "")
        c = re.sub(r"[ \t]+\n", "\n", c)
        c = re.sub(r"\n{3,}", "\n\n", c)
        m["content"] = c.strip()
    return msg


def content_hash(msg: dict) -> str:
    key = "|".join(m["content"] for m in msg["messages"][1:])  # user+assistant
    return hashlib.sha1(key.encode("utf-8")).hexdigest()


def bucket(rec: dict) -> str:
    return rec["type"]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--records", type=Path, default=RECORDS)
    p.add_argument("--out-dir", type=Path, default=OUT_DIR)
    p.add_argument("--val-frac", type=float, default=0.1)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--min-assistant-chars", type=int, default=20,
                   help="Drop examples whose answer is shorter than this.")
    p.add_argument("--max-chars", type=int, default=24000,
                   help="Drop examples longer than this (whole example).")
    p.add_argument("--include-netter", action="store_true",
                   help="Keep Netter atlas page passages.")
    p.add_argument("--include-answerless", action="store_true",
                   help="Keep question-only exams (no answer key).")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    if not args.records.exists():
        print(f"Records not found: {args.records}. Run parse_datamed.py first.",
              file=sys.stderr)
        return 1

    records = [json.loads(l) for l in args.records.read_text(encoding="utf-8").splitlines() if l.strip()]

    kept: list[tuple[str, dict]] = []      # (bucket, message)
    seen: set[str] = set()
    dropped = Counter()
    for rec in records:
        if not keep(rec, args):
            dropped["policy:" + rec["type"]] += 1
            continue
        msg = to_messages(rec)
        if not msg:
            dropped["empty:" + rec["type"]] += 1
            continue
        msg = normalize(msg)
        asst = msg["messages"][2]["content"]
        total = sum(len(m["content"]) for m in msg["messages"])
        if len(asst) < args.min_assistant_chars:
            dropped["too_short"] += 1
            continue
        if total > args.max_chars:
            dropped["too_long"] += 1
            continue
        h = content_hash(msg)
        if h in seen:
            dropped["duplicate"] += 1
            continue
        seen.add(h)
        kept.append((bucket(rec), msg))

    # stratified shuffle + split so val covers every source type
    rng = random.Random(args.seed)
    by_bucket: dict[str, list[dict]] = {}
    for b, m in kept:
        by_bucket.setdefault(b, []).append(m)

    train, val = [], []
    for b, msgs in by_bucket.items():
        rng.shuffle(msgs)
        n_val = max(1, round(len(msgs) * args.val_frac)) if len(msgs) > 10 else 0
        val.extend(msgs[:n_val])
        train.extend(msgs[n_val:])
    rng.shuffle(train)
    rng.shuffle(val)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    for name, rows in (("train", train), ("val", val)):
        path = args.out_dir / f"{name}.jsonl"
        with path.open("w", encoding="utf-8") as fh:
            for r in rows:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    all_rows = train + val
    chars = sum(len(json.dumps(r, ensure_ascii=False)) for r in all_rows)
    stats = {
        "total_examples": len(all_rows),
        "train": len(train),
        "val": len(val),
        "by_type": dict(Counter(b for b, _ in kept)),
        "dropped": dict(dropped),
        "approx_tokens_char_over_4": chars // 4,
        "note": "Token estimate is char/4. Count exactly with your model's "
                "tokenizer: AutoTokenizer.from_pretrained(MODEL).apply_chat_template.",
        "policy": {
            "include_netter": args.include_netter,
            "include_answerless": args.include_answerless,
            "val_frac": args.val_frac,
            "seed": args.seed,
        },
    }
    (args.out_dir / "stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")

    print("=== prep_training ===")
    print(f"kept {len(all_rows)}  (train {len(train)} / val {len(val)})")
    print("by type:")
    for k, v in sorted(stats["by_type"].items(), key=lambda x: -x[1]):
        print(f"  {v:5d}  {k}")
    print("dropped:")
    for k, v in sorted(dropped.items(), key=lambda x: -x[1]):
        print(f"  {v:5d}  {k}")
    print(f"~{stats['approx_tokens_char_over_4']:,} tokens (char/4 estimate)")
    print(f"\nOutput: {args.out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
