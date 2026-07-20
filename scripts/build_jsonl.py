#!/usr/bin/env python3
"""Build chat-format JSONL fine-tuning files from existing transcript JSON.

Reads the per-video `.json` transcripts produced by transcribe_videos.py and
writes one `.jsonl` file per video (OpenAI chat format). Optionally also writes
a combined dataset.jsonl.

This does NOT re-transcribe; it only derives JSONL from existing JSON, so it is
safe to run while a transcription batch is in progress (it processes whatever
JSON files already exist).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from jsonl_utils import chat_jsonl_line


def find_transcript_json(transcripts_dir: Path) -> list[Path]:
    return sorted(
        p for p in transcripts_dir.rglob("*.json") if p.name != "manifest.json"
    )


def parse_args() -> argparse.Namespace:
    project_root = Path(__file__).resolve().parents[1]
    default_dir = project_root / "DataMed" / "transcripts"

    parser = argparse.ArgumentParser(
        description="Build chat-format JSONL from existing transcript JSON files."
    )
    parser.add_argument(
        "--transcripts-dir",
        type=Path,
        default=default_dir,
        help="Directory containing per-video transcript .json files.",
    )
    parser.add_argument(
        "--combined",
        type=Path,
        default=None,
        help="Optional path to also write a single combined dataset.jsonl.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    transcripts_dir = args.transcripts_dir.expanduser().resolve()

    if not transcripts_dir.exists():
        print(f"Transcripts directory not found: {transcripts_dir}", file=sys.stderr)
        return 1

    json_files = find_transcript_json(transcripts_dir)
    if not json_files:
        print(f"No transcript JSON files found under {transcripts_dir}")
        return 0

    combined_lines: list[str] = []
    written = 0
    for json_path in json_files:
        try:
            data = json.loads(json_path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError) as exc:
            print(f"Skipping {json_path.name}: {exc}", file=sys.stderr)
            continue

        text = (data.get("text") or "").strip()
        if not text:
            print(f"Skipping {json_path.name}: empty transcript", file=sys.stderr)
            continue

        video_name = Path(data.get("source_video", json_path.stem)).name
        line = chat_jsonl_line(text, video_name)

        jsonl_path = json_path.with_suffix(".jsonl")
        jsonl_path.write_text(line + "\n", encoding="utf-8")
        combined_lines.append(line)
        written += 1

    if args.combined:
        combined_path = args.combined.expanduser().resolve()
        combined_path.parent.mkdir(parents=True, exist_ok=True)
        combined_path.write_text("\n".join(combined_lines) + "\n", encoding="utf-8")
        print(f"Wrote combined dataset: {combined_path} ({written} examples)")

    print(f"Done. Wrote {written} per-video .jsonl file(s) under {transcripts_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
