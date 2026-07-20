#!/usr/bin/env python3
"""Batch-transcribe MP4 videos with faster-whisper."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

from faster_whisper import WhisperModel
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent))
from jsonl_utils import chat_jsonl_line


@dataclass
class Segment:
    id: int
    start: float
    end: float
    text: str


@dataclass
class TranscriptResult:
    source_video: str
    model: str
    language: str
    duration_seconds: float
    transcribed_at: str
    text: str
    segments: list[Segment]


def discover_videos(input_dir: Path) -> list[Path]:
    return sorted(input_dir.rglob("*.mp4"))


def output_paths(video_path: Path, input_dir: Path, output_dir: Path) -> dict[str, Path]:
    rel = video_path.relative_to(input_dir).with_suffix("")
    base = output_dir / rel
    base.parent.mkdir(parents=True, exist_ok=True)
    return {
        "json": base.with_suffix(".json"),
        "txt": base.with_suffix(".txt"),
        "srt": base.with_suffix(".srt"),
        "jsonl": base.with_suffix(".jsonl"),
    }


def format_timestamp(seconds: float) -> str:
    millis = int(round(seconds * 1000))
    hours, rem = divmod(millis, 3_600_000)
    minutes, rem = divmod(rem, 60_000)
    secs, ms = divmod(rem, 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{ms:03d}"


def write_srt(segments: list[Segment], path: Path) -> None:
    lines: list[str] = []
    for segment in segments:
        lines.extend(
            [
                str(segment.id),
                f"{format_timestamp(segment.start)} --> {format_timestamp(segment.end)}",
                segment.text.strip(),
                "",
            ]
        )
    path.write_text("\n".join(lines), encoding="utf-8")


def transcribe_video(
    model: WhisperModel,
    video_path: Path,
    *,
    model_name: str,
    language: str | None,
    beam_size: int,
) -> TranscriptResult:
    segments_iter, info = model.transcribe(
        str(video_path),
        language=language,
        beam_size=beam_size,
        vad_filter=True,
    )

    segments: list[Segment] = []
    text_parts: list[str] = []
    for idx, segment in enumerate(segments_iter, start=1):
        cleaned = segment.text.strip()
        segments.append(
            Segment(
                id=idx,
                start=segment.start,
                end=segment.end,
                text=cleaned,
            )
        )
        text_parts.append(cleaned)

    return TranscriptResult(
        source_video=str(video_path),
        model=model_name,
        language=info.language or (language or "unknown"),
        duration_seconds=info.duration,
        transcribed_at=datetime.now(timezone.utc).isoformat(),
        text=" ".join(text_parts).strip(),
        segments=segments,
    )


def save_transcript(result: TranscriptResult, paths: dict[str, Path]) -> None:
    payload = asdict(result)
    paths["json"].write_text(json.dumps(payload, indent=2), encoding="utf-8")
    paths["txt"].write_text(result.text + "\n", encoding="utf-8")
    write_srt(result.segments, paths["srt"])
    jsonl_line = chat_jsonl_line(result.text, Path(result.source_video).name)
    paths["jsonl"].write_text(jsonl_line + "\n", encoding="utf-8")


def parse_args() -> argparse.Namespace:
    project_root = Path(__file__).resolve().parents[1]
    default_input = project_root / "DataMed" / "Bates Physical Exam"
    default_output = project_root / "DataMed" / "transcripts"

    parser = argparse.ArgumentParser(
        description="Transcribe MP4 videos in DataMed using faster-whisper."
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=default_input,
        help="Directory containing MP4 files (searched recursively).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=default_output,
        help="Directory where transcript files are written.",
    )
    parser.add_argument(
        "--model",
        default="base",
        help="Whisper model size (tiny, base, small, medium, large-v3, etc.).",
    )
    parser.add_argument(
        "--device",
        default="auto",
        choices=["auto", "cpu", "cuda"],
        help="Inference device.",
    )
    parser.add_argument(
        "--compute-type",
        default="int8",
        help="Quantization/compute type (e.g. int8, float16, float32).",
    )
    parser.add_argument(
        "--language",
        default="en",
        help="Language code. Use 'auto' to detect.",
    )
    parser.add_argument(
        "--beam-size",
        type=int,
        default=5,
        help="Beam size for decoding.",
    )
    parser.add_argument(
        "--video",
        type=Path,
        default=None,
        help="Transcribe a single MP4 file instead of scanning input-dir.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Only process the first N videos (0 = all).",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-transcribe even if outputs already exist.",
    )
    return parser.parse_args()


def resolve_device(device: str) -> str:
    if device != "auto":
        return device

    try:
        import torch

        if torch.cuda.is_available():
            return "cuda"
    except ImportError:
        pass
    return "cpu"


def main() -> int:
    args = parse_args()
    input_dir = args.input_dir.expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()

    if args.video:
        video_path = args.video.expanduser().resolve()
        if not video_path.exists():
            print(f"Video not found: {video_path}", file=sys.stderr)
            return 1
        if video_path.suffix.lower() != ".mp4":
            print(f"Expected an MP4 file: {video_path}", file=sys.stderr)
            return 1
        videos = [video_path]
        path_anchor = video_path.parent
    else:
        if not input_dir.exists():
            print(f"Input directory not found: {input_dir}", file=sys.stderr)
            return 1
        videos = discover_videos(input_dir)
        path_anchor = input_dir
        if args.limit:
            videos = videos[: args.limit]

    if not videos:
        print(f"No MP4 files found under {input_dir}")
        return 0

    output_dir.mkdir(parents=True, exist_ok=True)
    device = resolve_device(args.device)
    language = None if args.language == "auto" else args.language

    print(f"Loading Whisper model '{args.model}' on {device} ({args.compute_type})...")
    model = WhisperModel(args.model, device=device, compute_type=args.compute_type)

    manifest: list[dict] = []
    for video_path in tqdm(videos, desc="Transcribing videos"):
        paths = output_paths(video_path, path_anchor, output_dir)
        if not args.force and paths["json"].exists():
            manifest.append(
                {
                    "video": str(video_path),
                    "status": "skipped",
                    "json": str(paths["json"]),
                }
            )
            continue

        result = transcribe_video(
            model,
            video_path,
            model_name=args.model,
            language=language,
            beam_size=args.beam_size,
        )
        save_transcript(result, paths)
        manifest.append(
            {
                "video": str(video_path),
                "status": "completed",
                "json": str(paths["json"]),
                "txt": str(paths["txt"]),
                "srt": str(paths["srt"]),
                "jsonl": str(paths["jsonl"]),
                "duration_seconds": result.duration_seconds,
                "language": result.language,
            }
        )

    manifest_path = output_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    completed = sum(item["status"] == "completed" for item in manifest)
    skipped = sum(item["status"] == "skipped" for item in manifest)
    print(f"Done. completed={completed}, skipped={skipped}, manifest={manifest_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
