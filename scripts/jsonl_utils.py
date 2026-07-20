#!/usr/bin/env python3
"""Shared helpers for building fine-tuning JSONL from transcripts."""

from __future__ import annotations

import json
import re
from pathlib import Path

SYSTEM_PROMPT = (
    "You are a clinical skills instructor. Provide accurate, detailed narration "
    "for Bates-style physical examination training videos."
)


def clean_exam_title(video_name: str) -> str:
    """Derive a human-readable exam title from a video filename/stem."""
    title = Path(video_name).stem
    title = re.sub(r"\s*\batf\b\s*$", "", title, flags=re.IGNORECASE)
    title = re.sub(r"^\s*\d+\s*[-.]?\s*", "", title)
    title = re.sub(r"\s+", " ", title).strip()
    return title or Path(video_name).stem


def build_chat_messages(transcript_text: str, exam_title: str) -> list[dict]:
    """Return OpenAI chat-format messages for one transcript."""
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": (
                f"Provide the full narration for the physical exam training "
                f"video on: {exam_title}."
            ),
        },
        {"role": "assistant", "content": transcript_text.strip()},
    ]


def chat_jsonl_line(transcript_text: str, video_name: str) -> str:
    """Build a single JSONL line (chat format) for a transcript."""
    exam_title = clean_exam_title(video_name)
    payload = {"messages": build_chat_messages(transcript_text, exam_title)}
    return json.dumps(payload, ensure_ascii=False)
