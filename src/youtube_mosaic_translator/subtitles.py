from __future__ import annotations

from pathlib import Path

from .models import TranscriptSegment


def format_srt_timestamp(seconds: float) -> str:
    if seconds < 0:
        raise ValueError("SRT timestamp cannot be negative")

    millis = round(seconds * 1000)
    hours, remainder = divmod(millis, 3_600_000)
    minutes, remainder = divmod(remainder, 60_000)
    secs, millis = divmod(remainder, 1000)
    return f"{hours:02}:{minutes:02}:{secs:02},{millis:03}"


def write_srt(segments: list[TranscriptSegment], output_path: Path) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)

    blocks: list[str] = []
    for index, segment in enumerate(segments, start=1):
        text = _normalize_subtitle_text(segment.dubbing_text)
        blocks.append(
            "\n".join(
                [
                    str(index),
                    f"{format_srt_timestamp(segment.start)} --> {format_srt_timestamp(segment.end)}",
                    text,
                ]
            )
        )

    output_path.write_text("\n\n".join(blocks) + "\n", encoding="utf-8")
    return output_path


def _normalize_subtitle_text(text: str) -> str:
    stripped = " ".join(text.strip().split())
    if not stripped:
        return "[inaudible]"
    return stripped
