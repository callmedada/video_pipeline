from __future__ import annotations

import re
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


def write_srt(
    segments: list[TranscriptSegment],
    output_path: Path,
    *,
    one_sentence_per_cue: bool = False,
) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    cues = expand_to_sentence_cues(segments) if one_sentence_per_cue else segments

    blocks: list[str] = []
    for index, segment in enumerate(cues, start=1):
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


def expand_to_sentence_cues(segments: list[TranscriptSegment]) -> list[TranscriptSegment]:
    expanded: list[TranscriptSegment] = []
    for segment in segments:
        expanded.extend(_split_segment_into_sentence_cues(segment))
    return expanded


def split_sentences(text: str) -> list[str]:
    collapsed = " ".join(text.strip().split())
    if not collapsed:
        return []
    parts = re.split(r"(?<=[.!?])\s+", collapsed)
    sentences: list[str] = []
    for part in parts:
        stripped = part.strip()
        if not stripped:
            continue
        sentences.extend(_split_long_clause(stripped))
    return sentences


def _split_segment_into_sentence_cues(segment: TranscriptSegment) -> list[TranscriptSegment]:
    sentences = split_sentences(segment.dubbing_text)
    if len(sentences) <= 1:
        return [segment]

    duration = max(segment.end - segment.start, 0.2)
    weights = [max(len(sentence), 1) for sentence in sentences]
    total_weight = sum(weights)
    cursor = segment.start
    cues: list[TranscriptSegment] = []

    for index, sentence in enumerate(sentences):
        if index == len(sentences) - 1:
            end = segment.end
        else:
            slice_duration = duration * (weights[index] / total_weight)
            end = min(segment.end, cursor + max(slice_duration, 0.15))
        cues.append(
            TranscriptSegment(
                start=cursor,
                end=end,
                text=sentence,
                translated_text=sentence,
            )
        )
        cursor = end

    if cues:
        cues[-1] = TranscriptSegment(
            start=cues[-1].start,
            end=segment.end,
            text=cues[-1].text,
            translated_text=cues[-1].translated_text,
        )
    return cues


def _split_long_clause(text: str) -> list[str]:
    if len(text) <= 72 or "; " not in text:
        return [text]
    parts = [part.strip() for part in text.split("; ") if part.strip()]
    if len(parts) <= 1:
        return [text]
    return parts


def _normalize_subtitle_text(text: str) -> str:
    stripped = " ".join(text.strip().split())
    if not stripped:
        return "[inaudible]"
    return stripped
