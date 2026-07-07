from __future__ import annotations

from pathlib import Path

from openai import OpenAI

from .commands import ensure_tool, probe_duration, run_command
from .models import TranscriptSegment


def synthesize_dubbing_audio(
    client: OpenAI,
    segments: list[TranscriptSegment],
    *,
    voice: str,
    segment_dir: Path,
    output_path: Path,
    model: str = "gpt-4o-mini-tts",
) -> Path:
    ensure_tool("ffmpeg")
    segment_dir.mkdir(parents=True, exist_ok=True)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # (start_ms, audio_path)
    placed: list[tuple[int, Path]] = []

    for index, segment in enumerate(segments, start=1):
        text = segment.dubbing_text.strip()
        if not text:
            continue

        target_duration = segment.end - segment.start
        raw_path = segment_dir / f"tts_{index:04}_raw.mp3"

        with client.audio.speech.with_streaming_response.create(
            model=model,
            voice=voice,
            input=text,
        ) as response:
            response.stream_to_file(raw_path)

        tts_dur = probe_duration(raw_path)

        # Speed up if TTS runs over the original time window (>2% tolerance)
        if target_duration > 0 and tts_dur > target_duration * 1.02:
            adjusted_path = segment_dir / f"tts_{index:04}.mp3"
            _apply_atempo(raw_path, adjusted_path, tts_dur / target_duration)
            placed.append((int(segment.start * 1000), adjusted_path))
        else:
            placed.append((int(segment.start * 1000), raw_path))

    if not placed:
        raise RuntimeError("no TTS audio segments were generated")

    # Place each segment at its original start time and mix
    n = len(placed)
    input_args: list[str] = []
    filter_parts: list[str] = []
    labels: list[str] = []

    for i, (delay_ms, path) in enumerate(placed):
        input_args += ["-i", str(path)]
        filter_parts.append(f"[{i}:a]adelay={delay_ms}|{delay_ms}[a{i}]")
        labels.append(f"[a{i}]")

    filter_complex = (
        ";".join(filter_parts)
        + ";"
        + "".join(labels)
        + f"amix=inputs={n}:normalize=0[out]"
    )

    run_command([
        "ffmpeg", "-y",
        *input_args,
        "-filter_complex", filter_complex,
        "-map", "[out]",
        "-c:a", "libmp3lame", "-q:a", "3",
        str(output_path),
    ])

    return output_path


def _apply_atempo(input_path: Path, output_path: Path, ratio: float) -> None:
    """Speed up audio by ratio using chained atempo filters (each capped at 2.0)."""
    filters: list[str] = []
    r = ratio
    while r > 2.0:
        filters.append("atempo=2.0")
        r /= 2.0
    filters.append(f"atempo={r:.4f}")

    run_command([
        "ffmpeg", "-y", "-i", str(input_path),
        "-af", ",".join(filters),
        "-c:a", "libmp3lame", "-q:a", "3",
        str(output_path),
    ])


def _escape_concat_path(path: Path) -> str:
    return str(path.resolve()).replace("'", "'\\''")
