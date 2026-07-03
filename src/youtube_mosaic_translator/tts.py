from __future__ import annotations

from pathlib import Path

from openai import OpenAI

from .commands import ensure_tool, run_command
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

    audio_segments: list[Path] = []
    for index, segment in enumerate(segments, start=1):
        text = segment.dubbing_text.strip()
        if not text:
            continue

        segment_path = segment_dir / f"tts_{index:04}.mp3"
        with client.audio.speech.with_streaming_response.create(
            model=model,
            voice=voice,
            input=text,
        ) as response:
            response.stream_to_file(segment_path)
        audio_segments.append(segment_path)

    if not audio_segments:
        raise RuntimeError("no TTS audio segments were generated")

    concat_file = segment_dir / "concat.txt"
    concat_file.write_text(
        "".join(f"file '{_escape_concat_path(path)}'\n" for path in audio_segments),
        encoding="utf-8",
    )
    run_command(
        [
            "ffmpeg",
            "-y",
            "-f",
            "concat",
            "-safe",
            "0",
            "-i",
            str(concat_file),
            "-c:a",
            "libmp3lame",
            "-q:a",
            "3",
            str(output_path),
        ]
    )
    return output_path


def _escape_concat_path(path: Path) -> str:
    return str(path.resolve()).replace("'", "'\\''")
