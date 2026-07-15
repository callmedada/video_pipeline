from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

from openai import OpenAI

from .commands import ensure_tool, probe_duration, run_command
from .models import TranscriptSegment

_DEFAULT_MAX_SPEEDUP = 6.0
_FIT_DURATION_HEADROOM = 1.08
_MAX_TEMPO_RATIO = 8.0


@dataclass(frozen=True)
class DubbingChunk:
    start: float
    end: float
    text: str


def synthesize_dubbing_audio(
    client: OpenAI,
    segments: list[TranscriptSegment],
    *,
    voice: str,
    segment_dir: Path,
    output_path: Path,
    model: str = "gpt-4o-mini-tts",
    speed: float = 1.0,
    instructions: str | None = None,
    max_speedup: float = _DEFAULT_MAX_SPEEDUP,
    allow_trim: bool = False,
    max_chunk_gap: float = 0.35,
    max_chunk_duration: float = 12.0,
    max_chunk_chars: int = 900,
    timeline_duration: float | None = None,
) -> Path:
    ensure_tool("ffmpeg")
    segment_dir.mkdir(parents=True, exist_ok=True)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    chunks = _build_dubbing_chunks(
        segments,
        max_gap=max_chunk_gap,
        max_duration=max_chunk_duration,
        max_chars=max_chunk_chars,
    )

    # (start_ms, audio_path)
    placed: list[tuple[int, Path]] = []

    for chunk_index, chunk in enumerate(chunks):
        index = chunk_index + 1
        target_duration = _target_duration_for_chunk(
            chunks,
            chunk_index,
            timeline_duration=timeline_duration,
        )
        if target_duration <= 0:
            continue
        raw_path = segment_dir / f"tts_{index:04}_raw.wav"

        speech_kwargs: dict = {
            "model": model,
            "voice": voice,
            "input": chunk.text,
            "response_format": "wav",
        }
        if instructions:
            speech_kwargs["instructions"] = instructions

        with client.audio.speech.with_streaming_response.create(**speech_kwargs) as response:
            response.stream_to_file(raw_path)

        segment_audio = raw_path
        if speed != 1.0:
            adjusted_speed_path = segment_dir / f"tts_{index:04}_speed.wav"
            _apply_atempo(raw_path, adjusted_speed_path, _clamp_tempo(speed))
            segment_audio = adjusted_speed_path

        tts_dur = probe_duration(segment_audio)

        if allow_trim and target_duration > 0 and tts_dur > target_duration:
            adjusted_path = segment_dir / f"tts_{index:04}.wav"
            tempo_ratio = _tempo_ratio_for_duration(tts_dur, target_duration, max_speedup)
            _fit_audio_to_duration(
                segment_audio,
                adjusted_path,
                tempo_ratio,
                target_duration,
                trim_to_duration=True,
            )
            segment_audio = adjusted_path

        placed.append((int(chunk.start * 1000), segment_audio))

    if not placed:
        raise RuntimeError("no TTS audio segments were generated")

    mix_duration = _placed_audio_duration(placed)
    if timeline_duration is not None and timeline_duration > mix_duration:
        mix_duration = timeline_duration
    n = len(placed)
    input_args: list[str] = []
    filter_parts: list[str] = []
    labels: list[str] = []

    for i, (delay_ms, path) in enumerate(placed):
        input_args += ["-i", str(path)]
        filter_parts.append(f"[{i}:a]adelay={delay_ms}|{delay_ms}[a{i}]")
        labels.append(f"[a{i}]")

    mix_filters = f"amix=inputs={n}:normalize=0,loudnorm=I=-16:TP=-1.5:LRA=11,aresample=48000"
    if mix_duration > 0:
        mix_filters = f"{mix_filters},apad=whole_dur={mix_duration:.3f}"

    filter_complex = (
        ";".join(filter_parts)
        + ";"
        + "".join(labels)
        + f"{mix_filters}[out]"
    )

    run_command([
        "ffmpeg", "-y",
        *input_args,
        "-filter_complex", filter_complex,
        "-map", "[out]",
        *_audio_output_args(output_path),
        str(output_path),
    ])

    return output_path


def synthesize_sentence_aligned_dubbing(
    client: OpenAI,
    scenes: list,
    *,
    voice: str,
    segment_dir: Path,
    output_path: Path,
    model: str = "gpt-4o-mini-tts",
    speed: float = 1.0,
    instructions: str | None = None,
) -> tuple[Path, list[TranscriptSegment]]:
    """
    Synthesize one TTS clip per sentence and concat them in order.
    Returned segments use real audio durations for subtitle alignment.
    """
    from .subtitles import split_sentences

    ensure_tool("ffmpeg")
    segment_dir.mkdir(parents=True, exist_ok=True)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    sentence_texts: list[str] = []
    for scene in scenes:
        narration = str(getattr(scene, "narration", "") or "").strip()
        if not narration:
            continue
        sentence_texts.extend(split_sentences(narration))
    sentence_texts = dedupe_sentence_texts(sentence_texts)

    if not sentence_texts:
        raise RuntimeError("no narration sentences found for TTS")

    part_paths: list[Path] = []
    aligned: list[TranscriptSegment] = []
    cursor = 0.0

    for index, text in enumerate(sentence_texts, start=1):
        raw_path = segment_dir / f"sentence_{index:04}_raw.wav"
        speech_kwargs: dict = {
            "model": model,
            "voice": voice,
            "input": text,
            "response_format": "wav",
        }
        if instructions:
            speech_kwargs["instructions"] = instructions

        with client.audio.speech.with_streaming_response.create(**speech_kwargs) as response:
            response.stream_to_file(raw_path)

        part_path = raw_path
        if speed != 1.0:
            speed_path = segment_dir / f"sentence_{index:04}_speed.wav"
            _apply_atempo(raw_path, speed_path, _clamp_tempo(speed))
            part_path = speed_path

        duration = probe_duration(part_path)
        aligned.append(
            TranscriptSegment(
                start=cursor,
                end=cursor + duration,
                text=text,
                translated_text=text,
            )
        )
        cursor += duration
        part_paths.append(part_path)

    concat_path = segment_dir / "sentences_concat.wav"
    _concat_audio_parts(part_paths, concat_path)
    run_command([
        "ffmpeg", "-y", "-i", str(concat_path),
        "-af", "loudnorm=I=-16:TP=-1.5:LRA=11,aresample=48000",
        *_audio_output_args(output_path),
        str(output_path),
    ])
    return output_path, aligned


def _concat_audio_parts(paths: list[Path], output_path: Path) -> None:
    list_path = output_path.with_suffix(".txt")
    list_path.write_text(
        "\n".join(f"file '{_escape_concat_path(path)}'" for path in paths) + "\n",
        encoding="utf-8",
    )
    run_command([
        "ffmpeg", "-y",
        "-f", "concat", "-safe", "0",
        "-i", str(list_path),
        "-c:a", "pcm_s16le", "-ar", "48000",
        str(output_path),
    ])


def _placed_audio_duration(placed: list[tuple[int, Path]]) -> float:
    end = 0.0
    for delay_ms, path in placed:
        end = max(end, delay_ms / 1000.0 + probe_duration(path))
    return end


def _build_dubbing_chunks(
    segments: list[TranscriptSegment],
    *,
    max_gap: float,
    max_duration: float,
    max_chars: int,
) -> list[DubbingChunk]:
    chunks: list[DubbingChunk] = []
    current: DubbingChunk | None = None

    for segment in segments:
        text = segment.dubbing_text.strip()
        if not text:
            continue
        start = max(0.0, float(segment.start))
        end = max(start, float(segment.end))
        next_chunk = DubbingChunk(start=start, end=end, text=text)
        if current is None:
            current = next_chunk
            continue

        gap = max(0.0, next_chunk.start - current.end)
        merged_text = _join_chunk_text(current.text, next_chunk.text)
        merged_end = max(current.end, next_chunk.end)
        can_merge = (
            gap <= max_gap
            and merged_end - current.start <= max_duration
            and len(merged_text) <= max_chars
        )
        if can_merge:
            current = DubbingChunk(start=current.start, end=merged_end, text=merged_text)
        else:
            chunks.append(current)
            current = next_chunk

    if current is not None:
        chunks.append(current)
    return chunks


def _join_chunk_text(left: str, right: str) -> str:
    return f"{left.rstrip()} {right.lstrip()}".strip()


def _apply_atempo(input_path: Path, output_path: Path, ratio: float) -> None:
    """Change audio tempo by ratio using chained atempo filters."""
    run_command([
        "ffmpeg", "-y", "-i", str(input_path),
        "-af", ",".join(_atempo_filters(ratio)),
        "-c:a", "pcm_s16le", "-ar", "48000",
        str(output_path),
    ])


def _fit_audio_to_duration(
    input_path: Path,
    output_path: Path,
    tempo_ratio: float,
    max_duration: float,
    *,
    trim_to_duration: bool = True,
) -> None:
    filters = [*_atempo_filters(tempo_ratio)]
    if trim_to_duration:
        filters.append(f"atrim=0:{max_duration:.3f}")
    filters.append("asetpts=N/SR/TB")
    run_command([
        "ffmpeg", "-y", "-i", str(input_path),
        "-af", ",".join(filters),
        "-c:a", "pcm_s16le", "-ar", "48000",
        str(output_path),
    ])


def _atempo_filters(ratio: float) -> list[str]:
    filters: list[str] = []
    r = _clamp_tempo(ratio)
    while r > 2.0:
        filters.append("atempo=2.0")
        r /= 2.0
    while r < 0.5:
        filters.append("atempo=0.5")
        r /= 0.5
    filters.append(f"atempo={r:.4f}")
    return filters


def _target_duration_for_segment(segments: list[TranscriptSegment], index: int) -> float:
    segment = segments[index]
    target_end = segment.end
    for later in segments[index + 1 :]:
        if later.start > segment.start:
            target_end = min(target_end, later.start)
            break
    return max(0.05, target_end - segment.start)


def _target_duration_for_chunk(
    chunks: list[DubbingChunk],
    index: int,
    *,
    timeline_duration: float | None = None,
) -> float:
    chunk = chunks[index]
    if timeline_duration is not None and chunk.start >= timeline_duration:
        return 0.0

    target_end = chunk.end
    if timeline_duration is not None:
        target_end = min(target_end, timeline_duration)
    for later in chunks[index + 1 :]:
        if later.start > chunk.start:
            target_end = min(target_end, later.start)
            break
    return max(0.05, target_end - chunk.start)


def _tempo_ratio_for_duration(audio_duration: float, target_duration: float, max_speedup: float) -> float:
    if audio_duration <= 0 or target_duration <= 0:
        return 1.0
    if audio_duration <= target_duration:
        return 1.0
    required_ratio = _required_tempo_ratio(audio_duration, target_duration)
    return min(required_ratio, max(1.0, max_speedup))


def _required_tempo_ratio(audio_duration: float, target_duration: float) -> float:
    return (audio_duration / target_duration) * _FIT_DURATION_HEADROOM


def _audio_output_args(output_path: Path) -> list[str]:
    suffix = output_path.suffix.lower()
    if suffix == ".wav":
        return ["-c:a", "pcm_s16le", "-ar", "48000"]
    if suffix in {".m4a", ".aac", ".mp4"}:
        return ["-c:a", "aac", "-b:a", "192k", "-ar", "48000"]
    return ["-c:a", "libmp3lame", "-q:a", "1", "-ar", "48000"]


def _clamp_tempo(ratio: float) -> float:
    return max(0.25, min(float(ratio), _MAX_TEMPO_RATIO))


def dedupe_sentence_texts(texts: list[str]) -> list[str]:
    """Drop repeated sentences so densify/planner overlaps are not spoken twice."""
    seen: set[str] = set()
    unique: list[str] = []
    for text in texts:
        key = re.sub(r"\s+", " ", text.strip().lower())
        if not key or key in seen:
            continue
        seen.add(key)
        unique.append(text.strip())
    return unique


def _escape_concat_path(path: Path) -> str:
    return str(path.resolve()).replace("'", "'\\''")
