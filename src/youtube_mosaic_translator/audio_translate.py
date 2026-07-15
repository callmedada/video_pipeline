from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

from openai import OpenAI

from .commands import ensure_tool, probe_duration, run_command
from .models import TranscriptSegment


def extract_audio(video_path: Path, output_path: Path) -> Path:
    ensure_tool("ffmpeg")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    run_command(
        [
            "ffmpeg",
            "-y",
            "-i",
            str(video_path),
            "-vn",
            "-ac",
            "1",
            "-ar",
            "16000",
            "-c:a",
            "aac",
            "-b:a",
            "64k",
            str(output_path),
        ]
    )
    return output_path


def transcribe_audio(
    client: OpenAI,
    audio_path: Path,
    *,
    source_language: str = "zh",
    model: str = "whisper-1",
    prompt: str | None = None,
) -> list[TranscriptSegment]:
    with audio_path.open("rb") as audio_file:
        kwargs: dict = dict(
            model=model,
            file=audio_file,
            language=source_language,
            response_format="verbose_json",
        )
        if prompt:
            kwargs["prompt"] = prompt
        response = client.audio.transcriptions.create(**kwargs)

    segments_payload = getattr(response, "segments", None)
    if segments_payload:
        segments = [
            TranscriptSegment(
                start=float(_get_attr_or_key(segment, "start")),
                end=float(_get_attr_or_key(segment, "end")),
                text=str(_get_attr_or_key(segment, "text")).strip(),
            )
            for segment in segments_payload
            if str(_get_attr_or_key(segment, "text")).strip()
        ]
    else:
        text = str(getattr(response, "text", "")).strip()
        duration = probe_duration(audio_path)
        segments = [TranscriptSegment(start=0.0, end=duration, text=text)] if text else []

    if not segments:
        raise RuntimeError("OpenAI transcription returned no text")
    return segments


def correct_transcript(
    client: OpenAI,
    segments: list[TranscriptSegment],
    *,
    model: str = "gpt-4o-mini",
    batch_size: int = 40,
) -> list[TranscriptSegment]:
    """Use GPT to fix homophone and transcription errors in Chinese text before translation."""
    by_id: dict[int, str] = {}
    for start in range(0, len(segments), batch_size):
        chunk = segments[start : start + batch_size]
        payload = [{"id": start + index, "text": segment.text} for index, segment in enumerate(chunk)]
        response = client.chat.completions.create(
            model=model,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are proofreading a Chinese speech-to-text transcript where individual "
                        "characters are frequently wrong due to homophone confusion.\n\n"
                        "Steps:\n"
                        "1. Read ALL segments to understand the topic(s) of the video.\n"
                        "2. For each segment, identify any word that is nonsensical in context.\n"
                        "3. Replace the wrong character with the correct homophone that makes sense.\n"
                        "   Common confusions: 吸↔袭, 井↔警, 菌↔军, 碱↔检, 肛↔肠.\n"
                        "   Example: '吸警' means nothing → '袭警' means 'assault on police' ✓\n"
                        "   Example: '吸菌' means nothing → '袭军' means 'assault on military' ✓\n"
                        "4. Do not paraphrase. Only fix misrecognized characters.\n"
                        "5. Keep all segment ids unchanged.\n"
                        "Return ONLY a JSON array: [{\"id\": 0, \"text\": \"corrected\"}, ...]"
                    ),
                },
                {
                    "role": "user",
                    "content": json.dumps(payload, ensure_ascii=False),
                },
            ],
        )
        raw_text = response.choices[0].message.content or ""
        corrections = _parse_translation_json(raw_text)
        by_id.update({int(item["id"]): str(item["text"]).strip() for item in corrections})

    return [
        TranscriptSegment(
            start=segment.start,
            end=segment.end,
            text=by_id.get(index, segment.text),
        )
        for index, segment in enumerate(segments)
    ]


def translate_segments(
    client: OpenAI,
    segments: list[TranscriptSegment],
    *,
    target_language: str = "en",
    model: str = "gpt-4o-mini",
    batch_size: int = 40,
) -> list[TranscriptSegment]:
    by_id: dict[int, str] = {}
    for start in range(0, len(segments), batch_size):
        chunk = segments[start : start + batch_size]
        payload = [
            {
                "id": start + index,
                "text": segment.text,
                "duration_seconds": round(max(segment.end - segment.start, 0.0), 2),
            }
            for index, segment in enumerate(chunk)
        ]
        response = client.chat.completions.create(
            model=model,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "Translate transcript segments into concise, natural spoken English for dubbing. "
                        "Keep each line short enough to read comfortably within its duration_seconds "
                        "at a calm pace; prefer simple wording over literal length. "
                        "Preserve the input ids exactly. Return only JSON in this shape: "
                        "[{\"id\": 0, \"text\": \"translated text\"}]."
                    ),
                },
                {
                    "role": "user",
                    "content": json.dumps(
                        {
                            "target_language": target_language,
                            "segments": payload,
                        },
                        ensure_ascii=False,
                    ),
                },
            ],
        )
        raw_text = response.choices[0].message.content or ""
        translations = _parse_translation_json(raw_text)
        by_id.update({int(item["id"]): str(item["text"]).strip() for item in translations})

    missing = [index for index in range(len(segments)) if index not in by_id]
    if missing:
        raise RuntimeError(f"translation response is missing segment ids: {missing}")

    return [
        TranscriptSegment(
            start=segment.start,
            end=segment.end,
            text=segment.text,
            translated_text=by_id[index],
        )
        for index, segment in enumerate(segments)
    ]


def write_segments_json(segments: list[TranscriptSegment], output_path: Path) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps([asdict(segment) for segment in segments], ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return output_path


def write_translation_text(segments: list[TranscriptSegment], output_path: Path) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    lines = [segment.dubbing_text.strip() for segment in segments if segment.dubbing_text.strip()]
    output_path.write_text("\n\n".join(lines) + "\n", encoding="utf-8")
    return output_path


def _parse_translation_json(raw_text: str) -> list[dict]:
    cleaned = raw_text.strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.strip("`")
        if cleaned.lower().startswith("json"):
            cleaned = cleaned[4:].strip()

    try:
        payload = json.loads(cleaned)
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"translation response was not valid JSON: {raw_text}") from exc

    if not isinstance(payload, list) or not all(isinstance(item, dict) for item in payload):
        raise RuntimeError("translation response must be a JSON array of objects")
    for item in payload:
        if "id" not in item or "text" not in item:
            raise RuntimeError("translation response items must contain id and text")
    return payload


def _get_attr_or_key(value, key: str):
    if isinstance(value, dict):
        return value[key]
    return getattr(value, key)
