from __future__ import annotations

import json
from pathlib import Path

from openai import OpenAI

from .auto_models import VisualTextCandidate, VisualTextReplacement


def translate_visual_text_candidates(
    client: OpenAI,
    candidates: list[VisualTextCandidate],
    *,
    target_language: str = "en",
    model: str = "gpt-4o-mini",
    batch_size: int = 30,
) -> list[VisualTextReplacement]:
    if not candidates:
        return []

    by_id: dict[int, str] = {}
    for start in range(0, len(candidates), batch_size):
        chunk = candidates[start : start + batch_size]
        payload = [
            {
                "id": start + index,
                "text": candidate.text,
            }
            for index, candidate in enumerate(chunk)
        ]
        response = client.chat.completions.create(
            model=model,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "Translate Chinese on-screen video text into concise natural English. "
                        "These are visual labels, titles, or captions that will be drawn back "
                        "onto the video, so keep translations short and readable. "
                        "Preserve ids exactly. Return only JSON: "
                        "[{\"id\": 0, \"text\": \"translated text\"}]."
                    ),
                },
                {
                    "role": "user",
                    "content": json.dumps(
                        {
                            "target_language": target_language,
                            "items": payload,
                        },
                        ensure_ascii=False,
                    ),
                },
            ],
        )
        raw_text = response.choices[0].message.content or ""
        for item in _parse_json_array(raw_text):
            by_id[int(item["id"])] = str(item["text"]).strip()

    replacements: list[VisualTextReplacement] = []
    for index, candidate in enumerate(candidates):
        translated = by_id.get(index, "").strip()
        if not translated:
            continue
        replacements.append(
            VisualTextReplacement(
                start=candidate.start,
                end=candidate.end,
                source_text=candidate.text,
                translated_text=translated,
                x=candidate.x,
                y=candidate.y,
                width=candidate.width,
                height=candidate.height,
            )
        )
    return replacements


def overlay_visual_text_replacements(
    input_video: Path,
    output_video: Path,
    replacements: list[VisualTextReplacement],
) -> Path:
    if not replacements:
        return input_video

    try:
        import cv2
    except ImportError:
        raise RuntimeError("opencv-contrib-python is required: pip install opencv-contrib-python")

    capture = cv2.VideoCapture(str(input_video))
    if not capture.isOpened():
        raise RuntimeError(f"failed to open video: {input_video}")

    fps = capture.get(cv2.CAP_PROP_FPS)
    frame_width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if fps <= 0 or frame_width <= 0 or frame_height <= 0:
        capture.release()
        raise RuntimeError(f"failed to read video metadata: {input_video}")

    output_video.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(
        str(output_video),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (frame_width, frame_height),
    )
    if not writer.isOpened():
        capture.release()
        raise RuntimeError(f"failed to create video writer: {output_video}")

    frame_index = 0
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break

            timestamp = frame_index / fps
            for replacement in replacements:
                if replacement.start <= timestamp <= replacement.end:
                    _draw_replacement(frame, replacement, frame_width, frame_height, cv2)

            writer.write(frame)
            frame_index += 1
    finally:
        capture.release()
        writer.release()

    return output_video


def _draw_replacement(frame, replacement: VisualTextReplacement, frame_width: int, frame_height: int, cv2) -> None:
    x0 = max(0, replacement.x)
    y0 = max(0, replacement.y)
    x1 = min(frame_width, replacement.x + replacement.width)
    y1 = min(frame_height, replacement.y + replacement.height)
    if x1 <= x0 or y1 <= y0:
        return

    pad = max(6, int((y1 - y0) * 0.10))
    overlay = frame.copy()
    cv2.rectangle(overlay, (x0, y0), (x1, y1), (245, 245, 245), thickness=-1)
    cv2.addWeighted(overlay, 0.94, frame, 0.06, 0, dst=frame)

    font = cv2.FONT_HERSHEY_SIMPLEX
    thickness = max(1, int((y1 - y0) / 55))
    scale = max(0.45, min((y1 - y0) / 90, 1.8))
    max_text_width = max(1, (x1 - x0) - 2 * pad)
    max_text_height = max(1, (y1 - y0) - 2 * pad)

    lines = _wrap_text(replacement.translated_text, font, scale, thickness, max_text_width, cv2)
    line_height = _line_height(font, scale, thickness, cv2)
    while scale > 0.35 and lines and line_height * len(lines) > max_text_height:
        scale *= 0.90
        lines = _wrap_text(replacement.translated_text, font, scale, thickness, max_text_width, cv2)
        line_height = _line_height(font, scale, thickness, cv2)

    total_height = line_height * len(lines)
    y = y0 + max(pad + line_height, ((y1 - y0) - total_height) // 2 + line_height)
    for line in lines:
        text_width = cv2.getTextSize(line, font, scale, thickness)[0][0]
        x = x0 + max(pad, ((x1 - x0) - text_width) // 2)
        cv2.putText(
            frame,
            line,
            (x, min(y, y1 - pad)),
            font,
            scale,
            (20, 20, 20),
            thickness,
            cv2.LINE_AA,
        )
        y += line_height


def _wrap_text(text: str, font, scale: float, thickness: int, max_width: int, cv2) -> list[str]:
    words = text.split()
    if not words:
        return []

    lines: list[str] = []
    current = words[0]
    for word in words[1:]:
        candidate = f"{current} {word}"
        width = cv2.getTextSize(candidate, font, scale, thickness)[0][0]
        if width <= max_width:
            current = candidate
        else:
            lines.append(current)
            current = word
    lines.append(current)
    return lines


def _line_height(font, scale: float, thickness: int, cv2) -> int:
    height = cv2.getTextSize("Ag", font, scale, thickness)[0][1]
    return int(height * 1.35)


def _parse_json_array(raw_text: str) -> list[dict]:
    cleaned = raw_text.strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.strip("`")
        if cleaned.lower().startswith("json"):
            cleaned = cleaned[4:].strip()

    payload = json.loads(cleaned)
    if not isinstance(payload, list) or not all(isinstance(item, dict) for item in payload):
        raise RuntimeError("visual text translation response must be a JSON array of objects")
    for item in payload:
        if "id" not in item or "text" not in item:
            raise RuntimeError("visual text translation items must contain id and text")
    return payload
