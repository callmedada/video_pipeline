from __future__ import annotations

import re
from pathlib import Path

from .commands import probe_duration, resolve_ffmpeg, run_command
from .video_mux import _escape_filter_path


def compose_landscape_16x9(
    *,
    input_video: Path,
    output_video: Path,
    title: str,
    subtitles_path: Path,
    top_bar_px: int = 130,
    bottom_bar_px: int = 170,
    title_font_size: int = 64,
    subtitle_font_size: int = 30,
) -> Path:
    return compose_titled_video(
        input_video=input_video,
        output_video=output_video,
        title=title,
        subtitles_path=subtitles_path,
        frame_width=1920,
        frame_height=1080,
        top_bar_px=top_bar_px,
        bottom_bar_px=bottom_bar_px,
        title_font_size=title_font_size,
        subtitle_font_size=subtitle_font_size,
    )


def compose_short_video(
    *,
    input_video: Path,
    output_video: Path,
    title: str,
    subtitles_path: Path,
    top_bar_px: int = 200,
    bottom_bar_px: int = 420,
    title_font_size: int = 52,
    subtitle_font_size: int = 42,
    subtitle_margin_h: int = 12,
) -> Path:
    """9:16 short-form layout: large title on top, video in the middle, subtitles at bottom."""
    return compose_titled_video(
        input_video=input_video,
        output_video=output_video,
        title=title,
        subtitles_path=subtitles_path,
        frame_width=1080,
        frame_height=1920,
        top_bar_px=top_bar_px,
        bottom_bar_px=bottom_bar_px,
        title_font_size=title_font_size,
        subtitle_font_size=subtitle_font_size,
        subtitle_margin_h=subtitle_margin_h,
    )


def compose_titled_video(
    *,
    input_video: Path,
    output_video: Path,
    title: str,
    subtitles_path: Path,
    frame_width: int,
    frame_height: int,
    top_bar_px: int,
    bottom_bar_px: int,
    title_font_size: int,
    subtitle_font_size: int,
    subtitle_margin_h: int = 40,
) -> Path:
    output_video.parent.mkdir(parents=True, exist_ok=True)

    video_h = frame_height - top_bar_px - bottom_bar_px
    if video_h <= 0:
        raise ValueError("top_bar_px + bottom_bar_px must be less than frame height")

    duration = probe_duration(input_video)
    ass_path = output_video.with_suffix(f".{frame_width}x{frame_height}.ass")
    write_titled_ass(
        ass_path,
        title=title,
        subtitles_path=subtitles_path,
        duration_seconds=duration,
        play_res_x=frame_width,
        play_res_y=frame_height,
        top_margin_v=max((top_bar_px - title_font_size) // 2, 16),
        bottom_margin_v=max(bottom_bar_px // 5, 24),
        title_font_size=title_font_size,
        subtitle_font_size=subtitle_font_size,
        subtitle_margin_h=subtitle_margin_h,
    )

    ffmpeg = resolve_ffmpeg(require_filter="ass")
    output_duration = max(probe_duration(input_video), duration)
    vf = (
        f"[0:v]scale={frame_width}:{video_h}:force_original_aspect_ratio=decrease,"
        f"pad={frame_width}:{video_h}:(ow-iw)/2:(oh-ih)/2:black,"
        f"pad={frame_width}:{frame_height}:0:{top_bar_px}:black,"
        f"ass={_escape_filter_path(ass_path)}[v]"
    )
    video_pad = max(0.0, output_duration - duration)
    if video_pad > 0.01:
        vf = f"{vf};[v]tpad=stop_mode=clone:stop_duration={video_pad:.3f}[outv]"
        video_map = "[outv]"
    else:
        video_map = "[v]"

    run_command(
        [
            ffmpeg,
            "-y",
            "-i",
            str(input_video),
            "-filter_complex",
            vf,
            "-map",
            video_map,
            "-map",
            "0:a?",
            "-t",
            f"{output_duration:.3f}",
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "copy",
            str(output_video),
        ]
    )
    return output_video


def title_from_script_markdown(script_path: Path) -> str:
    for line in script_path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if stripped.startswith("#"):
            return stripped.lstrip("#").strip()
    return script_path.stem


def write_titled_ass(
    output_path: Path,
    *,
    title: str,
    subtitles_path: Path,
    duration_seconds: float,
    play_res_x: int,
    play_res_y: int,
    top_margin_v: int,
    bottom_margin_v: int,
    title_font_size: int,
    subtitle_font_size: int,
    subtitle_margin_h: int = 40,
) -> Path:
    cues = parse_srt(subtitles_path)
    title_text = _format_title_for_ass(title.strip() or "Untitled")
    end_time = _seconds_to_ass_time(duration_seconds)

    lines = [
        "[Script Info]",
        "Title: titled video compose",
        "ScriptType: v4.00+",
        f"PlayResX: {play_res_x}",
        f"PlayResY: {play_res_y}",
        "WrapStyle: 2",
        "",
        "[V4+ Styles]",
        "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, "
        "Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, "
        "Alignment, MarginL, MarginR, MarginV, Encoding",
        _ass_style(
            "Title",
            font_size=title_font_size,
            alignment=8,
            margin_v=top_margin_v,
            bold=True,
            outline=3,
        ),
        _ass_style(
            "BottomSub",
            font_size=subtitle_font_size,
            alignment=2,
            margin_v=bottom_margin_v,
            margin_l=subtitle_margin_h,
            margin_r=subtitle_margin_h,
            bold=True,
            outline=3,
        ),
        "",
        "[Events]",
        "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text",
        f"Dialogue: 0,0:00:00.00,{end_time},Title,,0,0,0,,{title_text}",
    ]
    for start, end, text in cues:
        lines.append(
            "Dialogue: 0,"
            f"{_srt_timestamp_to_ass(start)},"
            f"{_srt_timestamp_to_ass(end)},"
            f"BottomSub,,0,0,0,,"
            f"{_format_subtitle_for_ass(text, subtitle_font_size, play_res_x, subtitle_margin_h)}"
        )

    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return output_path


def write_landscape_ass(
    output_path: Path,
    *,
    title: str,
    subtitles_path: Path,
    duration_seconds: float,
    top_margin_v: int,
    bottom_margin_v: int,
    title_font_size: int,
    subtitle_font_size: int,
    subtitle_margin_h: int = 40,
) -> Path:
    return write_titled_ass(
        output_path,
        title=title,
        subtitles_path=subtitles_path,
        duration_seconds=duration_seconds,
        play_res_x=1920,
        play_res_y=1080,
        top_margin_v=top_margin_v,
        bottom_margin_v=bottom_margin_v,
        title_font_size=title_font_size,
        subtitle_font_size=subtitle_font_size,
    )


def parse_srt(path: Path) -> list[tuple[str, str, str]]:
    content = path.read_text(encoding="utf-8").strip()
    if not content:
        return []

    cues: list[tuple[str, str, str]] = []
    for block in re.split(r"\n\s*\n", content):
        lines = [line.strip() for line in block.splitlines() if line.strip()]
        if len(lines) < 3:
            continue
        timing = lines[1]
        if " --> " not in timing:
            continue
        start, end = timing.split(" --> ", 1)
        text = "\n".join(lines[2:])
        cues.append((start.strip(), end.strip(), text.strip()))
    return cues


def _ass_style(
    name: str,
    *,
    font_size: int,
    alignment: int,
    margin_v: int,
    bold: bool,
    outline: int,
    margin_l: int = 40,
    margin_r: int = 40,
) -> str:
    return (
        f"Style: {name},Arial,{font_size},&H00FFFFFF,&H000000FF,&H00000000,&H80000000,"
        f"{1 if bold else 0},0,0,0,100,100,0,0,1,{outline},1,"
        f"{alignment},{margin_l},{margin_r},{margin_v},1"
    )


def _format_subtitle_for_ass(
    text: str,
    font_size: int,
    frame_width: int,
    margin_h: int,
    *,
    max_lines: int = 5,
) -> str:
    max_chars = _subtitle_max_chars(frame_width, font_size, margin_h)
    words = re.sub(r"\s+", " ", text).strip().split()
    if not words:
        return ""
    lines: list[str] = []
    current: list[str] = []
    for word in words:
        candidate = " ".join([*current, word])
        if len(candidate) <= max_chars:
            current.append(word)
            continue
        if current:
            lines.append(" ".join(current))
        current = [word]
    if current:
        lines.append(" ".join(current))
    wrapped = "\\N".join(_escape_ass_text(line) for line in lines[:max_lines])
    return wrapped


def _subtitle_max_chars(frame_width: int, font_size: int, margin_h: int) -> int:
    usable = max(frame_width - (margin_h * 2), 240)
    return max(24, int(usable / max(font_size * 0.52, 1)))


def _format_title_for_ass(title: str) -> str:
    collapsed = re.sub(r"\s+", " ", title).strip()
    if len(collapsed) <= 42:
        return _escape_ass_text(collapsed)
    if ": " in collapsed:
        head, tail = collapsed.split(": ", 1)
        return f"{_escape_ass_text(head + ':')}\\N{_escape_ass_text(tail)}"
    midpoint = len(collapsed) // 2
    split_at = collapsed.rfind(" ", 0, midpoint)
    if split_at <= 0:
        split_at = collapsed.find(" ", midpoint)
    if split_at <= 0:
        return _escape_ass_text(collapsed[:120])
    return f"{_escape_ass_text(collapsed[:split_at].strip())}\\N{_escape_ass_text(collapsed[split_at + 1 :].strip())}"


def _seconds_to_ass_time(seconds: float) -> str:
    total_cs = max(0, round(seconds * 100))
    hours, remainder = divmod(total_cs, 360_000)
    minutes, remainder = divmod(remainder, 6_000)
    secs, centis = divmod(remainder, 100)
    return f"{hours}:{minutes:02}:{secs:02}.{centis:02}"


def _srt_timestamp_to_ass(timestamp: str) -> str:
    hours, minutes, rest = timestamp.split(":")
    seconds, millis = rest.split(",")
    centis = int(millis) // 10
    return f"{int(hours)}:{minutes}:{seconds}.{centis:02}"


def _escape_ass_text(text: str) -> str:
    newline = "\x00ASS_NL\x00"
    protected = text.replace(r"\N", newline)
    escaped = protected.replace("\\", "\\\\")
    escaped = escaped.replace("{", "\\{")
    escaped = escaped.replace("}", "\\}")
    escaped = re.sub(r"\r?\n", newline, escaped)
    return escaped.replace(newline, r"\N")
