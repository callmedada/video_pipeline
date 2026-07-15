from pathlib import Path

from youtube_mosaic_translator.landscape_compose import (
    _escape_ass_text,
    _format_title_for_ass,
    parse_srt,
    write_landscape_ass,
)


def test_format_subtitle_wraps_long_lines() -> None:
    from youtube_mosaic_translator.landscape_compose import _format_subtitle_for_ass, _subtitle_max_chars

    assert _subtitle_max_chars(1080, 42, 12) >= 40
    wrapped = _format_subtitle_for_ass(
        "Your remains slam into the rusty surface at terminal velocity. Impact crater: instant oblivion.",
        42,
        1080,
        12,
    )
    assert r"\N" in wrapped


def test_parse_srt_reads_blocks(tmp_path: Path) -> None:
    srt = tmp_path / "sub.srt"
    srt.write_text(
        "1\n00:00:00,000 --> 00:00:02,500\nHello world.\n\n"
        "2\n00:00:02,500 --> 00:00:04,000\nSecond line.\n",
        encoding="utf-8",
    )
    cues = parse_srt(srt)
    assert len(cues) == 2
    assert cues[0][2] == "Hello world."


def test_format_title_splits_after_colon() -> None:
    title = _format_title_for_ass("Falling Into Mars: A Second-by-Second Nightmare")
    assert title == "Falling Into Mars:\\NA Second-by-Second Nightmare"


def test_escape_ass_text_preserves_newline_marker() -> None:
    assert _escape_ass_text(r"line one\Nline two") == r"line one\Nline two"


def test_write_landscape_ass_includes_title_and_subtitles(tmp_path: Path) -> None:
    srt = tmp_path / "sub.srt"
    srt.write_text("1\n00:00:01,000 --> 00:00:03,000\nBottom text.\n", encoding="utf-8")
    ass = tmp_path / "out.ass"
    write_landscape_ass(
        ass,
        title="Demo Title",
        subtitles_path=srt,
        duration_seconds=5.0,
        top_margin_v=33,
        bottom_margin_v=56,
        title_font_size=64,
        subtitle_font_size=30,
    )
    content = ass.read_text(encoding="utf-8")
    assert "Style: Title" in content
    assert "Style: BottomSub" in content
    assert "Demo Title" in content
    assert "Bottom text." in content
