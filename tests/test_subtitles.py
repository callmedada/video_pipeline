from youtube_mosaic_translator.models import TranscriptSegment
from youtube_mosaic_translator.subtitles import format_srt_timestamp, write_srt


def test_format_srt_timestamp_rounds_milliseconds() -> None:
    assert format_srt_timestamp(0) == "00:00:00,000"
    assert format_srt_timestamp(62.3456) == "00:01:02,346"
    assert format_srt_timestamp(3723.5) == "01:02:03,500"


def test_write_srt_uses_translated_text(tmp_path) -> None:
    output_path = tmp_path / "subtitles.srt"
    write_srt(
        [
            TranscriptSegment(
                start=0,
                end=1.25,
                text="你好",
                translated_text="Hello.",
            )
        ],
        output_path,
    )

    assert output_path.read_text(encoding="utf-8") == (
        "1\n"
        "00:00:00,000 --> 00:00:01,250\n"
        "Hello.\n"
    )
