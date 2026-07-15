from pathlib import Path

import pytest

from youtube_mosaic_translator import video_mux


@pytest.mark.parametrize("subtitle_mode", ["soft", "burn"])
def test_mux_uses_high_quality_aac_settings(tmp_path: Path, monkeypatch, subtitle_mode: str) -> None:
    calls: list[list[str]] = []

    monkeypatch.setattr(video_mux, "ensure_tool", lambda _name: None)
    monkeypatch.setattr(video_mux, "run_command", lambda args: calls.append(list(args)))
    monkeypatch.setattr(
        video_mux,
        "probe_duration",
        lambda path: 10.0 if path.name == "video.mp4" else 12.0,
    )

    video_mux.mux_dubbed_video(
        video_path=tmp_path / "video.mp4",
        audio_path=tmp_path / "audio.wav",
        subtitles_path=tmp_path / "subtitles.srt",
        output_path=tmp_path / "final.mp4",
        subtitle_mode=subtitle_mode,
    )

    command = calls[0]
    assert _contains_sequence(command, ["-c:a", "aac"])
    assert _contains_sequence(command, ["-b:a", "192k"])
    assert _contains_sequence(command, ["-ar", "48000"])
    assert "-shortest" not in command


def _contains_sequence(values: list[str], sequence: list[str]) -> bool:
    return any(values[index : index + len(sequence)] == sequence for index in range(len(values)))
