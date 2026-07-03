from pathlib import Path

from youtube_mosaic_translator import subtitle_remover
from youtube_mosaic_translator.cli import build_parser
from youtube_mosaic_translator.subtitle_remover import remove_subtitles_with_vsr


def test_remove_subtitles_with_vsr_builds_expected_command(tmp_path: Path, monkeypatch) -> None:
    vsr_path = tmp_path / "video-subtitle-remover"
    backend_path = vsr_path / "backend"
    backend_path.mkdir(parents=True)
    (backend_path / "main.py").write_text("print('stub')\n", encoding="utf-8")

    input_video = tmp_path / "input.mp4"
    input_video.write_bytes(b"video")
    output_video = tmp_path / "output.mp4"
    calls = []

    def fake_run_command(args, *, cwd=None):
        calls.append((list(args), cwd))
        output_video.write_bytes(b"processed")

    monkeypatch.setattr(subtitle_remover, "run_command", fake_run_command)

    result = remove_subtitles_with_vsr(
        input_video=input_video,
        output_video=output_video,
        vsr_path=vsr_path,
        python_executable="python-vsr",
        inpaint_mode="opencv",
        subtitle_area_coords=[(10, 20, 30, 40)],
    )

    command, cwd = calls[0]
    assert result == output_video
    assert cwd == vsr_path.resolve()
    assert command[:6] == [
        "python-vsr",
        str((backend_path / "main.py").resolve()),
        "-i",
        str(input_video.resolve()),
        "-o",
        str(output_video.resolve()),
    ]
    assert command[6:8] == ["--inpaint-mode", "opencv"]
    assert command[-5:] == ["-c", "10", "20", "30", "40"]


def test_main_parser_supports_subtitle_removal_without_mosaic_config() -> None:
    args = build_parser().parse_args(
        [
            "--url",
            "https://www.youtube.com/watch?v=demo",
            "--remove-subtitles-only",
        ]
    )

    assert args.remove_subtitles_only is True
    assert args.mosaic_config is None
