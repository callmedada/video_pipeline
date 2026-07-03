from __future__ import annotations

import os
import shutil
import sys
from pathlib import Path

from .commands import run_command


VSR_INPAINT_MODES = ("sttn-auto", "sttn-det", "lama", "propainter", "opencv")


def default_vsr_path() -> Path:
    return Path(__file__).resolve().parents[2] / "third_party" / "video-subtitle-remover"


def default_vsr_python() -> str:
    return os.getenv("VSR_PYTHON") or sys.executable


def remove_subtitles_with_vsr(
    *,
    input_video: Path,
    output_video: Path,
    vsr_path: Path | None = None,
    python_executable: str | None = None,
    inpaint_mode: str = "sttn-auto",
    subtitle_area_coords: list[tuple[int, int, int, int]] | None = None,
) -> Path:
    repo_path = (vsr_path or default_vsr_path()).resolve()
    script_path = repo_path / "backend" / "main.py"
    python_bin = _resolve_python_executable(python_executable or default_vsr_python())

    if not script_path.exists():
        raise RuntimeError(f"VSR backend entrypoint was not found: {script_path}")
    if inpaint_mode not in VSR_INPAINT_MODES:
        raise ValueError(f"inpaint_mode must be one of: {', '.join(VSR_INPAINT_MODES)}")

    output_video.parent.mkdir(parents=True, exist_ok=True)
    command = [
        python_bin,
        str(script_path),
        "-i",
        str(input_video.resolve()),
        "-o",
        str(output_video.resolve()),
        "--inpaint-mode",
        inpaint_mode,
    ]

    for coords in subtitle_area_coords or []:
        ymin, ymax, xmin, xmax = coords
        command.extend(["-c", str(ymin), str(ymax), str(xmin), str(xmax)])

    run_command(command, cwd=repo_path)
    if not output_video.exists():
        raise RuntimeError(f"VSR completed but output video was not created: {output_video}")
    return output_video


def _resolve_python_executable(value: str) -> str:
    path = Path(value).expanduser()
    if path.is_absolute() or len(path.parts) > 1:
        if not path.is_absolute():
            path = Path.cwd() / path
        # Keep virtualenv interpreter paths instead of resolving their symlink to the base Python.
        return str(path)

    resolved = shutil.which(value)
    return resolved or value
