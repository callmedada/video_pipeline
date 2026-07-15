from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path
from typing import Sequence


def ensure_tool(name: str) -> None:
    if shutil.which(name) is None:
        raise RuntimeError(f"required command not found on PATH: {name}")


def resolve_ffmpeg(*, require_filter: str | None = None) -> str:
    candidates: list[str] = []
    for path in (
        shutil.which("ffmpeg"),
        "/opt/homebrew/opt/ffmpeg-full/bin/ffmpeg",
        "/opt/anaconda3/bin/ffmpeg",
    ):
        if not path or path in candidates:
            continue
        if path.startswith("/") and not Path(path).exists():
            continue
        candidates.append(path)

    if not candidates:
        raise RuntimeError("required command not found on PATH: ffmpeg")

    if require_filter is None:
        return candidates[0]

    for candidate in candidates:
        if _ffmpeg_has_filter(candidate, require_filter):
            return candidate

    raise RuntimeError(
        f"no ffmpeg build with '{require_filter}' filter found; "
        "install ffmpeg with libass (e.g. brew install ffmpeg-full)"
    )


def _ffmpeg_has_filter(ffmpeg_path: str, filter_name: str) -> bool:
    process = subprocess.run(
        [ffmpeg_path, "-filters"],
        capture_output=True,
        text=True,
        check=False,
    )
    if process.returncode != 0:
        return False
    marker = f" {filter_name} "
    return any(marker in line for line in process.stdout.splitlines())


def run_command(args: Sequence[str], *, cwd: Path | None = None) -> None:
    process = subprocess.run(
        list(args),
        cwd=cwd,
        capture_output=True,
        text=True,
        check=False,
    )
    if process.returncode != 0:
        stderr = process.stderr.strip()
        stdout = process.stdout.strip()
        detail = stderr or stdout or "no command output"
        raise RuntimeError(f"command failed: {' '.join(args)}\n{detail}")


def probe_duration(path: Path) -> float:
    ensure_tool("ffprobe")
    process = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "json",
            str(path),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    if process.returncode != 0:
        raise RuntimeError(process.stderr.strip() or f"failed to probe duration for {path}")

    payload = json.loads(process.stdout)
    return float(payload["format"]["duration"])
