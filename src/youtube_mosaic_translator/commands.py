from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path
from typing import Sequence


def ensure_tool(name: str) -> None:
    if shutil.which(name) is None:
        raise RuntimeError(f"required command not found on PATH: {name}")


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
