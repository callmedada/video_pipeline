from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class MosaicRegion:
    start: float
    end: float
    x: int
    y: int
    width: int
    height: int
    block_size: int = 18

    def is_active(self, timestamp: float) -> bool:
        return self.start <= timestamp <= self.end


def parse_time(value: Any) -> float:
    """Parse seconds or HH:MM:SS.mmm style timestamps into seconds."""
    if isinstance(value, (int, float)):
        seconds = float(value)
    elif isinstance(value, str):
        raw = value.strip()
        if not raw:
            raise ValueError("time value cannot be empty")
        parts = raw.split(":")
        try:
            if len(parts) == 1:
                seconds = float(parts[0])
            elif len(parts) == 2:
                minutes, secs = parts
                seconds = int(minutes) * 60 + float(secs)
            elif len(parts) == 3:
                hours, minutes, secs = parts
                seconds = int(hours) * 3600 + int(minutes) * 60 + float(secs)
            else:
                raise ValueError
        except ValueError as exc:
            raise ValueError(f"invalid time value: {value!r}") from exc
    else:
        raise ValueError(f"invalid time value: {value!r}")

    if seconds < 0:
        raise ValueError(f"time value cannot be negative: {value!r}")
    return seconds


def load_mosaic_config(path: Path) -> list[MosaicRegion]:
    with path.open("r", encoding="utf-8") as file:
        data = yaml.safe_load(file) or {}

    raw_regions = data if isinstance(data, list) else data.get("regions", [])
    if not isinstance(raw_regions, list):
        raise ValueError("mosaic config must contain a 'regions' list")

    regions = [_parse_region(item, index) for index, item in enumerate(raw_regions, start=1)]
    if not regions:
        raise ValueError("mosaic config must contain at least one region")
    return regions


def _parse_region(item: Any, index: int) -> MosaicRegion:
    if not isinstance(item, dict):
        raise ValueError(f"region #{index} must be a mapping")

    try:
        start = parse_time(item["start"])
        end = parse_time(item["end"])
        x = int(item["x"])
        y = int(item["y"])
        width = int(item.get("width", item.get("w")))
        height = int(item.get("height", item.get("h")))
        block_size = int(item.get("block_size", 18))
    except KeyError as exc:
        raise ValueError(f"region #{index} is missing required field: {exc.args[0]}") from exc
    except (TypeError, ValueError) as exc:
        raise ValueError(f"region #{index} contains invalid values") from exc

    if end <= start:
        raise ValueError(f"region #{index} end must be greater than start")
    if x < 0 or y < 0:
        raise ValueError(f"region #{index} x/y must be non-negative")
    if width <= 0 or height <= 0:
        raise ValueError(f"region #{index} width/height must be positive")
    if block_size < 2:
        raise ValueError(f"region #{index} block_size must be at least 2")

    return MosaicRegion(
        start=start,
        end=end,
        x=x,
        y=y,
        width=width,
        height=height,
        block_size=block_size,
    )
