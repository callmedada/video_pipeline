from pathlib import Path

import pytest

from youtube_mosaic_translator.config import load_mosaic_config, parse_time


def test_parse_time_supports_seconds_and_clock_formats() -> None:
    assert parse_time(3) == 3.0
    assert parse_time("01:02") == 62.0
    assert parse_time("01:02:03.500") == 3723.5


def test_load_mosaic_config_accepts_width_height_aliases(tmp_path: Path) -> None:
    config_path = tmp_path / "mosaic.yaml"
    config_path.write_text(
        """
regions:
  - start: 1
    end: 2
    x: 10
    y: 20
    w: 30
    h: 40
    block_size: 12
""",
        encoding="utf-8",
    )

    regions = load_mosaic_config(config_path)

    assert len(regions) == 1
    assert regions[0].width == 30
    assert regions[0].height == 40
    assert regions[0].block_size == 12


def test_load_mosaic_config_rejects_invalid_time_range(tmp_path: Path) -> None:
    config_path = tmp_path / "mosaic.yaml"
    config_path.write_text(
        """
regions:
  - start: 2
    end: 1
    x: 10
    y: 20
    width: 30
    height: 40
""",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="end must be greater"):
        load_mosaic_config(config_path)
