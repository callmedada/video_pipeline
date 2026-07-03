from youtube_mosaic_translator.config import MosaicRegion
from youtube_mosaic_translator.mosaic import clip_region


def test_clip_region_trims_to_frame_bounds() -> None:
    region = MosaicRegion(
        start=0,
        end=1,
        x=90,
        y=40,
        width=30,
        height=20,
        block_size=8,
    )

    clipped = clip_region(region, frame_width=100, frame_height=50)

    assert clipped is not None
    assert clipped.x == 90
    assert clipped.y == 40
    assert clipped.width == 10
    assert clipped.height == 10


def test_clip_region_returns_none_when_outside_frame() -> None:
    region = MosaicRegion(
        start=0,
        end=1,
        x=120,
        y=40,
        width=30,
        height=20,
        block_size=8,
    )

    assert clip_region(region, frame_width=100, frame_height=50) is None
