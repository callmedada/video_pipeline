from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class TranscriptSegment:
    """A source transcript segment and its translated dubbing text."""

    start: float
    end: float
    text: str
    translated_text: str | None = None

    @property
    def dubbing_text(self) -> str:
        return self.translated_text or self.text
