"""Stable source labels shared by the source classifier and training code."""

from __future__ import annotations

SOURCE_CLASSES: tuple[str, ...] = (
    "tartan_drive",
    "recon",
    "scand",
    "sacson",
    "stanford",
    "lcvn",
)

SOURCE_TO_INDEX: dict[str, int] = {
    name: index for index, name in enumerate(SOURCE_CLASSES)
}
INDEX_TO_SOURCE: dict[int, str] = {
    index: name for name, index in SOURCE_TO_INDEX.items()
}

UNKNOWN_SOURCE = "lcvn"


def normalize_source(source: str | None) -> str:
    """Normalize a source name to one of the known labels."""
    name = str(source).strip().lower() if source else ""
    return name if name in SOURCE_TO_INDEX else UNKNOWN_SOURCE


def source_to_index(source: str | None) -> int:
    """Map a source name to its classifier index."""
    return SOURCE_TO_INDEX[normalize_source(source)]


def index_to_source(index: int) -> str:
    """Map a classifier index back to a source name."""
    return INDEX_TO_SOURCE.get(int(index), UNKNOWN_SOURCE)
