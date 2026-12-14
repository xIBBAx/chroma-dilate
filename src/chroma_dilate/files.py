"""Reading and writing pictures, and finding a sequence's frames in order."""

from __future__ import annotations

import glob
import re
from collections.abc import Iterable
from pathlib import Path

import cv2
import numpy as np

from .screen import Bytes

KINDS = {".png", ".jpg", ".jpeg", ".webp", ".tga", ".tif", ".tiff", ".bmp"}


def read(path: Path) -> Bytes:
    """A picture as 8-bit RGB, or RGBA when it has any transparency."""
    data = np.fromfile(path, dtype=np.uint8)  # not imread: it cannot open a path with other alphabets on Windows
    image = cv2.imdecode(data, cv2.IMREAD_UNCHANGED) if data.size else None
    if image is None:
        raise ValueError(f"{path} is not a picture that can be read")
    if image.dtype == np.uint16:
        image = np.round(image / 257).astype(np.uint8)
    if image.dtype != np.uint8:
        raise ValueError(f"{path} is {image.dtype}; only 8 and 16-bit pictures are read")
    if image.ndim == 2:
        return cv2.cvtColor(image, cv2.COLOR_GRAY2RGB).astype(np.uint8)
    if image.shape[2] == 4 and (image[..., 3] < 255).any():
        return cv2.cvtColor(image, cv2.COLOR_BGRA2RGBA).astype(np.uint8)
    return cv2.cvtColor(image[..., :3], cv2.COLOR_BGR2RGB).astype(np.uint8)


def write(path: Path, image: Bytes) -> None:
    """Save RGB or RGBA as PNG. The colour under transparent pixels is kept, which some image libraries drop."""
    order = cv2.COLOR_RGBA2BGRA if image.shape[2] == 4 else cv2.COLOR_RGB2BGR
    ok, data = cv2.imencode(".png", cv2.cvtColor(image, order))
    if not ok:
        raise ValueError(f"could not encode {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    data.tofile(path)


def find(inputs: Iterable[str]) -> list[Path]:
    """The pictures named by files, folders and patterns, frame 2 before frame 10."""
    found: list[Path] = []
    for text in inputs:
        path = Path(text)
        if path.is_dir():
            some = [p for p in path.iterdir() if p.suffix.lower() in KINDS]
        elif path.exists():
            some = [path]
        else:  # a shell on Windows hands patterns over as they are
            some = [p for p in map(Path, glob.glob(text)) if p.suffix.lower() in KINDS]
        if not some:
            raise FileNotFoundError(f"no pictures at {text}")
        found += sorted(some, key=lambda p: _natural(p.name))
    return list(dict.fromkeys(found))


def _natural(name: str) -> list[tuple[int, int | str]]:
    return [(0, int(part)) if part.isdigit() else (1, part.lower()) for part in re.split(r"(\d+)", name) if part]
