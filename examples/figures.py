"""Draw the README's pictures from a synthetic sprite: ``python examples/figures.py`` writes them to ``docs/``.

Each close-up is drawn the way a graphics card draws a sprite that is enlarged: colour and alpha are filtered
apart, then combined over a dark ground and a light one.
"""

from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tests"))

import synth  # noqa: E402

from chroma_dilate import Options, Screen, cut, cut_all, qa_sheet  # noqa: E402
from chroma_dilate.files import write  # noqa: E402
from chroma_dilate.screen import floats  # noqa: E402

DARK, LIGHT = (0.06, 0.08, 0.10), (0.94, 0.92, 0.87)
SPOT, SPAN, SIZE = (116, 26), 28, 448


def by_hue_alone(frame: synth.Bytes) -> synth.Bytes:
    """Alpha from how green a pixel is, and the pixel's own colour."""
    green = Screen.parse("green")
    alpha = 1 - np.clip(green.excess(floats(frame)) / green.strength, 0, 1)
    return np.dstack([frame, np.round(alpha * 255).astype(np.uint8)])


def drawn(rgba: synth.Bytes) -> synth.Bytes:
    """A close-up of the sprite's edge as a graphics card filters it, half over dark and half over light."""
    x, y = SPOT
    patch = floats(rgba[y : y + SPAN, x : x + SPAN])
    big = cv2.resize(patch, (SIZE, SIZE), interpolation=cv2.INTER_LINEAR)
    ground = np.empty((SIZE, SIZE, 3), dtype=np.float32)
    ground[:, : SIZE // 2], ground[:, SIZE // 2 :] = DARK, LIGHT
    alpha = big[..., 3:]
    return synth.to_bytes(np.asarray(big[..., :3] * alpha + ground * (1 - alpha), dtype=np.float32))


def main() -> None:
    """Write every picture the README shows."""
    frame = synth.flower(turn=0.3, petal=(0.86, 0.45, 0.36)).over(synth.GREEN)
    write(ROOT / "docs/edge_hue_key.png", drawn(by_hue_alone(frame)))
    write(ROOT / "docs/edge_black_under.png", drawn(cut(frame, Options(bleed=0))))
    write(ROOT / "docs/edge_clean.png", drawn(cut(frame)))
    walk = [synth.flower(256, turn=0.05 * i, outline=1.5).over(synth.GREEN) for i in range(5)]
    walk[2][110:124, 150:166] = (0, 255, 0)
    write(ROOT / "docs/qa_sheet.png", qa_sheet(walk, list(cut_all(walk)), rows=3))


if __name__ == "__main__":
    main()
