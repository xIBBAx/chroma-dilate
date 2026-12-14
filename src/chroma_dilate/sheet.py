"""One picture that shows whether a cut animation is clean: every frame a row, and the worst spot of each close up."""

from __future__ import annotations

from collections.abc import Sequence

import cv2
import numpy as np

from .matte import neighbours
from .measure import edge_error_map, flicker_map
from .screen import Bytes, Floats, floats

DARK, LIGHT, PAPER, INK = (16, 20, 26), (240, 236, 226), (250, 249, 246), (28, 27, 25)
POPPED = (214, 60, 34)
CELL, GAP, HEAD, SIDE = 220, 10, 34, 64
COLUMNS = ("frame", "alpha", "on dark", "on light", "popped", "worst spot")


def qa_sheet(
    sources: Sequence[Bytes], cuts: Sequence[Bytes], *, loop: bool = False, rows: int = 12, zoom: int = 5
) -> Bytes:
    """A contact sheet of consecutive frames; of a long sequence, the ``rows`` around the worst flicker.

    Columns: the frame as it came, its alpha, the cut over a dark and a light ground, what was there for this
    frame only (in red), and the place with the worst edge, enlarged without smoothing.
    """
    if not cuts or len(sources) != len(cuts):
        raise ValueError("a sheet needs the same number of frames and cuts, and at least one")
    if len({c.shape for c in cuts}) != 1:
        raise ValueError("every frame on a sheet has to be the same size")
    blank = np.zeros(cuts[0].shape[:2], dtype=np.float32)
    pops = [blank] * len(cuts)
    for i in range(len(cuts)):
        if around := neighbours(i, len(cuts), loop):
            pops[i] = flicker_map(cuts[around[0]], cuts[i], cuts[around[1]])
    worst = int(np.argmax([p.sum() for p in pops]))
    first = min(max(0, worst - rows // 2), max(0, len(cuts) - rows))
    shown = range(first, min(len(cuts), first + rows))

    x0, y0, x1, y1 = _bounds([cuts[i] for i in shown])
    width = max(60, round(CELL * (x1 - x0) / (y1 - y0)))
    widths = [width] * 5 + [CELL]
    sheet = np.full(
        (HEAD + len(shown) * (CELL + GAP), SIDE + sum(widths) + GAP * len(widths), 3), PAPER, dtype=np.uint8
    )
    left = SIDE
    for name, w in zip(COLUMNS, widths, strict=True):
        _write(sheet, name, left, HEAD - 12)
        left += w + GAP
    for row, i in enumerate(shown):
        top = HEAD + row * (CELL + GAP)
        _write(sheet, str(i), 14, top + CELL // 2)
        cut = cuts[i]
        alpha = np.repeat(cut[..., 3:4], 3, axis=2)
        dim = np.asarray(alpha * 0.35 + 30, dtype=np.float32)
        mark = np.clip(pops[i][..., None] * 2, 0, 1)
        red = dim * (1 - mark) + np.array(POPPED, dtype=np.float32) * mark
        source = sources[i]
        if source.shape[:2] != cut.shape[:2]:
            source = cv2.resize(source, (cut.shape[1], cut.shape[0]), interpolation=cv2.INTER_AREA).astype(np.uint8)
        panels = [source[..., :3], alpha, over(cut, DARK), over(cut, LIGHT), red.astype(np.uint8)]
        left = SIDE
        for panel in panels:
            sheet[top : top + CELL, left : left + width] = _fit(panel[y0:y1, x0:x1], width, CELL)
            left += width + GAP
        sheet[top : top + CELL, left : left + CELL] = _close_up(cut, edge_error_map(cut) + pops[i] * 255, CELL, zoom)
    return sheet


def over(rgba: Bytes, ground: tuple[int, int, int]) -> Bytes:
    """A straight-alpha cut composited on one flat colour."""
    a = floats(rgba[..., 3:4])
    return np.round(rgba[..., :3] * a + np.array(ground, dtype=np.float32) * (1 - a)).astype(np.uint8)


def _bounds(cuts: Sequence[Bytes]) -> tuple[int, int, int, int]:
    """The box that holds the subject in every frame shown, with a little air around it."""
    seen = np.maximum.reduce([c[..., 3] for c in cuts]) > 0
    h, w = seen.shape
    if not seen.any():
        return 0, 0, w, h
    ys, xs = np.flatnonzero(seen.any(axis=1)), np.flatnonzero(seen.any(axis=0))
    air = max(4, round(max(h, w) * 0.02))
    return (
        max(0, int(xs[0]) - air),
        max(0, int(ys[0]) - air),
        min(w, int(xs[-1]) + 1 + air),
        min(h, int(ys[-1]) + 1 + air),
    )


def _close_up(cut: Bytes, badness: Floats, size: int, zoom: int) -> Bytes:
    """The worst few pixels, half over dark and half over light, since a fringe shows on one of the two."""
    span = max(8, size // zoom)
    _, _, _, (x, y) = cv2.minMaxLoc(cv2.blur(badness, (7, 7)))
    h, w = badness.shape
    x0, y0 = min(max(0, x - span // 2), max(0, w - span)), min(max(0, y - span // 2), max(0, h - span))
    patch = cut[y0 : y0 + span, x0 : x0 + span]
    both = over(patch, LIGHT)
    both[:, : patch.shape[1] // 2] = over(patch, DARK)[:, : patch.shape[1] // 2]
    return cv2.resize(both, (size, size), interpolation=cv2.INTER_NEAREST).astype(np.uint8)


def _fit(panel: Bytes, width: int, height: int) -> Bytes:
    smaller = panel.shape[0] > height
    return cv2.resize(panel, (width, height), interpolation=cv2.INTER_AREA if smaller else cv2.INTER_LINEAR).astype(
        np.uint8
    )


def _write(sheet: Bytes, text: str, x: int, y: int) -> None:
    cv2.putText(sheet, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, INK, 1, cv2.LINE_AA)
