"""Numbers for what the eye sees as a dirty edge: what filtering does, what is left of the screen, what flickers."""

from __future__ import annotations

from collections.abc import Sequence

import cv2
import numpy as np

from .matte import middle, neighbours
from .screen import Bytes, Floats, Screen, floats


def edge_error_map(rgba: Bytes) -> Floats:
    """How wrong each point of the edge is once a graphics card has filtered it, in levels out of 255.

    A sprite drawn between pixels, scaled or rotated is sampled between its texels. Colour and alpha are
    averaged separately, so whatever colour lies under a transparent texel ends up in the edge. This samples
    the sprite half a texel off and compares it with the right answer, in which colour is averaged by how much
    of it there is.
    """
    x = floats(rgba)
    colour, alpha = x[..., :3], x[..., 3]
    drawn = _between(colour) * _between(alpha)[..., None]
    right = _between(colour * alpha[..., None])
    return np.asarray(np.abs(drawn - right).max(axis=2) * 255, dtype=np.float32)


def edge_error(rgba: Bytes) -> float:
    """The mean of :func:`edge_error_map` along the edge.

    A clean cut scores under 1. The same cut with black under it scores about 10, with single pixels near 60.
    """
    alpha = _between(rgba[..., 3].astype(np.float32))
    edge = (alpha > 0) & (alpha < 255)
    return float(edge_error_map(rgba)[edge].mean()) if edge.any() else 0.0


def tint(rgba: Bytes, screen: Screen) -> float:
    """How much of the screen's hue is left in the subject's edge, in levels out of 255."""
    x = floats(rgba)
    visible = x[..., 3] > 0
    inside = (
        cv2.erode((x[..., 3] >= 0.98).astype(np.uint8), np.ones((5, 5), np.uint8), borderType=cv2.BORDER_REPLICATE) > 0
    )
    edge = visible & ~inside
    weight = x[..., 3][edge]
    if not edge.any() or weight.sum() == 0:
        return 0.0
    return float((np.maximum(screen.excess(x[..., :3])[edge], 0) * weight).sum() / weight.sum() * 255)


def flicker_map(before: Bytes, frame: Bytes, after: Bytes) -> Floats:
    """Where a frame's alpha disagrees with the frames on both sides of it, from 0 to 1.

    An edge that moves passes through, so it is between its neighbours and scores nothing. A hole or a speck
    that comes and goes in one frame scores in full. So does a part that is thinner than it is fast.
    """
    a, b, c = (floats(f[..., 3]) for f in (before, frame, after))
    return np.asarray(np.abs(b - middle(a, b, c)), dtype=np.float32)


def flicker(frames: Sequence[Bytes], *, loop: bool = False) -> list[float | None]:
    """For each frame, how much of the subject came or went for that frame only, in per cent of its area.

    ``None`` for a frame without a neighbour on both sides.
    """
    out: list[float | None] = []
    for i, frame in enumerate(frames):
        around = neighbours(i, len(frames), loop)
        if around is None:
            out.append(None)
            continue
        popped = flicker_map(frames[around[0]], frame, frames[around[1]])
        area = max(1.0, float(floats(frame[..., 3]).sum()))
        out.append(float(popped.sum()) / area * 100)
    return out


def _between(x: Floats) -> Floats:
    """The picture sampled at the corners between its texels: the mean of each two by two."""
    return np.asarray(cv2.blur(x, (2, 2), borderType=cv2.BORDER_REPLICATE), dtype=np.float32)
