"""Carry colour outwards, under the pixels that are partly or wholly transparent."""

from __future__ import annotations

import cv2
import numpy as np
import numpy.typing as npt

from .screen import Bytes, Floats, floats

Mask = npt.NDArray[np.bool_]


def spread(rgb: Floats, source: Mask, radius: float | None = None) -> tuple[Floats, Floats]:
    """Give every pixel within ``radius`` of ``source`` the colour of the source pixel nearest to it.

    Returns the filled picture and each pixel's distance to the source. Source pixels are never changed. Past
    ``radius`` the picture is left as it was; ``None`` fills all of it.
    """
    if not source.any():
        return rgb.copy(), np.full(source.shape, np.inf, dtype=np.float32)
    # OpenCV measures the distance to the nearest zero, and says which zero that was.
    distance, labels = cv2.distanceTransformWithLabels(
        (~source).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_5, labelType=cv2.DIST_LABEL_PIXEL
    )
    label = np.asarray(labels, dtype=np.int32)  # it already is; OpenCV's type hints do not say so
    colour_of = np.zeros((int(label.max()) + 1, 3), dtype=np.float32)
    colour_of[label[source]] = rgb[source]
    reached = ~source if radius is None else ~source & (distance <= radius)
    out = rgb.copy()
    out[reached] = colour_of[label[reached]]
    # A single nearest pixel leaves streaks, and carries that pixel's noise with it. A small blur over the
    # filled part only, weighted so nothing unfilled leaks in, settles both.
    filled = (source | reached).astype(np.float32)
    weight = cv2.GaussianBlur(filled, (5, 5), 0)
    smooth = cv2.GaussianBlur(out * filled[..., None], (5, 5), 0)
    out[reached] = smooth[reached] / weight[reached, None]
    return out, np.asarray(distance, dtype=np.float32)


def dilate_rgb(rgba: Bytes, radius: int | None = 8, *, repaint_edge: bool = False) -> Bytes:
    """Fill the colour under an already cut sprite's transparent pixels, ``radius`` pixels out from its edge.

    Alpha is returned as it came, and so is the colour of every visible pixel. With ``repaint_edge`` the
    partly transparent pixels take the colour of the solid ones behind them too, for a cut whose soft edge
    is already dark or tinted. ``radius=None`` fills the whole picture.
    """
    if rgba.ndim != 3 or rgba.shape[2] != 4 or rgba.dtype != np.uint8:
        raise ValueError("dilate_rgb takes an 8-bit RGBA picture, height x width x 4")
    if radius is not None and radius < 0:
        raise ValueError("radius cannot be negative")
    alpha = rgba[..., 3]
    visible = alpha > 0
    solid = alpha >= 250
    source = solid if repaint_edge and solid.any() else visible
    reach = None if radius is None else _reach(visible, source, radius)
    filled, _ = spread(floats(rgba[..., :3]), source, reach)
    out = rgba.copy()
    out[..., :3] = np.round(np.clip(filled, 0, 1) * 255).astype(np.uint8)
    return out


def _reach(visible: Mask, source: Mask, radius: int) -> float:
    """``radius`` counts from the visible edge, so add however far the source lies behind it."""
    behind = visible & ~source
    if not behind.any():
        return float(radius)
    distance = cv2.distanceTransform((~source).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_5)
    return float(radius) + float(distance[behind].max())
