"""Synthetic sprites with a known answer: their own colour, their true alpha, and the same frame over a flat screen."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
import numpy.typing as npt

Floats = npt.NDArray[np.float32]
Bytes = npt.NDArray[np.uint8]
Colour = tuple[float, float, float]

GREEN: Colour = (0.0, 1.0, 0.0)
MAGENTA: Colour = (1.0, 0.0, 1.0)
BLUE: Colour = (0.0, 0.0, 1.0)

RED: Colour = (0.78, 0.16, 0.12)
CREAM: Colour = (0.95, 0.91, 0.82)
INK: Colour = (0.11, 0.09, 0.08)
GOLD: Colour = (0.86, 0.62, 0.18)
TEAL: Colour = (0.12, 0.40, 0.42)

#: Shapes are drawn this many times larger and averaged down, so their edges have true fractional coverage.
OVER = 8


@dataclass(frozen=True)
class Sprite:
    """Straight colour (0 to 1), coverage (0 to 1) and nothing else."""

    colour: Floats
    alpha: Floats

    def over(self, screen: Colour | Floats) -> Bytes:
        """The sprite composited on a flat colour or a picture, as an 8-bit frame."""
        back = np.broadcast_to(np.asarray(screen, dtype=np.float32), self.colour.shape)
        a = self.alpha[..., None]
        return to_bytes(self.colour * a + back * (1 - a))


def to_bytes(x: Floats) -> Bytes:
    return np.round(np.clip(x, 0, 1) * 255).astype(np.uint8)


def _down(x: Floats) -> Floats:
    h, w = x.shape[0] // OVER, x.shape[1] // OVER
    return np.asarray(cv2.resize(x, (w, h), interpolation=cv2.INTER_AREA), dtype=np.float32)


def flower(size: int = 192, turn: float = 0.0, petal: Colour = RED, outline: float = 0.0, shift: float = 0.0) -> Sprite:
    """Five petals, a cream heart and two thin stamens. ``outline`` is the width of an ink line around it, in pixels."""
    n = size * OVER
    canvas = np.zeros((n, n, 3), np.float32)
    cover = np.zeros((n, n), np.float32)
    middle = (n * (0.5 + shift / size), n * 0.5)

    def shape(px: npt.NDArray[np.float64], py: npt.NDArray[np.float64], colour: Colour) -> None:
        pts = np.round(np.stack([px, py], 1) * 16).astype(np.int32)
        if outline:
            cv2.polylines(canvas, [pts], True, INK, round(outline * 2 * OVER), cv2.LINE_8, 4)
            cv2.polylines(cover, [pts], True, 1.0, round(outline * 2 * OVER), cv2.LINE_8, 4)
        cv2.fillPoly(canvas, [pts], colour, cv2.LINE_8, 4)
        cv2.fillPoly(cover, [pts], 1.0, cv2.LINE_8, 4)

    t = np.linspace(0, 2 * np.pi, 180, endpoint=False)
    for k in range(5):
        a = turn + k * 2 * np.pi / 5
        along, across = n * (0.23 + 0.16 * np.cos(t)), n * 0.105 * np.sin(t)
        x = middle[0] + along * np.cos(a) - across * np.sin(a)
        y = middle[1] + along * np.sin(a) + across * np.cos(a)
        shade = 1.0 - 0.10 * k / 4
        shape(x, y, (petal[0] * shade, petal[1] * shade, petal[2] * shade))
    shape(middle[0] + n * 0.085 * np.cos(t), middle[1] + n * 0.085 * np.sin(t), CREAM)
    for lean in (0.35, 1.6):
        way = (np.cos(turn + lean), np.sin(turn + lean))
        start = (round(middle[0] + n * 0.08 * way[0]), round(middle[1] + n * 0.08 * way[1]))
        end = (round(middle[0] + n * 0.46 * way[0]), round(middle[1] + n * 0.46 * way[1]))
        cv2.line(canvas, start, end, GOLD, round(2.4 * OVER))
        cv2.line(cover, start, end, 1.0, round(2.4 * OVER))
    alpha = _down(cover)
    weighted = _down(canvas * cover[..., None])
    own = np.where(alpha[..., None] > 0, weighted / np.maximum(alpha[..., None], 1e-6), 0)
    return Sprite(own.astype(np.float32), alpha)


def filmed(frame: Bytes, noise: float = 1.5, seed: int = 7) -> Bytes:
    """What a video codec does to a frame: colour kept at half size (4:2:0), and a little noise."""
    ycc = cv2.cvtColor(frame, cv2.COLOR_RGB2YCrCb)
    h, w = frame.shape[:2]
    for c in (1, 2):
        half = cv2.resize(ycc[..., c], (w // 2, h // 2), interpolation=cv2.INTER_AREA)
        ycc[..., c] = cv2.resize(half, (w, h), interpolation=cv2.INTER_LINEAR)
    out = np.asarray(cv2.cvtColor(ycc, cv2.COLOR_YCrCb2RGB), dtype=np.float32)
    grain = np.random.default_rng(seed).normal(0, noise, out.shape).astype(np.float32)
    return np.asarray(np.round(np.clip(out + grain, 0, 255)), dtype=np.uint8)
