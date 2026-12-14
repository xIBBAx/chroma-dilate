"""The flat colour a subject stands in front of, and how much of it is in a pixel."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

Floats = npt.NDArray[np.float32]
Bytes = npt.NDArray[np.uint8]

#: Names the command line takes for a screen. Any other saturated colour is given as ``#rrggbb``.
NAMED: dict[str, str] = {"green": "#00ff00", "magenta": "#ff00ff", "blue": "#0000ff"}


def floats(image: Bytes) -> Floats:
    """An 8-bit picture with its channels from 0 to 1."""
    return np.asarray(image, dtype=np.float32) / np.float32(255)


class NoScreenError(ValueError):
    """The picture has no flat, saturated colour around its border to key on."""


@dataclass(frozen=True)
class Screen:
    """A key colour. ``high`` are the channels it is made of, ``low`` the ones it lacks."""

    rgb: tuple[float, float, float]
    high: tuple[int, ...]
    low: tuple[int, ...]

    @classmethod
    def of(cls, rgb: npt.ArrayLike) -> Screen:
        """A screen of this colour, each channel from 0 to 1."""
        r, g, b = (float(v) for v in np.asarray(rgb, dtype=np.float64).reshape(3))
        colour = (r, g, b)
        order = sorted(range(3), key=lambda c: colour[c])
        low_gap = colour[order[1]] - colour[order[0]]
        high_gap = colour[order[2]] - colour[order[1]]
        # Green, blue and red are one strong channel. Magenta, cyan and yellow are two.
        split = 2 if high_gap >= low_gap else 1
        screen = cls(colour, tuple(sorted(order[split:])), tuple(sorted(order[:split])))
        if screen.strength < 0.25:
            raise NoScreenError(
                f"{_hex(colour)} is too grey to key on; use a saturated colour such as #00ff00 or #ff00ff"
            )
        return screen

    @classmethod
    def parse(cls, text: str) -> Screen:
        """A screen from ``green``, ``magenta``, ``blue`` or ``#rrggbb``."""
        code = NAMED.get(text.lower(), text).lstrip("#")
        if len(code) != 6 or any(c not in "0123456789abcdefABCDEF" for c in code):
            raise ValueError(f"not a colour: {text!r} (use {', '.join(NAMED)} or #rrggbb)")
        return cls.of([int(code[i : i + 2], 16) / 255 for i in (0, 2, 4)])

    @property
    def strength(self) -> float:
        """How far the colour's own channels stand over the others."""
        return min(self.rgb[c] for c in self.high) - max(self.rgb[c] for c in self.low)

    def excess(self, rgb: Floats) -> Floats:
        """How far each pixel leans to the screen's hue: ``strength`` on bare screen, 0 or less on paint without it."""
        high = np.minimum.reduce([rgb[..., c] for c in self.high])
        low = np.maximum.reduce([rgb[..., c] for c in self.low])
        return np.asarray(high - low, dtype=np.float32)

    def __str__(self) -> str:
        return _hex(self.rgb)


def find_screen(rgb: Floats) -> Screen:
    """Read the key colour off the picture's border.

    Generated and filmed screens are rarely exactly ``#00ff00``, and drift from clip to clip, so the colour is
    measured. The subject may touch the border: a quarter of it has to be bare screen.
    """
    height, width = rgb.shape[:2]
    strip = max(2, round(min(height, width) * 0.01))
    border = np.concatenate(
        [
            rgb[:strip].reshape(-1, 3),
            rgb[-strip:].reshape(-1, 3),
            rgb[:, :strip].reshape(-1, 3),
            rgb[:, -strip:].reshape(-1, 3),
        ]
    )
    saturated = border[(border.max(axis=1) - border.min(axis=1)) > 0.35]
    if len(saturated) >= len(border) * 0.25:
        colour = np.median(saturated, axis=0)
        near = saturated[np.abs(saturated - colour).max(axis=1) < 0.12]
        if len(near) >= len(border) * 0.25:
            return Screen.of(np.median(near, axis=0))
    raise NoScreenError("no flat key colour along the border; name it with --key, for example --key '#00ff00'")


def _hex(rgb: tuple[float, float, float]) -> str:
    return "#" + "".join(f"{round(min(1.0, max(0.0, v)) * 255):02x}" for v in rgb)
