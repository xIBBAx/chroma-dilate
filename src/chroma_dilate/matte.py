"""Cut a subject from a flat screen: its alpha, and colour that is clean under the soft edge."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from dataclasses import dataclass

import cv2
import numpy as np

from .dilate import Mask, spread
from .screen import Bytes, Floats, Screen, find_screen, floats

#: A pixel with less of the screen in it than this is taken as solid, and one with more than CLEAR as bare screen.
SOLID, CLEAR = 0.10, 0.90
#: How far from solid paint an edge pixel may lie and still take its colour, in pixels.
REACH = 6.0
#: How far a pixel may lie from the line between screen and paint and still be a mix of the two.
OFF_LINE = 0.10
#: Bare screen kept around the part that is worked on, so the 5 x 5 blur in ``spread`` never reaches past it.
MARGIN = 3


@dataclass(frozen=True)
class Options:
    """How to cut. The defaults suit a clean render or a generated frame on a flat screen."""

    #: The screen's colour; read from the picture's border when not given.
    screen: Screen | None = None
    #: How far colour is carried out past the edge, in pixels; ``None`` fills the whole picture.
    bleed: int | None = 8
    #: How much of the screen's tint is taken out of the subject, from 0 to 1.
    despill: float = 1.0
    #: How far inside the edge the tint is taken out, in pixels; ``None`` goes over the whole subject.
    despill_depth: int | None = 8
    #: Halve the frame before cutting. For 4:2:0 video (H.264 and most others), which keeps colour at half the
    #: size of brightness: at half size the two agree, and the edge can be read.
    half: bool = False

    def __post_init__(self) -> None:
        if self.bleed is not None and self.bleed < 0:
            raise ValueError("bleed cannot be negative")
        if not 0 <= self.despill <= 1:
            raise ValueError("despill goes from 0 to 1")
        if self.despill_depth is not None and self.despill_depth < 0:
            raise ValueError("despill depth cannot be negative")


def cut(rgb: Bytes, options: Options | None = None) -> Bytes:
    """Key an 8-bit RGB frame and return it as straight (not premultiplied) 8-bit RGBA."""
    return next(cut_all([rgb], options))


def cut_all(
    frames: Sequence[Bytes], options: Options | None = None, *, steady: bool = False, loop: bool = False
) -> Iterator[Bytes]:
    """Cut consecutive frames, one at a time.

    ``steady`` gives each pixel's alpha the middle value of its own and its two neighbours in time, which
    removes a hole or a speck that is there for a single frame. It also removes a part that truly is in a place
    for a single frame, so keep it for slow subjects. ``loop`` makes the first and last frames neighbours.
    """
    options = options or Options()
    keyed: dict[int, tuple[Floats, Screen, Floats, Mask]] = {}

    def key(i: int) -> tuple[Floats, Screen, Floats, Mask]:
        if i not in keyed:
            picture = _picture(frames[i])
            if options.half:
                h, w = picture.shape[:2]
                picture = np.asarray(
                    cv2.resize(picture, (w // 2, h // 2), interpolation=cv2.INTER_AREA), dtype=np.float32
                )
            screen = options.screen or find_screen(picture)
            keyed[i] = (picture, screen, *matte(picture, screen))
        return keyed[i]

    for i in range(len(frames)):
        picture, screen, alpha, pure = key(i)
        if steady and (around := neighbours(i, len(frames), loop)):
            alpha = middle(key(around[0])[2], alpha, key(around[1])[2])
        yield paint(picture, alpha, pure, screen, options)
        # Only the frames still to be looked at again are kept.
        for old in [k for k in keyed if k < i and not (loop and k == 0)]:
            del keyed[old]


def neighbours(i: int, count: int, loop: bool) -> tuple[int, int] | None:
    """The frames before and after ``i``; ``None`` at either end of a sequence that does not loop, or a short one."""
    if count < 3 or (not loop and i in (0, count - 1)):
        return None
    return (i - 1) % count, (i + 1) % count


def middle(a: Floats, b: Floats, c: Floats) -> Floats:
    """The middle of three values, pixel by pixel."""
    return np.maximum(np.minimum(a, b), np.minimum(np.maximum(a, b), c))


def matte(picture: Floats, screen: Screen) -> tuple[Floats, Mask]:
    """How much of each pixel is the subject, from 0 to 1, and which pixels are pure paint with no screen in them.

    The screen's hue says which pixels are surely subject and which surely screen. Between the two, a pixel is
    a mix of the screen and the paint next to it, and both of those are known: the paint is carried out from the
    nearest solid pixel, and alpha is how far along the line from screen to paint the pixel lies. Reading alpha
    off the hue alone makes red, orange and yellow edges too solid against green.
    """
    share = np.clip(screen.excess(picture) / screen.strength, 0, 1)
    # Everything outside the subject is bare screen: alpha 0, and no paint. Only the part around it is worked out.
    alpha, core = np.zeros(share.shape, dtype=np.float32), np.zeros(share.shape, dtype=np.bool_)
    subject = share < CLEAR
    if subject.any():
        part = _window(subject, MARGIN)
        alpha[part], core[part] = _matte(picture[part], share[part], screen)
    return alpha, core


def _matte(picture: Floats, share: Floats, screen: Screen) -> tuple[Floats, Mask]:
    solid = share <= SOLID
    core = _shrink(solid)
    alpha = np.where(solid, 1, 0).astype(np.float32)
    # The outermost solid pixels have a little screen in them too, so they are measured with the edge.
    mixed = (share < CLEAR) & ~core
    if not mixed.any():
        return alpha, core
    backing = np.asarray(screen.rgb, dtype=np.float32)
    here, hue = picture[mixed] - backing, 1 - share[mixed]
    for last in (False, True):
        paint_there, distance = spread(picture, core, REACH)
        toward = paint_there[mixed] - backing
        along = np.clip(
            np.einsum("ij,ij->i", here, toward) / np.maximum(np.einsum("ij,ij->i", toward, toward), 1e-6), 0, 1
        )
        off = np.linalg.norm(here - along[:, None] * toward, axis=1)
        # A pixel far off the line is not that paint at all: an ink line around a red petal, say, or a hair too
        # thin to have a solid middle. Its hue is all there is to go by.
        unlike = (off > OFF_LINE) | (distance[mixed] > REACH)
        alpha[mixed] = np.where(unlike, hue, along)
        # Where such a pixel shows no screen at all it is solid paint itself, so it counts as paint for its
        # neighbours, and they are measured once more.
        thin = np.zeros_like(core)
        thin[mixed] = unlike & (hue >= 0.98)
        if last or not thin.any():
            break
        core |= thin
    return alpha, core


def paint(picture: Floats, alpha: Floats, pure: Mask, screen: Screen, options: Options) -> Bytes:
    """The subject's own colour under every pixel of its alpha, and ``bleed`` pixels past it."""
    if options.bleed is None:
        return _paint(picture, alpha, pure, screen, options)
    # Nothing is painted further out than this, so the rest of the picture stays clear and black.
    out = np.zeros((*alpha.shape, 4), dtype=np.uint8)
    visible = alpha > 0
    if visible.any():
        part = _window(visible, options.bleed + MARGIN)
        out[part] = _paint(picture[part], alpha[part], pure[part], screen, options)
    return out


def _paint(picture: Floats, alpha: Floats, pure: Mask, screen: Screen, options: Options) -> Bytes:
    visible = alpha > 0
    pure = pure & (alpha >= 0.98)
    clean = _despill(picture, alpha, screen, options)
    behind, distance = spread(clean, pure, REACH)
    # Near the solid side an edge pixel's own colour can be worked out from the mix, and keeps its detail. Near
    # the clear side that is mostly noise, so the solid paint behind it is used instead.
    backing = np.asarray(screen.rgb, dtype=np.float32)
    edge = visible & ~pure
    own = clean.copy()
    a = alpha[edge, None]
    own[edge] = np.clip((picture[edge] - (1 - a) * backing) / np.maximum(a, 1e-3), 0, 1)
    if options.despill:
        own[edge] = _limit(own[edge], screen, np.full(len(a), options.despill, dtype=np.float32))
    near = (distance[edge, None] <= REACH).astype(np.float32)
    trust = np.where(near > 0, a * a, 1)
    own[edge] = own[edge] * trust + behind[edge] * (1 - trust)
    if options.bleed == 0:
        own[~visible] = 0
    else:
        own, far = spread(own, visible, options.bleed)
        if options.bleed is not None:
            own[far > options.bleed] = 0
    return np.dstack([_bytes(own), _bytes(alpha)])


def _despill(picture: Floats, alpha: Floats, screen: Screen, options: Options) -> Floats:
    """Take the screen's light off the subject, fully at the edge and easing off towards ``despill_depth``."""
    if options.despill == 0:
        return picture
    strength = np.full(alpha.shape, options.despill, dtype=np.float32)
    if options.despill_depth is not None:
        inside = cv2.distanceTransform((alpha >= 0.98).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_5)
        depth = max(1.0, float(options.despill_depth))
        strength *= np.clip(2 * (1 - inside / depth), 0, 1)
    return _limit(picture, screen, strength)


def _limit(rgb: Floats, screen: Screen, strength: Floats) -> Floats:
    """Bring the screen's channels down to the strongest of the others, by ``strength``."""
    over = np.maximum(screen.excess(rgb), 0) * strength
    out = rgb.copy()
    for c in screen.high:
        out[..., c] -= over
    return out


def _window(mask: Mask, margin: int) -> tuple[slice, slice]:
    """The rows and columns that hold all of ``mask``, and ``margin`` pixels more on each side."""
    rows = np.flatnonzero(mask.any(axis=1))
    top, bottom = int(rows[0]), int(rows[-1]) + 1
    columns = np.flatnonzero(mask[top:bottom].any(axis=0))
    left, right = int(columns[0]), int(columns[-1]) + 1
    # OpenCV takes a row several pixels at a time and rounds the few left over differently. Starting on a multiple of
    # 8 leaves over the same ones as the whole frame does.
    start = max(0, left - margin) // 8 * 8
    return slice(max(0, top - margin), bottom + margin), slice(start, right + margin)


def _shrink(mask: Mask) -> Mask:
    """The mask without its outermost pixels. The picture's own border does not count as an edge."""
    kernel = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
    return cv2.erode(mask.astype(np.uint8), kernel, borderType=cv2.BORDER_REPLICATE) > 0


def _picture(rgb: Bytes) -> Floats:
    if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.uint8:
        raise ValueError("expected an 8-bit RGB picture, height x width x 3")
    return floats(rgb)


def _bytes(x: Floats) -> Bytes:
    return np.round(np.clip(x, 0, 1) * 255).astype(np.uint8)
