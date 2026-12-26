"""Cutting works on the part of a frame around the subject. The result must be what the whole frame gives."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pytest
import synth

from chroma_dilate import matte
from chroma_dilate.matte import Options, cut_all
from chroma_dilate.screen import Bytes

Cut = Callable[..., list[Bytes]]

HEIGHT, WIDTH = 150, 210


def _frame(at: tuple[int, int], noise: float = 0.0, seed: int = 0) -> Bytes:
    """A small flower at ``at`` on a larger magenta screen, hanging over the picture's edge where it must."""
    whole = synth.flower(turn=0.1 + 0.02 * seed).over(synth.MAGENTA)
    size = 64
    step = whole.shape[0] // size
    sprite = whole[::step, ::step][:size, :size]
    canvas = np.empty((HEIGHT + 160, WIDTH + 160, 3), np.uint8)
    canvas[:] = whole[0, 0]
    y, x = at[0] + 80, at[1] + 80
    canvas[y : y + sprite.shape[0], x : x + sprite.shape[1]] = sprite
    frame = canvas[80 : 80 + HEIGHT, 80 : 80 + WIDTH]
    if noise:
        wobble = np.random.default_rng(seed).normal(0, noise, frame.shape)
        frame = np.clip(frame + wobble, 0, 255).round().astype(np.uint8)
    return frame.copy()


PLACES = {
    "middle": (40, 70),
    "top left": (0, 0),
    "off the left": (50, -30),
    "off the bottom": (110, 90),
    "corner": (118, 178),
}
WAYS = {
    "default": Options(),
    "no bleed": Options(bleed=0),
    "one pixel": Options(bleed=1),
    "wide bleed": Options(bleed=40),
    "fill all": Options(bleed=None),
    "despill all of it": Options(despill_depth=None),
    "no despill": Options(despill=0),
    "half": Options(half=True),
}


@pytest.fixture
def whole_frame(monkeypatch: pytest.MonkeyPatch) -> Cut:
    """Cut the slow way: every step over the whole picture."""

    def run(frames: list[Bytes], options: Options, **how: bool) -> list[Bytes]:
        with monkeypatch.context() as m:
            m.setattr(matte, "_window", lambda mask, margin: (slice(None), slice(None)))
            return list(cut_all(frames, options, **how))

    return run


@pytest.mark.parametrize("place", PLACES)
@pytest.mark.parametrize("way", WAYS)
@pytest.mark.parametrize("noise", [0.0, 6.0])
def test_a_small_subject_is_cut_as_the_whole_frame_is(whole_frame: Cut, place: str, way: str, noise: float) -> None:
    frames = [_frame(PLACES[place], noise=noise)]
    for fast, slow in zip(cut_all(frames, WAYS[way]), whole_frame(frames, WAYS[way]), strict=True):
        assert fast[..., 3].any()
        np.testing.assert_array_equal(fast, slow)


def test_the_last_column_is_rounded_as_the_whole_frame_rounds_it(whole_frame: Cut) -> None:
    # OpenCV's blur works on several columns at once and rounds what is left over at a row's end differently.
    frame = np.zeros((120, 1920, 3), np.uint8)
    frame[..., 1] = 255
    frame[4:116, 1814:1917] = np.random.default_rng(31).integers(60, 120, (112, 103, 3))
    np.testing.assert_array_equal(next(cut_all([frame])), whole_frame([frame], Options())[0])


def test_a_part_only_its_neighbours_show_is_still_painted(whole_frame: Cut) -> None:
    # `steady` can make a pixel visible that this frame alone has as bare screen, far from its own subject.
    here, away = _frame((10, 10)), _frame((80, 130), seed=1)
    frames = [away, here, away, here]
    fast = list(cut_all(frames, Options(), steady=True, loop=True))
    for a, b in zip(fast, whole_frame(frames, Options(), steady=True, loop=True), strict=True):
        np.testing.assert_array_equal(a, b)
    assert fast[1][90:140, 140:190, 3].any()


def test_an_empty_screen_gives_an_empty_cut() -> None:
    empty = np.empty((HEIGHT, WIDTH, 3), np.uint8)
    empty[:] = synth.flower(turn=0.1).over(synth.MAGENTA)[0, 0]
    assert not next(cut_all([empty])).any()
