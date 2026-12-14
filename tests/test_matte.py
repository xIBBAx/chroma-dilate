from __future__ import annotations

import cv2
import numpy as np
import pytest
import synth

from chroma_dilate import Options, Screen, cut, cut_all, edge_error, tint
from chroma_dilate.screen import floats

SCREENS = {"green": synth.GREEN, "magenta": synth.MAGENTA, "blue": synth.BLUE}
PETALS = {"red": synth.RED, "cream": synth.CREAM, "teal": synth.TEAL}


def by_hue_alone(frame: synth.Bytes, screen: synth.Colour) -> synth.Bytes:
    """The usual first attempt: alpha from the green excess, and the frame's own colour left as it is."""
    key = Screen.of(screen)
    alpha = 1 - np.clip(key.excess(floats(frame)) / key.strength, 0, 1)
    return np.dstack([frame, np.round(alpha * 255).astype(np.uint8)])


def shown_error(rgba: synth.Bytes, truth: synth.Sprite, ground: float) -> float:
    """Mean error along the true edge when drawn on a grey, in levels out of 255."""
    x = floats(rgba)
    drawn = x[..., :3] * x[..., 3:] + ground * (1 - x[..., 3:])
    right = truth.colour * truth.alpha[..., None] + ground * (1 - truth.alpha[..., None])
    edge = (truth.alpha > 0) & (truth.alpha < 1)
    return float(np.abs(drawn - right).max(axis=2)[edge].mean() * 255)


@pytest.mark.parametrize("screen", SCREENS)
@pytest.mark.parametrize("petal", PETALS)
def test_alpha_and_colour_come_back_from_a_clean_frame(screen: str, petal: str) -> None:
    truth = synth.flower(petal=PETALS[petal])
    frame = truth.over(SCREENS[screen])
    out = cut(frame)
    edge = (truth.alpha > 0) & (truth.alpha < 1)
    assert np.abs(out[..., 3] / 255 - truth.alpha)[edge].mean() < 0.015
    for ground in (0.05, 0.95):
        mine = shown_error(out, truth, ground)
        assert mine < 6
        assert mine < shown_error(by_hue_alone(frame, SCREENS[screen]), truth, ground) / 4


@pytest.mark.parametrize("screen", SCREENS)
def test_an_ink_line_keeps_its_own_colour_and_not_the_petals(screen: str) -> None:
    truth = synth.flower(outline=2.0)
    frame = truth.over(SCREENS[screen])
    out = cut(frame)
    for ground in (0.05, 0.95):
        mine = shown_error(out, truth, ground)
        assert mine < 5
        assert mine < shown_error(by_hue_alone(frame, SCREENS[screen]), truth, ground) / 7
    # Where the line fully covers a pixel it is as dark as it was drawn.
    line = (truth.alpha == 1) & (np.abs(truth.colour - np.array(synth.INK, np.float32)).max(axis=2) < 0.01)
    assert line.sum() > 200
    assert np.abs(out[..., :3][line] / 255.0 - synth.INK).mean() < 0.02


def test_the_soft_edge_of_an_ink_line_is_ink() -> None:
    truth = synth.flower(outline=1.5)
    out = cut(truth.over(synth.GREEN))
    soft = (
        (truth.alpha > 0.05)
        & (truth.alpha < 0.95)
        & (np.abs(truth.colour - np.array(synth.INK, np.float32)).max(axis=2) < 0.05)
    )
    assert soft.sum() > 200
    # Ink leans 8 levels to red and the petals behind it 168. None of the petals may show outside the line.
    assert (out[..., 0][soft].astype(int) - out[..., 2][soft]).mean() < 25


def test_bare_screen_is_clear_and_the_inside_is_solid() -> None:
    truth = synth.flower()
    out = cut(truth.over(synth.GREEN))
    assert (out[..., 3][truth.alpha == 0] == 0).mean() > 0.999
    inside = cv2.erode((truth.alpha == 1).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    assert (out[..., 3][inside] == 255).all()


@pytest.mark.parametrize("bleed", [1, 8, 20])
def test_colour_is_carried_exactly_as_far_as_asked(bleed: int) -> None:
    frame = synth.flower().over(synth.GREEN)
    out = cut(frame, Options(bleed=bleed))
    clear = (out[..., 3] == 0).astype(np.uint8)
    away = cv2.distanceTransform(clear, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    painted = out[..., :3].max(axis=2) > 0
    assert painted[(away > 0) & (away <= bleed - 0.5)].all()
    assert not painted[away > bleed + 1].any()


def test_no_bleed_leaves_nothing_under_clear_pixels_and_all_fills_the_picture() -> None:
    frame = synth.flower().over(synth.GREEN)
    none, full = cut(frame, Options(bleed=0)), cut(frame, Options(bleed=None))
    assert none[..., :3][none[..., 3] == 0].max() == 0
    assert (full[..., :3].max(axis=2) > 0).all()
    assert (none[..., 3] == full[..., 3]).all()


def test_the_bleed_is_what_keeps_a_filtered_edge_clean() -> None:
    frame = synth.flower().over(synth.GREEN)
    assert edge_error(cut(frame, Options(bleed=0))) > 8 * edge_error(cut(frame))
    assert edge_error(cut(frame)) < 2


def test_each_mip_level_needs_twice_the_bleed() -> None:
    frame = synth.flower(512, petal=synth.CREAM).over(synth.GREEN)

    def at_mip(bleed: int, level: int) -> float:
        """The edge error once the sprite has been averaged down, colour and alpha apart, as a mip chain is made."""
        x, size = floats(cut(frame, Options(bleed=bleed))), 512 >> level
        colour, alpha, right = (
            cv2.blur(cv2.resize(part, (size, size), interpolation=cv2.INTER_AREA), (2, 2))
            for part in (x[..., :3], x[..., 3], x[..., :3] * x[..., 3:])
        )
        edge = (alpha > 0.001) & (alpha < 0.999)
        return float(np.abs(colour * alpha[..., None] - right).max(axis=2)[edge].mean() * 255)

    for level in (1, 2, 3):
        enough = 2 ** (level + 1)
        assert at_mip(enough, level) < 1
        assert at_mip(enough // 2, level) > 2
        assert at_mip(1, level) > 8


def test_the_screens_light_is_taken_off_the_edge_only_as_deep_as_asked() -> None:
    truth = synth.flower(petal=synth.CREAM)
    lit = truth.colour + np.array((0, 0.06, 0), np.float32) * (truth.alpha[..., None] > 0)  # green light on cream
    frame = synth.Sprite(np.clip(lit, 0, 1), truth.alpha).over(synth.GREEN)
    green = Screen.of(synth.GREEN)
    kept, gone = cut(frame, Options(despill=0)), cut(frame, Options(despill_depth=None))
    inside = cv2.distanceTransform((truth.alpha == 1).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE) > 12

    def lean(rgba: synth.Bytes) -> float:
        return float(np.maximum(green.excess(floats(rgba[..., :3])), 0)[inside].mean())

    assert inside.sum() > 100
    assert lean(gone) < 0.002
    assert lean(cut(frame)) == pytest.approx(lean(kept))  # eight pixels in, the middle is left alone
    assert tint(cut(frame), green) < tint(kept, green) / 3


def test_video_is_cut_better_at_half_size() -> None:
    for petal in PETALS.values():
        truth = synth.flower(384, petal=petal)
        frame = synth.filmed(truth.over(synth.GREEN))

        def error(out: synth.Bytes, size: int, alpha: synth.Floats = truth.alpha) -> float:
            right = cv2.resize(alpha, (size, size), interpolation=cv2.INTER_AREA)
            edge = (right > 0) & (right < 1)
            return float(np.abs(out[..., 3] / 255 - right)[edge].mean())

        half = cut(frame, Options(half=True))
        assert half.shape == (192, 192, 4)
        assert error(half, 192) < error(cut(frame), 384) * 0.6


def test_steady_removes_what_is_there_for_one_frame_and_nothing_else() -> None:
    frames = [synth.flower(turn=0.01 * i).over(synth.GREEN) for i in range(5)]
    plain = list(cut_all(frames))
    frames[2][92:100, 92:100] = (0, 255, 0)  # a hole in one frame
    broken = list(cut_all(frames))
    mended = list(cut_all(frames, steady=True))
    assert broken[2][96, 96, 3] == 0
    assert mended[2][96, 96, 3] == 255
    off = np.abs(mended[2][..., 3].astype(int) - plain[2][..., 3].astype(int))
    assert off.mean() < 0.15
    # The ends have one neighbour each, so they are left as they are, unless the sequence loops.
    assert (mended[0] == broken[0]).all()
    assert (mended[4] == broken[4]).all()


def test_a_looping_sequence_is_steadied_across_its_seam() -> None:
    frames = [synth.flower().over(synth.GREEN) for _ in range(4)]
    frames[0][92:100, 92:100] = (0, 255, 0)
    assert next(cut_all(frames, steady=True))[96, 96, 3] == 0
    assert next(cut_all(frames, steady=True, loop=True))[96, 96, 3] == 255


def test_an_empty_frame_and_a_full_one_pass_through() -> None:
    bare = np.full((40, 40, 3), (0, 255, 0), np.uint8)
    assert cut(bare).max() == 0
    full = np.full((40, 40, 3), (200, 40, 30), np.uint8)
    out = cut(full, Options(screen=Screen.parse("green")))
    assert (out[..., 3] == 255).all()
    assert (out[..., :3] == full).all()


@pytest.mark.parametrize("bad", [{"bleed": -1}, {"despill": 1.5}, {"despill": -0.1}, {"despill_depth": -2}])
def test_impossible_options_are_refused(bad: dict[str, float]) -> None:
    with pytest.raises(ValueError, match=r"negative|from 0 to 1"):
        Options(**bad)  # type: ignore[arg-type]


def test_only_eight_bit_rgb_is_taken() -> None:
    for wrong in (np.zeros((8, 8, 4), np.uint8), np.zeros((8, 8, 3), np.float32), np.zeros((8, 8), np.uint8)):
        with pytest.raises(ValueError, match="8-bit RGB"):
            cut(wrong)  # type: ignore[arg-type]
