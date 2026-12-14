from __future__ import annotations

import numpy as np
import pytest
import synth

from chroma_dilate import dilate_rgb, edge_error


def already_cut(background: float = 0.0) -> synth.Bytes:
    """A correct cut as most tools save it: nothing under the clear pixels but black."""
    sprite = synth.flower()
    colour = np.where(sprite.alpha[..., None] > 0, sprite.colour, background)
    return np.dstack([synth.to_bytes(colour.astype(np.float32)), synth.to_bytes(sprite.alpha)])


def test_no_visible_pixel_is_changed() -> None:
    before = already_cut()
    after = dilate_rgb(before)
    seen = before[..., 3] > 0
    assert (after[seen] == before[seen]).all()
    assert (after[..., 3] == before[..., 3]).all()


def test_a_black_fringe_goes_away() -> None:
    before = already_cut()
    assert edge_error(before) > 8
    assert edge_error(dilate_rgb(before)) < 0.5


def test_every_pixel_can_be_filled() -> None:
    out = dilate_rgb(already_cut(), None)
    assert (out[..., :3].max(axis=2) > 0).all()


def test_a_dark_soft_edge_is_repainted_only_when_asked() -> None:
    sprite = synth.flower(petal=synth.CREAM)
    # Premultiplied colour read as straight: each soft pixel is as dark as it is clear.
    dark = np.dstack([synth.to_bytes(sprite.colour * sprite.alpha[..., None]), synth.to_bytes(sprite.alpha)])
    soft = (dark[..., 3] > 20) & (dark[..., 3] < 230)
    plain, repainted = dilate_rgb(dark), dilate_rgb(dark, repaint_edge=True)
    assert (plain[soft] == dark[soft]).all()
    truth = synth.to_bytes(sprite.colour)
    assert (
        np.abs(repainted[..., :3][soft].astype(int) - truth[soft]).mean()
        < 0.35 * np.abs(dark[..., :3][soft].astype(int) - truth[soft]).mean()
    )


def test_a_glow_with_no_solid_part_is_still_carried_outwards() -> None:
    glow = np.zeros((40, 40, 4), np.uint8)
    glow[15:25, 15:25] = (255, 200, 90, 80)
    out = dilate_rgb(glow, 4, repaint_edge=True)
    assert (out[12, 20, :3] == (255, 200, 90)).all()
    assert out[5, 20].max() == 0


def test_an_empty_picture_stays_empty() -> None:
    empty = np.zeros((16, 16, 4), np.uint8)
    assert (dilate_rgb(empty) == empty).all()


def test_what_it_cannot_take_is_refused() -> None:
    with pytest.raises(ValueError, match="RGBA"):
        dilate_rgb(np.zeros((8, 8, 3), np.uint8))
    with pytest.raises(ValueError, match="negative"):
        dilate_rgb(np.zeros((8, 8, 4), np.uint8), -1)
