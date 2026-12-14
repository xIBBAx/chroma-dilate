from __future__ import annotations

import numpy as np
import pytest
import synth

from chroma_dilate import Screen, cut_all, edge_error, flicker, qa_sheet, tint
from chroma_dilate.sheet import CELL, COLUMNS, GAP, HEAD, POPPED, SIDE


def frames(count: int = 6, hole_in: int | None = None) -> list[synth.Bytes]:
    out = [synth.flower(turn=0.02 * i).over(synth.GREEN) for i in range(count)]
    if hole_in is not None:
        out[hole_in][90:102, 90:102] = (0, 255, 0)
    return out


def popped_column(sheet: synth.Bytes) -> np.ndarray[tuple[int, ...], np.dtype[np.bool_]]:
    """Where the sheet's fifth column is marked red."""
    width = (sheet.shape[1] - SIDE - 6 * GAP - CELL) // 5
    left = SIDE + 4 * (width + GAP)
    return np.asarray(np.abs(sheet[:, left : left + width].astype(int) - POPPED).max(axis=2) < 12)


def test_a_moving_edge_is_not_flicker_and_a_hole_for_one_frame_is() -> None:
    calm = flicker(list(cut_all(frames())))
    torn = flicker(list(cut_all(frames(hole_in=3))))
    assert calm[0] is None
    assert calm[-1] is None
    middle = [x for x in calm if x is not None]
    assert len(middle) == 4
    assert max(middle) < 0.4
    assert torn[3] is not None
    assert torn[3] > 4 * max(middle)


def test_a_loop_has_no_ends() -> None:
    assert None not in flicker(list(cut_all(frames())), loop=True)
    assert flicker(list(cut_all(frames(2))), loop=True) == [None, None]


def test_edge_error_is_nothing_on_a_flat_sprite_and_large_over_black() -> None:
    sprite = synth.flower()
    alpha = synth.to_bytes(sprite.alpha)
    flat = np.dstack([np.full((*alpha.shape, 3), 180, np.uint8), alpha])
    assert edge_error(flat) == pytest.approx(0, abs=0.01)
    grey = np.where(alpha > 0, 180, 0).astype(np.uint8)
    assert edge_error(np.dstack([grey, grey, grey, alpha])) > 5
    assert edge_error(np.zeros((8, 8, 4), np.uint8)) == 0


def test_tint_sees_the_screen_left_in_an_edge() -> None:
    sprite = synth.flower(petal=synth.CREAM)
    green = Screen.parse("green")
    frame = sprite.over(synth.GREEN)
    assert tint(np.dstack([frame, synth.to_bytes(sprite.alpha)]), green) > 10
    assert tint(np.dstack([synth.to_bytes(sprite.colour), synth.to_bytes(sprite.alpha)]), green) < 2
    assert tint(np.zeros((8, 8, 4), np.uint8), green) == 0


def test_the_sheet_has_a_row_for_each_frame_and_marks_the_one_that_flickers() -> None:
    source = frames(hole_in=3)
    cuts = list(cut_all(source))
    sheet = qa_sheet(source, cuts)
    assert sheet.shape[0] == HEAD + 6 * (CELL + GAP)
    red = popped_column(sheet)
    rows = [int(red[HEAD + i * (CELL + GAP) :][: CELL + GAP].sum()) for i in range(6)]
    assert int(np.argmax(rows)) == 3
    assert rows[3] > 50
    assert len(COLUMNS) == 6


def test_a_long_sequence_is_shown_around_its_worst_frame() -> None:
    source = frames(20, hole_in=14)
    sheet = qa_sheet(source, list(cut_all(source)), rows=5)
    assert sheet.shape[0] == HEAD + 5 * (CELL + GAP)
    assert int(popped_column(sheet).sum()) > 50


def test_a_sheet_needs_frames_that_belong_together() -> None:
    a, b = list(cut_all(frames(2)))
    with pytest.raises(ValueError, match="same number"):
        qa_sheet([], [])
    with pytest.raises(ValueError, match="same size"):
        qa_sheet([a, b], [a, b[:50]])
