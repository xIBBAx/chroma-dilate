from __future__ import annotations

import numpy as np
import pytest
import synth

from chroma_dilate import NoScreenError, Screen, find_screen
from chroma_dilate.screen import floats


def picture(colour: synth.Colour, size: int = 64) -> synth.Floats:
    return np.full((size, size, 3), colour, dtype=np.float32)


@pytest.mark.parametrize(
    ("text", "high"),
    [("green", (1,)), ("blue", (2,)), ("magenta", (0, 2)), ("#ff0000", (0,)), ("#00ffff", (1, 2)), ("ffff00", (0, 1))],
)
def test_a_key_colour_is_split_into_the_channels_it_has_and_the_ones_it_lacks(text: str, high: tuple[int, ...]) -> None:
    screen = Screen.parse(text)
    assert screen.high == high
    assert sorted(screen.high + screen.low) == [0, 1, 2]
    assert screen.strength == pytest.approx(1.0)


@pytest.mark.parametrize("text", ["#12345", "greenish", "#gggggg", ""])
def test_a_word_that_is_not_a_colour_is_refused(text: str) -> None:
    with pytest.raises(ValueError, match="not a colour"):
        Screen.parse(text)


@pytest.mark.parametrize("grey", ["#808080", "#ffffff", "#000000", "#8a8f86"])
def test_a_grey_cannot_be_keyed_on(grey: str) -> None:
    with pytest.raises(NoScreenError, match="too grey"):
        Screen.parse(grey)


def test_excess_is_whole_on_the_screen_and_nothing_on_neutral_paint() -> None:
    screen = Screen.parse("#10f020")
    assert screen.excess(picture(screen.rgb)).mean() == pytest.approx(screen.strength)
    assert screen.excess(picture((0.5, 0.5, 0.5))).max() == 0
    assert screen.excess(picture(synth.RED)).max() < 0


def test_the_screen_is_read_from_the_border_even_when_it_is_not_pure() -> None:
    off = (0.07, 0.83, 0.16)
    screen = find_screen(floats(synth.flower().over(off)))
    assert screen.rgb == pytest.approx(off, abs=0.01)


def test_a_subject_may_stand_on_the_bottom_edge() -> None:
    frame = picture(synth.MAGENTA, 100)
    frame[20:, 10:90] = synth.CREAM
    assert find_screen(frame).high == (0, 2)


def test_a_picture_without_a_screen_says_so() -> None:
    noise = np.random.default_rng(1).uniform(0, 1, (64, 64, 3)).astype(np.float32)
    for frame in (picture((0.4, 0.4, 0.4)), noise):
        with pytest.raises(NoScreenError, match="--key"):
            find_screen(frame)
