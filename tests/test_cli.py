from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import synth

import chroma_dilate
from chroma_dilate.cli import main
from chroma_dilate.files import find, read, write


@pytest.fixture
def walk(tmp_path: Path) -> Path:
    folder = tmp_path / "walk"
    for i in (1, 2, 3, 10):
        write(folder / f"walk_{i}.png", synth.flower(96, turn=0.02 * i).over(synth.GREEN))
    return folder


def test_one_picture_is_cut_next_to_itself(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    source = tmp_path / "hero.png"
    write(source, synth.flower(96).over(synth.MAGENTA))
    assert main([str(source)]) == 0
    out = read(tmp_path / "hero.cut.png")
    assert out.shape == (96, 96, 4)
    said = capsys.readouterr().out
    assert "screen #ff00ff" in said
    assert "hero.cut.png" in said


def test_a_folder_is_cut_in_order_with_its_sheet(
    walk: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out, sheet = tmp_path / "out", tmp_path / "qa.png"
    assert main([str(walk), "-o", str(out), "--qa-sheet", str(sheet), "--bleed", "12", "--steady"]) == 0
    assert sorted(p.name for p in out.iterdir()) == ["walk_1.png", "walk_10.png", "walk_2.png", "walk_3.png"]
    assert read(sheet).shape[2] == 3
    lines = capsys.readouterr().out.splitlines()
    assert [line.split()[0] for line in lines[:4]] == ["walk_1.png", "walk_2.png", "walk_3.png", "walk_10.png"]
    assert "flicker" in lines[1]
    assert "flicker" not in lines[0]


def test_a_sheet_alone_writes_no_frames(walk: Path, tmp_path: Path) -> None:
    sheet = tmp_path / "qa.png"
    assert main([str(walk / "*.png"), "--qa-sheet", str(sheet), "--quiet"]) == 0
    assert sheet.exists()
    assert not (walk / "cut").exists()


def test_a_picture_with_alpha_is_only_filled(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    sprite = synth.flower(96)
    black = np.where(sprite.alpha[..., None] > 0, sprite.colour, 0).astype(np.float32)
    before = np.dstack([synth.to_bytes(black), synth.to_bytes(sprite.alpha)])
    write(tmp_path / "cut.png", before)
    assert main([str(tmp_path / "cut.png"), "-o", str(tmp_path / "filled.png")]) == 0
    after = read(tmp_path / "filled.png")
    assert (after[..., 3] == before[..., 3]).all()
    assert chroma_dilate.edge_error(after) < 2 < chroma_dilate.edge_error(before)
    assert "screen" not in capsys.readouterr().out


def test_half_and_bleed_all(tmp_path: Path) -> None:
    write(tmp_path / "a.png", synth.filmed(synth.flower(96).over(synth.GREEN)))
    assert main([str(tmp_path / "a.png"), "--half", "--bleed", "all", "-q"]) == 0
    out = read(tmp_path / "a.cut.png")
    assert out.shape == (48, 48, 4)
    assert (out[..., :3].max(axis=2) > 0).all()


@pytest.mark.parametrize(
    ("args", "message"),
    [
        (["{dir}/none.png"], "no pictures at"),
        (["{dir}/grey.png"], "grey.png: no flat key colour"),
        (["{dir}/hero.png", "--key", "beige"], "not a colour"),
        (["{dir}/hero.png", "-o", "{dir}/hero.png"], "written over itself"),
        (["{dir}/hero.png", "{dir}/grey.png", "--key", "green", "-o", "{dir}/x.png"], "need a folder"),
        (["{dir}/notes.txt"], "not a picture"),
    ],
)
def test_a_mistake_is_one_plain_line(
    args: list[str], message: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    write(tmp_path / "hero.png", synth.flower(96).over(synth.GREEN))
    write(tmp_path / "grey.png", np.full((32, 32, 3), 120, np.uint8))
    (tmp_path / "notes.txt").write_text("not a picture")
    assert main([a.format(dir=tmp_path) for a in args]) == 2
    error = capsys.readouterr().err
    assert message in error
    assert len(error.strip().splitlines()) == 1


def test_cut_and_uncut_pictures_are_not_mixed(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    write(tmp_path / "a.png", synth.flower(64).over(synth.GREEN))
    write(tmp_path / "b.png", np.dstack([np.full((64, 64, 3), 90, np.uint8), np.eye(64, dtype=np.uint8) * 255]))
    assert main([str(tmp_path)]) == 2
    assert "b.png is already cut" in capsys.readouterr().err


def test_bad_numbers_are_refused_by_the_parser(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as stop:
        main(["x.png", "--bleed", "-3"])
    assert stop.value.code == 2
    assert "pixels" in capsys.readouterr().err


def test_names_in_other_alphabets_are_read_and_written(tmp_path: Path) -> None:
    path = tmp_path / "फूल ورد.png"
    write(path, synth.flower(48).over(synth.GREEN))
    assert main([str(path), "-q"]) == 0
    assert read(tmp_path / "फूल ورد.cut.png").shape == (48, 48, 4)


def test_frames_are_found_in_number_order(walk: Path) -> None:
    assert [p.stem for p in find([str(walk)])] == ["walk_1", "walk_2", "walk_3", "walk_10"]


def test_it_runs_as_a_program() -> None:
    said = subprocess.run(
        [sys.executable, "-m", "chroma_dilate", "--version"], capture_output=True, text=True, check=True
    )
    assert said.stdout.strip() == f"chroma-dilate {chroma_dilate.__version__}"
