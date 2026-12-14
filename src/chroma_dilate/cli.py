"""The ``chroma-dilate`` command."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from . import __version__
from .dilate import dilate_rgb
from .files import find, read, write
from .matte import Options, cut_all
from .measure import edge_error, flicker, tint
from .screen import Bytes, Screen, find_screen, floats
from .sheet import qa_sheet

EXAMPLES = """examples:
  chroma-dilate hero.png                               cut hero.png, write hero.cut.png
  chroma-dilate hero.png -o out.png --key magenta --bleed 16
  chroma-dilate walk/ -o cut/ --qa-sheet walk_qa.png   cut a folder of frames and draw the check sheet
  chroma-dilate sprite_with_alpha.png                  already cut: only fill the colour under its edge
"""


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="chroma-dilate",
        description="Cut sprites from a flat colour screen, with clean colour carried under and past the soft edge.",
        epilog=EXAMPLES,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument(
        "input", nargs="+", help="pictures, folders or patterns; more than one is taken as consecutive frames"
    )
    p.add_argument("-o", "--output", type=Path, help="a .png for one picture, a folder for several")
    p.add_argument("--key", default="auto", help="auto (read from the border), green, magenta, blue or '#rrggbb'")
    p.add_argument(
        "--bleed",
        type=_pixels,
        default=8,
        metavar="PX",
        help="carry colour this far past the edge, or 'all' (default 8)",
    )
    p.add_argument(
        "--despill",
        type=float,
        default=1.0,
        metavar="0..1",
        help="how much of the screen's tint to take out (default 1)",
    )
    p.add_argument(
        "--despill-depth",
        type=_pixels,
        default=8,
        metavar="PX",
        help="how far inside the edge to remove it, or 'all' (default 8)",
    )
    p.add_argument("--half", action="store_true", help="halve frames before cutting; for frames taken from 4:2:0 video")
    p.add_argument(
        "--steady", action="store_true", help="remove matte holes and specks that last one frame; for slow subjects"
    )
    p.add_argument("--loop", action="store_true", help="the last frame runs into the first")
    p.add_argument(
        "--repaint-edge", action="store_true", help="for pictures already cut: repaint a dark or tinted soft edge too"
    )
    p.add_argument(
        "--qa-sheet", type=Path, metavar="PNG", help="draw a check sheet of the frames; without -o, only the sheet"
    )
    p.add_argument("-q", "--quiet", action="store_true", help="print nothing but errors")
    p.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = parser().parse_args(argv)
    try:
        return _run(args)
    except (ValueError, OSError) as error:
        print(f"chroma-dilate: {error}", file=sys.stderr)
        return 2


def _run(args: argparse.Namespace) -> int:
    paths = find(args.input)
    frames = [read(p) for p in paths]
    keyed = [f.shape[2] == 3 for f in frames]
    if any(keyed) and not all(keyed):
        odd = paths[keyed.index(False)]
        raise ValueError(f"{odd} is already cut and others are not; run them apart")
    screen = None if args.key == "auto" else Screen.parse(args.key)
    if all(keyed):
        screens = [screen or _screen_of(p, f) for p, f in zip(paths, frames, strict=True)]
        options = Options(
            screen=screen, bleed=args.bleed, despill=args.despill, despill_depth=args.despill_depth, half=args.half
        )
        cuts = list(cut_all(frames, options, steady=args.steady, loop=args.loop))
    else:
        screens = []
        cuts = [dilate_rgb(f, args.bleed, repaint_edge=args.repaint_edge) for f in frames]

    targets = _targets(paths, args.output, sheet_only=args.qa_sheet is not None and args.output is None)
    for target, cut in zip(targets, cuts, strict=False):
        write(target, cut)
    if args.qa_sheet:
        write(args.qa_sheet, qa_sheet(frames, cuts, loop=args.loop))
    if not args.quiet:
        _report(paths, targets, cuts, screens, args)
    return 0


def _screen_of(path: Path, frame: Bytes) -> Screen:
    try:
        return find_screen(floats(frame))
    except ValueError as error:
        raise ValueError(f"{path}: {error}") from None


def _targets(paths: list[Path], output: Path | None, *, sheet_only: bool) -> list[Path]:
    if sheet_only:
        return []
    if len(paths) == 1 and (output is None or output.suffix.lower() == ".png"):
        targets = [output or paths[0].with_name(f"{paths[0].stem}.cut.png")]
    else:
        if output is not None and output.suffix:
            raise ValueError(f"{len(paths)} pictures need a folder to go to, not {output}")
        folder = output or paths[0].parent / "cut"
        targets = [folder / f"{p.stem}.png" for p in paths]
    if len(set(targets)) != len(targets):
        raise ValueError("two of the pictures have the same name; cut them into different folders")
    for path, target in zip(paths, targets, strict=True):
        if target.exists() and target.resolve() == path.resolve():
            raise ValueError(f"{target} would be written over itself; choose another output")
    return targets


def _report(
    paths: list[Path], targets: list[Path], cuts: list[Bytes], screens: list[Screen], args: argparse.Namespace
) -> None:
    pops = flicker(cuts, loop=args.loop) if len({c.shape for c in cuts}) == 1 else [None] * len(cuts)
    width = max(len(p.name) for p in paths)
    for i, (path, cut) in enumerate(zip(paths, cuts, strict=True)):
        line = f"{path.name:<{width}}  edge error {edge_error(cut):4.1f}"
        if screens:
            line += f"  tint {tint(cut, screens[i]):4.1f}  screen {screens[i]}"
        if (pop := pops[i]) is not None:
            line += f"  flicker {pop:.2f}%"
        print(line)
    if targets:
        print(f"wrote {targets[0] if len(targets) == 1 else f'{len(targets)} pictures to {targets[0].parent}'}")
    if args.qa_sheet:
        print(f"drew {args.qa_sheet}")


def _pixels(text: str) -> int | None:
    if text == "all":
        return None
    try:
        value = int(text)
    except ValueError:
        value = -1
    if value < 0:
        raise argparse.ArgumentTypeError(f"{text!r} is not a number of pixels, or 'all'")
    return value


if __name__ == "__main__":
    sys.exit(main())
