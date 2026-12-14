# chroma-dilate

Cut sprites from a green, magenta or blue screen without the green rim, and without the black one.

| Keyed by how green it is | Cut well, saved over black | chroma-dilate |
| :---: | :---: | :---: |
| ![A red petal with a bright green rim.](docs/edge_hue_key.png) | ![The same petal with a broken grey rim over the light ground.](docs/edge_black_under.png) | ![The same petal with a clean soft edge over both grounds.](docs/edge_clean.png) |

The same edge three times, enlarged the way a graphics card enlarges a sprite.

```sh
pip install git+https://github.com/xIBBAx/chroma-dilate
chroma-dilate hero.png
chroma-dilate walk/ -o cut/ --qa-sheet walk_qa.png
```

Python 3.10 or newer, NumPy and OpenCV. It runs on the CPU and downloads no model.

## Why cutouts get a dark line

A pixel on a soft edge is part sprite and part nothing, but it still has a whole colour, and so do the clear pixels
next to it. When a sprite is drawn between pixels, scaled or turned, the graphics card averages each pixel with its
neighbours, and it averages colour and alpha apart. Most tools save clear pixels as black. So black is averaged into
the edge, and a thin dark line follows the sprite around the screen.

The way out is to give the clear pixels the colour of the edge they touch. Nobody sees them, but the average comes out
right. One pixel is enough for a sprite drawn at full size. It is not enough for one drawn smaller, because each mip
level averages twice as far out. Mean error along the edge of the cream flower, 512 pixels, in levels out of 255:

| Colour carried out | Full size | 1/2 | 1/4 | 1/8 | 1/16 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| none, black under | 15.5 | 23.3 | 27.1 | 29.5 | 29.9 |
| 1 px | 0.9 | 9.6 | 18.5 | 24.2 | 26.8 |
| 2 px | 0.1 | 2.8 | 11.9 | 19.5 | 23.8 |
| 4 px | 0.1 | 0.1 | 3.5 | 11.4 | 18.0 |
| **8 px** | 0.1 | 0.1 | 0.2 | 3.2 | 10.2 |
| 16 px | 0.1 | 0.1 | 0.2 | 0.4 | 3.4 |

Each step down needs twice the reach. The default is 8 pixels, which is clean to a quarter of the size and close at an
eighth. If your sprites get smaller than that, use `--bleed 16`.

The green rim is a different fault. An edge pixel filmed on green is a mix of paint and screen. Reading alpha from how
green it is gets red, orange and yellow wrong, and leaves the green in its colour. This tool knows the screen's colour
from the border and the paint's colour from the nearest solid pixel. With both ends known, alpha is how far along the
line between them the pixel lies, and the colour under it is the paint's own.

## What it does

1. Reads the screen's colour from the border, since generated and filmed screens are rarely exactly `#00ff00`.
2. Finds solid paint, then solves each edge pixel as a mix of that paint and the screen. Thin ink lines count as paint.
3. Takes the screen's light off the sprite, fully at the edge and not at all 8 pixels in.
4. Carries the edge's colour outwards under the clear pixels.
5. Measures what is left, and can draw a check sheet of an animation.

| Option | |
| :--- | :--- |
| `--key` | `auto`, `green`, `magenta`, `blue` or `'#rrggbb'` |
| `--bleed PX` | how far to carry colour past the edge, or `all`. Default 8 |
| `--despill 0..1` | how much of the screen's tint to take out. Default 1 |
| `--despill-depth PX` | how far inside the edge to take it out, or `all`. Default 8 |
| `--half` | halve frames first, for frames taken from video |
| `--steady` | remove matte holes and specks that last one frame |
| `--qa-sheet PNG` | draw the check sheet. Without `-o`, draw only that |

A picture that already has alpha is not keyed. Its visible pixels are left exactly as they are and only the colour under
the clear ones is filled. If its soft edge is already dark, add `--repaint-edge`.

## The check sheet

![Three frames of a spinning flower: frame, alpha, over dark, over light, what popped for one frame in red, and the worst spot enlarged. The middle frame has a square hole, marked in red and shown close up.](docs/qa_sheet.png)

A matte that looks fine on one frame can still flicker when it plays. The sheet puts consecutive frames in rows, marks in
red whatever was there for one frame only, and enlarges the worst spot of each. The middle frame above has a hole
punched in it on purpose.

A part that is thinner than it is fast, like the stamens here, is marked too. The sheet shows you where to look. You
decide.

## Measured

Synthetic sprites with a known answer, 192 pixels, on green. Error along the edge when drawn over dark and light, in
levels out of 255:

| Sprite | Keyed by hue | chroma-dilate |
| :--- | ---: | ---: |
| Red petals | 47.8 | 2.7 |
| Cream petals | 34.0 | 1.8 |
| Teal petals | 25.9 | 2.5 |
| Red petals with a 2 px ink line | 33.9 | 2.4 |

| Sprite | Cut | Fill only |
| :--- | ---: | ---: |
| 512 x 512 | 54 ms | 12 ms |
| 1024 x 1024 | 307 ms | 57 ms |

Timed on a laptop i7-10750H, the middle of seven runs. `python examples/figures.py` draws the pictures on this page, and
the tests hold the error where it is.

## From Python

```python
from chroma_dilate import Options, Screen, cut, dilate_rgb

rgba = cut(frame)  # 8-bit RGB in, straight 8-bit RGBA out
rgba = cut(frame, Options(screen=Screen.parse("magenta"), bleed=16))
rgba = dilate_rgb(already_cut, 8)  # only fill under the clear pixels
```

`cut_all` takes consecutive frames. `edge_error`, `tint` and `flicker` return the numbers the command prints.

## For coding agents

[`skills/25d-sprite-matte/SKILL.md`](skills/25d-sprite-matte/SKILL.md) is the whole workflow, from choosing the screen
colour to the numbers a cut has to pass. Copy the folder into `.claude/skills/`, or wherever your agent keeps its skills.

## What it will not do

- Uneven screens. It expects one flat colour, as from a renderer or an image model, not a lit studio wall.
- Glass, smoke and motion blur. A see-through part with no solid paint beside it is read from its hue alone.
- A sprite that shares the screen's colour. Put green leaves on magenta.
- Full-size 4:2:0 video edges. Such video keeps colour at half size, so use `--half` or film at twice the size you need.

If your cut is already clean, your engine may do the filling for you: Unity has *Alpha Is Transparency* and Godot has
*Fix Alpha Border* in their import settings. This is for the steps before that, and for frames that never pass through
an importer.

## Where it comes from

I wrote the first version for [Ochrebound](https://ochrebound.ibrahimsultan.com/), a painted 2.5D exploration game, to
put giants filmed on green and magenta behind a stone aqueduct. This is that method on its own, rewritten, with none of
the game in it. AI coding agents did much of the typing. The tests and the numbers above are how it was checked.

MIT. Built by Ibrahim Sultan: [ibrahimsultan.com](https://ibrahimsultan.com/) and
[github.com/xIBBAx/ochrebound](https://github.com/xIBBAx/ochrebound).
