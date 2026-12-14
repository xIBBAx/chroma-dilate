---
name: 25d-sprite-matte
description: Cut characters, props and animation frames from a flat colour screen for a 2D or 2.5D game, with no green rim, no black fringe and no flicker, and prove it with numbers and a check sheet. Use when sprites or generated frames come on a green, magenta or blue background; when a cutout shows a dark, white or tinted line at its edge in Unity, Godot, Unreal or WebGL; when a matte flickers as it plays; or when packing a transparent character into video.
license: MIT
compatibility: Needs Python 3.10+ and chroma-dilate (pip install git+https://github.com/xIBBAx/chroma-dilate). FFmpeg only for the video steps.
---

# Clean mattes for 2.5D sprites

Work through the steps in order. Do not call a cut finished until it passes step 4 and you have looked at the sheet.

## 1. Choose the screen before making the picture

- Pick a screen colour the subject does not contain. Green for most people and stone. Magenta for anything with
  leaves, teal cloth or green gems. Blue only when both are taken.
- Ask for one flat, evenly lit colour from edge to edge: `#00FF00` or `#FF00FF`, no gradient, no floor, no cast shadow.
- Leave a margin of bare screen on at least three sides. The tool reads the screen's colour from the border.
- Put nothing else in the frame. Scenery the subject stands behind belongs in the game, on its own layer.

## 2. Get frames

Stills: use the PNG as it came. Do not resave it as JPEG.

Video:

```sh
mkdir -p frames && ffmpeg -i clip.mp4 frames/%04d.png
```

If the clip is HD and its colours come out slightly off, it is missing its colour tag. Add
`-vf scale=in_color_matrix=bt709`.

Most video keeps colour at half the size of brightness (4:2:0), so its edges cannot be cut cleanly at full size. Record at
twice the size you need and pass `--half` in step 3.

## 3. Cut

```sh
chroma-dilate frames/ -o cut/ --qa-sheet qa.png            # rendered or generated frames
chroma-dilate frames/ -o cut/ --qa-sheet qa.png --half     # frames taken from video
```

Add only what the sheet asks for:

| You see | Add |
| :--- | :--- |
| The wrong screen colour in the printed line | `--key '#rrggbb'` |
| Holes or specks that last one frame, on a slow subject | `--steady` |
| The animation loops | `--loop` |
| A tint of the screen deep inside the subject | `--despill-depth all` |
| True greens inside the subject turned grey | `--despill-depth 2`, or go back to step 1 |
| The sprite is drawn at an eighth of its size or smaller | `--bleed 16`, and twice that for each halving after |

`--steady` also removes a part that really is in a place for one frame only: a thrown stone, a fast sword. Leave it off
for those.

Already cut, and only the rim is wrong:

```sh
chroma-dilate sprite.png -o fixed.png                  # dark line when scaled: fill under the clear pixels
chroma-dilate sprite.png -o fixed.png --repaint-edge   # the soft pixels themselves are dark or tinted
```

## 4. Check

The command prints a line for every frame. Pass means all three:

| Number | Pass | If it fails |
| :--- | :--- | :--- |
| `edge error` | under 1.5 | raise `--bleed`; if it stays high, the subject's edge is see-through or very busy |
| `tint` | under 2 | the screen was not flat, or the subject shares its colour |
| `flicker` | steady from frame to frame | one frame far above its neighbours has a hole: find its row on the sheet |

Then open the sheet and look:

1. `on dark` and `on light`: no line around the subject on either. A fringe usually shows on only one.
2. `popped`: red along a fast thin part is movement. Red as a patch inside the body is a hole.
3. `worst spot`: soft pixels should look like the paint beside them, only fainter.

Say what you saw, with the three numbers. Do not report a cut as clean from the numbers alone.

## 5. Bring it into the engine

The files are straight alpha, not premultiplied.

- **Unity.** Sprite (2D and UI), alpha from the input texture. *Alpha Is Transparency* does no harm. For sprites lit or
  blended as premultiplied, multiply in the shader, not in the file.
- **Godot.** Leave *Fix Alpha Border* on or off. Do not turn on *Premult Alpha* unless the material expects it.
- **WebGL and three.js.** Upload with `premultiplyAlpha` on and blend as premultiplied, or leave it off and blend as
  straight. Mixing the two brings the dark line back.
- **Atlases.** Keep at least as much padding as `--bleed`, or one sprite's colour runs into the next.

## 6. Transparent characters as video

Browsers do not all play video with alpha. Stack the colour above the alpha in one ordinary H.264 file and put them
together in the shader:

```sh
chroma-dilate frames/ -o cut/ --half
ffmpeg -framerate 24 -i cut/%04d.png -filter_complex \
  "[0]split[c][a];[c]format=rgb24[rgb];[a]alphaextract,format=rgb24[alpha];[rgb][alpha]vstack,format=yuv420p" \
  -c:v libx264 -crf 14 packed.mp4
```

Sample colour from the top half and alpha from the bottom half, and keep both a texel away from the line between them.
Each frame needs an even width and an even height. Leave `--bleed` at 8: measured after H.264, filling the whole frame
was no cleaner and made the file about 40 % larger. Most of the error that is left is the codec's own, so spend the bytes
on a lower `-crf` instead.

## Depth

A cutout sits in a 2.5D scene only when the matte holds while the camera moves:

- Put the cut on its own layer and let solid scenery in front of it do the hiding. Never paint the scenery into the
  sprite: its stones will swim when the character moves.
- Haze the sprite to match its distance after the cut, never before. Haze mixed into the screen cannot be keyed.
- Check it over the darkest and the lightest background it will cross, not only the one it starts on.
