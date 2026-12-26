# Changelog

## Unreleased

- Cutting works only on the part of a frame around the subject. A small sprite on a 1080p frame is cut about nine
  times faster, and every pixel of the result is the same.

## 0.1.0 (14 December 2026)

First release.

- Cut from any flat saturated screen, its colour read from the border.
- Edge alpha solved as a mix of the screen and the nearest solid paint, thin ink lines included.
- Despill with a depth, so the middle of a sprite is left alone.
- Colour carried outwards under clear pixels, for new cuts and for sprites that already have alpha.
- A check sheet for animations, and numbers for edge error, tint and flicker.
- `25d-sprite-matte`, a skill for coding agents.
