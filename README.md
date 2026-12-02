# Pointillism Peony

A procedural pointillism art animation built with Python and NumPy, depicting the full lifecycle of a blooming peony flower—from sprouting out of layered, root-textured soil to opening its ruffled petals and gently wilting.

## Features
- **Pointillism Rendering:** Thousands of individual color-jittered dots rendered in real time without solid lines or polygons.
- **Multi-Layered Peony Structure:** 7 concentric layers of ruffled pink petals, protective sepals, and golden stamens.
- **Full Lifecycle Animation:** Smooth spline-based transitions covering sprouting, blooming, ambient glow, and wilting.
- **Export Options:** Built-in support for exporting high-resolution stage PNGs or an animated GIF.

## Installation

Make sure you have Python 3 installed, then install the required libraries:

```bash
pip install numpy pillow
```

## Usage

Run the interactive animation window:
```bash
python peony.py
```

Export key growth stages as PNG images (`flower_stages.png`):
```bash
python peony.py --png
```

Export the full animation as a GIF (`flower.gif`):
```bash
python peony.py --gif
```

## Controls
- **`Space`** — Pause / Resume animation
- **`R`** — Restart from the beginning
- **`S`** — Save the current frame as `flower_frame.png`
- **`Esc`** — Close the window
