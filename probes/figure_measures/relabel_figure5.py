"""Give Figure 5 a y-axis label a reader can follow, without replotting it.

The tables the figure was drawn from are lost, so this works on the picture. It clears the
strip that holds the old y-axis label, writes the new label there and adds "harder" and
"easier" on either side of the zero lines of panels A and B. No plotted pixel is changed, and
the script stops if one is.

    uv run --no-project --with matplotlib --with numpy --with pillow python -I \
        probes/figure_measures/relabel_figure5.py IN.png OUT.png
"""

from __future__ import annotations

import sys

import matplotlib
import numpy as np
from PIL import Image, ImageDraw, ImageFont

STRIP = 118  # the old label lies left of this column, the tick labels right of it
WIDER = 62  # columns added on the left for a third line of label
TOP = 96  # empty rows above the panels, needed only by the old label
LABEL = "Effect of broader\nexposure on relative\ndifficulty (doublings)"
# Right or left edge of the word, height of the zero line, in the pixels of IN.png.
SIDES = ((836, 475, "r"), (1146, 364, "l"))


def main(source: str, out: str) -> None:
    fonts = matplotlib.get_data_path() + "/fonts/ttf/"
    plain = ImageFont.truetype(fonts + "DejaVuSans.ttf", 42)
    italic = ImageFont.truetype(fonts + "DejaVuSans-Oblique.ttf", 36)
    old = Image.open(source).convert("RGB")
    pixels = np.array(old)
    if (pixels[:TOP, STRIP:] < 250).any():
        raise SystemExit("the rows to be cut are not empty")
    pixels[:, :STRIP] = 255
    canvas = Image.new("RGB", (old.width + WIDER, old.height - TOP), "white")
    canvas.paste(Image.fromarray(pixels[TOP:]), (WIDER, 0))
    before = np.array(canvas)

    draw = ImageDraw.Draw(canvas)
    for x, zero, side in SIDES:
        draw.text((x + WIDER, zero - TOP - 10), "harder", "black", italic, anchor=side + "s")
        draw.text((x + WIDER, zero - TOP + 12), "easier", "black", italic, anchor=side + "a")
    box = [round(v) for v in draw.multiline_textbbox((0, 0), LABEL, plain, spacing=8,
                                                   align="center")]
    label = Image.new("RGB", (box[2] - box[0] + 4, box[3] - box[1] + 4), "white")
    ImageDraw.Draw(label).multiline_text((2 - box[0], 2 - box[1]), LABEL, "black", plain,
                                         spacing=8, align="center")
    label = label.rotate(90, expand=True)
    middle = (193 + 632) // 2 - TOP
    canvas.paste(label, (4, middle - label.height // 2))

    after = np.array(canvas)
    changed = (after != before).any(axis=2)
    if (before[changed] < 250).any():
        raise SystemExit("a label covers part of the drawing")
    canvas.save(out, dpi=(400, 400))
    print(canvas.size, "label", label.size, "pixels written on white only")


if __name__ == "__main__":
    main(*sys.argv[1:])
