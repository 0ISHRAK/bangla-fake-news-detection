"""Render Bangla text with correct conjunct shaping (Pillow + libraqm) for use in matplotlib figures.

matplotlib does not shape Bengali script, so labels are drawn as images and placed with
AnnotationBbox. Pillow must report features.check('raqm') == True.
"""

from __future__ import annotations

import glob

import numpy as np
from PIL import Image, ImageDraw, ImageFont, features

FONT = (glob.glob("/usr/share/fonts/truetype/noto/NotoSansBengali-Regular.ttf")
        or glob.glob("/usr/share/fonts/**/NotoSansBengali*.ttf", recursive=True))[0]
assert features.check("raqm"), "Pillow without libraqm cannot shape Bangla"


def bangla_image(text: str, size: int = 44, color=(0, 0, 0)) -> np.ndarray:
    font = ImageFont.truetype(FONT, size, layout_engine=ImageFont.Layout.RAQM)
    l, t, r, b = font.getbbox(text, language="bn")
    im = Image.new("RGBA", (r - l + 8, b - t + 8), (255, 255, 255, 0))
    ImageDraw.Draw(im).text((4 - l, 4 - t), text, font=font, fill=color + (255,), language="bn")
    return np.asarray(im)


def put_label(ax, text, xy, zoom=0.18, xycoords="data", box_alignment=(1.0, 0.5), color=(0, 0, 0)):
    from matplotlib.offsetbox import AnnotationBbox, OffsetImage
    ab = AnnotationBbox(OffsetImage(bangla_image(text, color=color), zoom=zoom), xy, xycoords=xycoords,
                        frameon=False, box_alignment=box_alignment, pad=0)
    ax.add_artist(ab)
    return ab
