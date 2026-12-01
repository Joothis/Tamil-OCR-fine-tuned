"""Render Tamil text to images with correct shaping.

Pillow needs libraqm to place Tamil prefix vowel signs (ெ ே ை) before the
consonant and to form ligatures. Pillow's Windows wheels ship without raqm,
so text drawn with ImageDraw comes out visibly wrong. We render with
skia-python instead, whose paragraph layout uses HarfBuzz + ICU on every
platform (Windows, Kaggle Linux), so training and test images match.

On Windows skia may print "SkIcuLoader: datafile missing ... icudtl.dat".
ICU data is only used for automatic line breaking. Shaping is HarfBuzz and
works without it. We never rely on skia's wrapping: render one line per call
and wrap text ourselves.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
import skia
from PIL import Image

tl = skia.textlayout


@dataclass(frozen=True)
class FontSpec:
    path: str
    index: int = 0  # face index inside a .ttc collection
    weight: float | None = None  # 'wght' axis value for variable fonts

    @property
    def alias(self) -> str:
        w = f"-w{int(self.weight)}" if self.weight else ""
        return f"{Path(self.path).stem}-{self.index}{w}"


_WGHT = int.from_bytes(b"wght", "big")


def weight_range(path: str, index: int = 0) -> tuple[float, float] | None:
    """(min, max) of the font's weight axis, or None for a static font."""
    tf = skia.Typeface.MakeFromFile(path, index)
    for axis in tf.getVariationDesignParameters() or []:
        if axis.tag == _WGHT:
            return axis.min, axis.max
    return None


def _typeface(font: FontSpec) -> skia.Typeface:
    typeface = skia.Typeface.MakeFromFile(font.path, font.index)
    if typeface is None:
        raise FileNotFoundError(f"cannot load font {font.path} (index {font.index})")
    if font.weight is not None:
        vp = skia.FontArguments.VariationPosition
        args = skia.FontArguments()
        args.setVariationDesignPosition(vp(vp.Coordinates([vp.Coordinate(_WGHT, float(font.weight))])))
        typeface = typeface.makeClone(args)
    return typeface


@lru_cache(maxsize=256)
def _collection(font: FontSpec) -> tl.FontCollection:
    typeface = _typeface(font)
    provider = tl.TypefaceFontProvider()
    provider.registerTypeface(typeface, font.alias)
    # No system fallback on purpose: a glyph the font lacks must show up as
    # missing (check coverage with font_covers) rather than silently switch font.
    fc = tl.FontCollection()
    fc.setDefaultFontManager(provider, font.alias)
    return fc


def font_covers(font: FontSpec, text: str) -> bool:
    """True if the font has a glyph for every non-space character."""
    typeface = skia.Typeface.MakeFromFile(font.path, font.index)
    chars = [c for c in set(text) if not c.isspace()]
    glyphs = typeface.unicharsToGlyphs([ord(c) for c in chars])
    return all(g != 0 for g in glyphs)


def render_line(
    text: str,
    font: FontSpec,
    *,
    size: float = 40,
    color: tuple[int, int, int] = (0, 0, 0),
    background: tuple[int, int, int] = (255, 255, 255),
    pad: int = 12,
    max_width: float = 10_000,
) -> Image.Image:
    """Render one line (or a wrapped paragraph if it exceeds max_width)."""
    style = tl.TextStyle()
    style.setFontSize(size)
    style.setFontFamilies([font.alias])
    paint = skia.Paint(Color=skia.Color(*color), AntiAlias=True)
    style.setForegroundPaint(paint)

    pstyle = tl.ParagraphStyle()
    pstyle.setTextStyle(style)

    builder = tl.ParagraphBuilder.make(pstyle, _collection(font), skia.Unicodes.ICU.Make())
    builder.addText(text)
    para = builder.Build()
    para.layout(max_width)

    w = int(np.ceil(min(para.LongestLine, max_width))) + 2 * pad
    h = int(np.ceil(para.Height)) + 2 * pad
    surface = skia.Surface(max(w, 1), max(h, 1))
    with surface as canvas:
        canvas.clear(skia.Color(*background))
        para.paint(canvas, pad, pad)
    rgba = surface.makeImageSnapshot().toarray(colorType=skia.kRGBA_8888_ColorType)
    return Image.fromarray(np.ascontiguousarray(rgba[:, :, :3]))
