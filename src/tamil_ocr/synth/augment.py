"""Turn a clean rendered line into a realistic scan / phone-photo crop.

Input is an ink mask (float32, 0 = paper, 1 = full ink) so paper, ink colour,
lighting and camera effects can each vary on their own. Every step is
recorded in `meta` so error analysis can slice results by degradation.

Severity levels: clean (crisp render, still varied colours/padding),
light (typical scan), heavy (bad phone photo / old print). Only numpy +
Pillow, so it runs the same on Windows and Kaggle.
"""

from __future__ import annotations

import io
import random
from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageFilter

SEVERITY_P = {"clean": 0.2, "light": 0.45, "heavy": 0.35}

PAPERS = [(255, 255, 255), (250, 248, 240), (245, 240, 225), (238, 232, 214), (230, 228, 222), (242, 238, 230), (225, 215, 190)]
INKS_DARK = [(0, 0, 0), (20, 20, 20), (40, 38, 35), (60, 60, 60), (15, 25, 70), (30, 30, 90), (110, 20, 25)]
SIGN_BG = [(250, 210, 40), (20, 60, 140), (170, 25, 30), (20, 110, 60), (30, 30, 30), (240, 240, 240)]


@dataclass
class Augmented:
    image: Image.Image
    meta: dict


def ink_mask(rendered: Image.Image) -> np.ndarray:
    """Black-on-white render -> float ink coverage in [0, 1]."""
    return 1.0 - np.asarray(rendered.convert("L"), dtype=np.float32) / 255.0


def _choose(rng: random.Random, weights: dict[str, float]) -> str:
    return rng.choices(list(weights), weights=list(weights.values()))[0]


def _lowfreq_noise(h: int, w: int, rng: random.Random, cells: int = 6) -> np.ndarray:
    g = np.asarray([[rng.random() for _ in range(cells)] for _ in range(cells)], dtype=np.float32)
    img = Image.fromarray((g * 255).astype(np.uint8)).resize((w, h), Image.BICUBIC)
    return np.asarray(img, dtype=np.float32) / 255.0 - 0.5


def _contrast(a: tuple[int, int, int], b: tuple[int, int, int]) -> float:
    return abs(sum(a) - sum(b)) / 3


def _colors(rng: random.Random, sev: str) -> tuple[tuple, tuple, str]:
    r = rng.random()
    if r < 0.08:  # signboard: coloured background
        bg = rng.choice(SIGN_BG)
        ink = (255, 255, 255) if sum(bg) < 400 else (0, 0, 0)
        if rng.random() < 0.3:
            ink = (20, 20, 20) if sum(bg) > 400 else (250, 220, 60)
        return bg, ink, "sign"
    if r < 0.12:  # light text on dark
        return (rng.randint(10, 60),) * 3, (rng.randint(210, 255),) * 3, "inverted"
    bg = rng.choice(PAPERS)
    if sev == "heavy":
        bg = tuple(max(0, c - rng.randint(0, 40)) for c in bg)
    ink = rng.choice(INKS_DARK) if rng.random() < 0.3 else (rng.randint(0, 50),) * 3
    return bg, ink, "paper"


def _pad(mask: np.ndarray, rng: random.Random, sev: str) -> np.ndarray:
    h = mask.shape[0]
    tight = sev != "clean" and rng.random() < 0.3
    lo, hi = (0.0, 0.15) if tight else (0.05, 0.5)
    t, b, l, r = (int(h * rng.uniform(lo, hi)) for _ in range(4))
    # trim the renderer's own padding first so `tight` really is tight
    rows, cols = np.where(mask > 0.05)
    if len(rows):
        mask = mask[max(rows.min() - 1, 0) : rows.max() + 2, max(cols.min() - 1, 0) : cols.max() + 2]
    return np.pad(mask, ((t, b), (l, r)))


def _clutter(mask: np.ndarray, rng: random.Random, neighbor: np.ndarray | None, meta: dict) -> np.ndarray:
    h, w = mask.shape
    if neighbor is not None:  # the caller decides how often to pass one
        # a slice of the previous/next line peeking in at the top or bottom edge
        keep = max(1, int(neighbor.shape[0] * rng.uniform(0.15, 0.35)))
        top = rng.random() < 0.5
        piece = neighbor[-keep:] if top else neighbor[:keep]
        piece = piece[:, :w]
        piece = np.pad(piece, ((0, 0), (0, w - piece.shape[1])))
        mask = np.vstack([piece, mask] if top else [mask, piece])
        meta["neighbor_line"] = "top" if top else "bottom"
        h = mask.shape[0]
    if rng.random() < 0.10:
        y = rng.choice([rng.randint(int(h * 0.85), h - 1), rng.randint(0, max(1, int(h * 0.1)))])
        sl = slice(y, y + rng.randint(1, 2))
        mask[sl, :] = np.maximum(mask[sl, :], rng.uniform(0.5, 1.0))
        meta["rule_line"] = True
    if rng.random() < 0.05:
        x = rng.choice([rng.randint(0, 3), w - rng.randint(1, 4)])
        mask[:, x : x + rng.randint(1, 2)] = rng.uniform(0.5, 1.0)
        meta["border"] = True
    return mask


def _ink_weight(mask: np.ndarray, rng: random.Random, meta: dict) -> np.ndarray:
    if mask.shape[0] < 30:
        return mask
    r = rng.random()
    img = Image.fromarray((mask * 255).astype(np.uint8))
    if r < 0.12:
        img = img.filter(ImageFilter.MaxFilter(3))  # ink bleed / bolder
        meta["ink"] = "bleed"
    elif r < 0.24:
        thin = img.filter(ImageFilter.MinFilter(3))  # faded / thin strokes
        out = np.asarray(thin, dtype=np.float32) / 255.0
        # on light fonts erosion wipes out whole strokes: the label would then
        # describe text that isn't visible, so keep the original instead
        if out.sum() >= 0.7 * mask.sum():
            meta["ink"] = "thin"
            return out
    return np.asarray(img, dtype=np.float32) / 255.0


def _composite(mask: np.ndarray, bg: tuple, ink: tuple, rng: random.Random, sev: str, meta: dict) -> np.ndarray:
    h, w = mask.shape
    paper = np.empty((h, w, 3), dtype=np.float32)
    paper[:] = bg
    if sev != "clean" and rng.random() < 0.6:
        amp = rng.uniform(5, 18 if sev == "light" else 35)
        paper += _lowfreq_noise(h, w, rng, cells=rng.randint(3, 10))[..., None] * amp * 2
        meta["paper_texture"] = round(amp, 1)
    if sev != "clean" and rng.random() < 0.35:  # uneven lighting
        ramp = np.linspace(0, 1, w if rng.random() < 0.7 else h, dtype=np.float32)
        ramp = ramp[None, :] if ramp.shape[0] == w else ramp[:, None]
        strength = rng.uniform(0.05, 0.25 if sev == "light" else 0.45)
        light = 1 - strength * (ramp if rng.random() < 0.5 else 1 - ramp)
        paper *= light[..., None]
        meta["lighting"] = round(strength, 2)
    opacity = rng.uniform(0.85, 1.0) if sev != "heavy" else rng.uniform(0.6, 1.0)
    if meta.get("ink") == "thin":
        opacity = max(opacity, 0.85)  # don't stack fading on top of thinning
    a = (mask * opacity)[..., None]
    out = paper * (1 - a) + np.asarray(ink, dtype=np.float32) * a
    return np.clip(out, 0, 255)


def _geometry(img: Image.Image, fill: tuple, rng: random.Random, sev: str, meta: dict) -> Image.Image:
    max_angle = {"clean": 0.5, "light": 1.5, "heavy": 3.5}[sev]
    angle = rng.uniform(-max_angle, max_angle)
    if abs(angle) > 0.1:
        img = img.rotate(angle, resample=Image.BICUBIC, expand=True, fillcolor=fill)
        meta["rotate"] = round(angle, 2)
    if sev == "heavy" and rng.random() < 0.4:
        w, h = img.size
        d = 0.06
        quad = [rng.uniform(0, d) * w, rng.uniform(0, d) * h, rng.uniform(0, d) * w, h - rng.uniform(0, d) * h,
                w - rng.uniform(0, d) * w, h - rng.uniform(0, d) * h, w - rng.uniform(0, d) * w, rng.uniform(0, d) * h]
        img = img.transform((w, h), Image.QUAD, quad, resample=Image.BICUBIC, fillcolor=fill)
        meta["perspective"] = True
    return img


def _camera(img: Image.Image, rng: random.Random, sev: str, meta: dict) -> Image.Image:
    if sev == "clean":
        return img
    heavy = sev == "heavy"
    w, h = img.size
    if rng.random() < (0.5 if heavy else 0.4):
        # low resolution: text ends up 14-30 px tall, then maybe upsampled
        target_h = rng.randint(16, 34) if heavy else rng.randint(26, 48)
        if h > target_h:
            s = target_h / h
            img = img.resize((max(1, int(w * s)), target_h), rng.choice([Image.BILINEAR, Image.BOX, Image.NEAREST]))
            meta["downscale_h"] = target_h
            if rng.random() < 0.5:
                img = img.resize((w, h), Image.BICUBIC)
                meta["upscaled"] = True
    if rng.random() < (0.6 if heavy else 0.3):
        r = rng.uniform(0.3, 1.0 if not heavy else 1.8) * max(img.size[1], 1) / 48
        img = img.filter(ImageFilter.GaussianBlur(r))
        meta["blur"] = round(r, 2)
    if heavy and rng.random() < 0.15:
        k = rng.choice([3, 5])
        kern = [0.0] * (k * k)
        for i in range(k):
            kern[(k // 2) * k + i] = 1.0 / k  # horizontal motion
        img = img.filter(ImageFilter.Kernel((k, k), kern))
        meta["motion_blur"] = k
    arr = np.asarray(img, dtype=np.float32)
    if rng.random() < (0.5 if heavy else 0.25):
        sigma = rng.uniform(2, 14 if heavy else 6)
        nrng = np.random.default_rng(rng.randrange(2**32))
        arr = arr + nrng.normal(0, sigma, arr.shape).astype(np.float32)
        meta["noise"] = round(sigma, 1)
    if heavy and rng.random() < 0.15:  # soft shadow across part of the crop
        hh, ww = arr.shape[:2]
        x0 = rng.randint(0, ww)
        shade = np.ones(ww, dtype=np.float32)
        shade[x0:] = rng.uniform(0.55, 0.85)
        shade = np.asarray(Image.fromarray((shade * 255).astype(np.uint8)[None, :]).filter(ImageFilter.GaussianBlur(ww / 20)), dtype=np.float32)[0] / 255
        arr = arr * shade[None, :, None]
        meta["shadow"] = True
    img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
    if rng.random() < (0.7 if heavy else 0.4):
        q = rng.randint(20, 60) if heavy else rng.randint(50, 90)
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=q)
        img = Image.open(io.BytesIO(buf.getvalue())).convert("RGB")
        meta["jpeg_q"] = q
    return img


def augment(mask: np.ndarray, rng: random.Random, *, neighbor: np.ndarray | None = None, severity: str | None = None) -> Augmented:
    sev = severity or _choose(rng, SEVERITY_P)
    meta: dict = {"severity": sev}
    mask = _ink_weight(mask, rng, meta) if sev != "clean" else mask
    mask = _pad(mask, rng, sev)
    if sev != "clean":
        mask = _clutter(mask, rng, neighbor, meta)
    bg, ink, style = _colors(rng, sev)
    meta["style"] = style
    arr = _composite(mask, bg, ink, rng, sev, meta)
    img = Image.fromarray(arr.astype(np.uint8))
    fill = tuple(int(c) for c in arr.reshape(-1, 3).mean(0))
    img = _geometry(img, fill, rng, sev, meta)
    img = _camera(img, rng, sev, meta)
    return Augmented(img, meta)
