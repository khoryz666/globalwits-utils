"""Detection and recognition helpers for unexpected blockage dialogs."""

from __future__ import annotations

from functools import lru_cache
from io import BytesIO
import json
import os
import re
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

FONT_DIR = Path(__file__).with_name("fonts")
FONT_NAMES = (
    "actionj", "epilog", "fresnel", "headache", "kaiti", "lexo",
    "prefix", "progbot", "ransom", "robot", "scandal",
)
# Math prompts use digits and +/-; "=?" is the optional rendered suffix.
CHARS = "0123456789+-=?"
_INK_THRESHOLD = 80  # max RGB deviation from white; ignores JPEG ringing and faint lines
_TEMPLATE_THRESHOLD = 120
_REF_SIZE = 96


@lru_cache(maxsize=128)
def _templates(font: str, size: int, bold: bool) -> tuple[tuple[str, np.ndarray, np.ndarray], ...]:
    """Prepare character templates."""
    path = FONT_DIR / f"{font}.ttf"
    if not path.exists():
        return ()
    pil_font = ImageFont.truetype(str(path), size)
    pad = 64
    entries: list[tuple[str, np.ndarray, np.ndarray]] = []
    seen: set[tuple[int, int, int, int, int, int]] = set()
    for ch in CHARS:
        img = Image.new("L", (2 * pad, 2 * pad), 0)
        ImageDraw.Draw(img).text((pad, pad), ch, fill=255, font=pil_font, anchor="ls")
        arr = np.asarray(img) > _TEMPLATE_THRESHOLD
        if bold:
            thick = arr.copy()
            thick[1:] |= arr[:-1]
            thick[:-1] |= arr[1:]
            thick[:, 1:] |= arr[:, :-1]
            thick[:, :-1] |= arr[:, 1:]
            arr = thick
        ys, xs = np.nonzero(arr)
        if len(ys) == 0:
            continue
        sig = (len(ys), int(ys.min()), int(ys.max()), int(xs.min()), int(xs.max()), hash(arr.tobytes()))
        if sig in seen:
            continue
        seen.add(sig)
        entries.append((ch, (ys - pad).astype(np.int16), (xs - pad).astype(np.int16)))
    return tuple(entries)


@lru_cache(maxsize=32)
def _base_templates(font: str, bold: bool) -> tuple[tuple[str, np.ndarray, np.ndarray], ...]:
    """Prepare scaled character templates."""
    path = FONT_DIR / f"{font}.ttf"
    if not path.exists():
        return ()
    pil_font = ImageFont.truetype(str(path), _REF_SIZE)
    pad = _REF_SIZE
    entries: list[tuple[str, np.ndarray, np.ndarray]] = []
    seen: set[tuple[int, int, int, int, int, int]] = set()
    for ch in CHARS:
        img = Image.new("L", (2 * pad, 2 * pad), 0)
        ImageDraw.Draw(img).text((pad, pad), ch, fill=255, font=pil_font, anchor="ls")
        arr = np.asarray(img) > _TEMPLATE_THRESHOLD
        if bold:
            thick = arr.copy()
            thick[1:] |= arr[:-1]
            thick[:-1] |= arr[1:]
            thick[:, 1:] |= arr[:, :-1]
            thick[:, :-1] |= arr[:, 1:]
            arr = thick
        ys, xs = np.nonzero(arr)
        if len(ys) == 0:
            continue
        sig = (len(ys), int(ys.min()), int(ys.max()), int(xs.min()), int(xs.max()), hash(arr.tobytes()))
        if sig in seen:
            continue
        seen.add(sig)
        entries.append((ch, (ys - pad).astype(np.float32), (xs - pad).astype(np.float32)))
    return tuple(entries)


@lru_cache(maxsize=256)
def _scaled_templates(font: str, size: int, bold: bool) -> tuple[tuple[str, np.ndarray, np.ndarray], ...]:
    scale = size / _REF_SIZE
    out = []
    for ch, dy, dx in _base_templates(font, bold):
        ys = np.round(dy * scale).astype(np.int16)
        xs = np.round(dx * scale).astype(np.int16)
        pts = np.unique(np.stack([ys, xs], axis=1), axis=0)
        out.append((ch, pts[:, 0], pts[:, 1]))
    return tuple(out)


def _ink_mask(image: Image.Image) -> np.ndarray:
    arr = np.asarray(image.convert("RGB"), dtype=np.int16)
    return ((255 - arr).max(axis=2) > _INK_THRESHOLD).astype(np.int16)


@lru_cache(maxsize=128)
def _baseline(font: str, size: int, height: int) -> int:
    pil_font = ImageFont.truetype(str(FONT_DIR / f"{font}.ttf"), size)
    box = ImageDraw.Draw(Image.new("L", (1, 1))).textbbox((0, 0), "Ag", font=pil_font)
    return round((height + (box[3] - box[1])) / 2)


