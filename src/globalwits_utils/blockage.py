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


MATH_CHARS = "0123456789+-=?"
_MATH_DIGITS = set("0123456789")
_MATH_OPS = set("+-")
_math_config_cache: dict[tuple[int, int], tuple[str, int, bool]] = {}


def _math_slot_scores(
    mask: np.ndarray, font: str, size: int, bold: bool, slots: int, exact: bool = False
) -> list[dict[str, float]]:
    temps = [
        t for t in (_templates(font, size, bold) if exact else _scaled_templates(font, size, bold))
        if t[0] in MATH_CHARS
    ]
    height, width = mask.shape
    baseline = _baseline(font, size, height)
    offsets = np.arange(-5, 6)
    cell = width / slots
    out: list[dict[str, float]] = []
    for i in range(slots):
        left = round(i * cell)
        right = min(width - 1, round((i + 1) * cell) - 1)
        xs = np.arange(left, right + 1)
        ys_grid = (offsets + baseline)[:, None]
        xs_grid = xs[None, :]
        actual_ink = int(mask[:, max(0, left - 6) : min(width, right + 7)].sum())
        scores: dict[str, float] = {}
        for ch, dy, dx in temps:
            yy = ys_grid[None, :, :] + dy[:, None, None]
            xx = xs_grid[None, :, :] + dx[:, None, None]
            ok = (yy >= 0) & (yy < height) & (xx >= 0) & (xx < width)
            hit = (mask[np.clip(yy, 0, height - 1), np.clip(xx, 0, width - 1)] * ok).sum(0)
            scores[ch] = float(2 * hit.max() / (len(dy) + actual_ink + 1e-6))
        out.append(scores)
    return out


def _best_in(scores: dict[str, float], chars: set[str]) -> tuple[float, str]:
    best_score, best_char = -1.0, ""
    for ch in chars:
        val = scores.get(ch, -1.0)
        if val > best_score:
            best_score, best_char = val, ch
    return best_score, best_char


def _math_expression_dp(
    slot_scores: list[dict[str, float]], prefix_len: int, required: dict[int, str]
) -> tuple[float, str] | None:
    """Choose digits and +/- across prefix_len slots, alternating D+ (O D+)+."""
    allowed_sets = []
    for i in range(prefix_len):
        allowed_sets.append((_best_in(slot_scores[i], _MATH_DIGITS), _best_in(slot_scores[i], _MATH_OPS)))
    # state 0 initial digits, 1 just placed an operator (expect digit), 2 digits after an operator
    states: dict[int, tuple[float, str]] = {0: (0.0, "")}
    for i in range(prefix_len):
        (d_score, d_char), (o_score, o_char) = allowed_sets[i]
        nxt: dict[int, tuple[float, str]] = {}

        def offer(state: int, value: float, text: str) -> None:
            cur = nxt.get(state)
            if cur is None or value > cur[0]:
                nxt[state] = (value, text)

        for state, (value, text) in states.items():
            if d_score >= 0:
                new_state = 0 if state == 0 else 2
                offer(new_state, value + d_score, text + d_char)
            if o_score >= 0 and state in (0, 2):
                offer(1, value + o_score, text + o_char)
        states = nxt
        if not states:
            return None
    if 2 not in states:
        return None
    value, text = states[2]
    total = value
    for i, ch in required.items():
        sc = slot_scores[i].get(ch, -1.0)
        if sc < 0:
            return None
        total += sc
    return total, text


def _best_math_expression(
    mask: np.ndarray, font: str, size: int, bold: bool, exact: bool = False
) -> tuple[float, str] | None:
    best: tuple[float, str] | None = None
    for slots in range(3, 9):
        slot_scores = _math_slot_scores(mask, font, size, bold, slots, exact=exact)
        variants: list[tuple[int, dict[int, str]]] = [(slots, {})]
        if slots >= 4:
            variants.append((slots - 1, {slots - 1: "="}))
        if slots >= 5:
            variants.append((slots - 2, {slots - 2: "=", slots - 1: "?"}))
        for prefix_len, required in variants:
            found = _math_expression_dp(slot_scores, prefix_len, required)
            if not found:
                continue
            total, raw = found
            score = total / slots
            if best is None or score > best[0]:
                # normalise spacing around operators, e.g. 90-9 -> 90 - 9
                display = re.sub(r"\s*([+-])\s*", r" \1 ", raw).strip()
                best = (score, display)
    return best


def evaluate_math_expression(expression: str) -> int:
    """Evaluate a validated digits and +/- expression (e.g. ``90 - 9``)."""
    if not re.fullmatch(r"[0-9]+(?:\s*[+-]\s*[0-9]+)+", expression):
        raise ValueError(f"not a math expression: {expression!r}")
    return int(eval(expression, {"__builtins__": {}}, {}))


