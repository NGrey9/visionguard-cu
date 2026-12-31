"""Pure-pixel Visual Set-of-Mark (SoM) UI element detector.

CRITICAL ARCHITECTURAL BOUNDARY:
This module operates STRICTLY on raw PNG/PIL pixel arrays (NumPy + OpenCV).
It NEVER touches the DOM, CSS selectors, HTML, or accessibility trees.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Sequence, Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont


@dataclass(frozen=True)
class MarkBox:
    """A candidate interactive UI button detected strictly from screenshot pixels."""

    mark_id: int
    x: int
    y: int
    w: int
    h: int

    @property
    def cx(self) -> int:
        return self.x + self.w // 2

    @property
    def cy(self) -> int:
        return self.y + self.h // 2

    @property
    def x2(self) -> int:
        return self.x + self.w

    @property
    def y2(self) -> int:
        return self.y + self.h

    def to_dict(self) -> dict:
        return {
            "mark_id": self.mark_id,
            "bbox": [self.x, self.y, self.w, self.h],
            "center": [self.cx, self.cy],
        }


def _iou(a: Tuple[int, int, int, int], b: Tuple[int, int, int, int]) -> float:
    ax1, ay1, aw, ah = a
    bx1, by1, bw, bh = b
    ax2, ay2 = ax1 + aw, ay1 + ah
    bx2, by2 = bx1 + bw, by1 + bh
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    if inter <= 0:
        return 0.0
    union = aw * ah + bw * bh - inter
    return inter / max(union, 1)


def _contains(outer: Tuple[int, int, int, int], inner: Tuple[int, int, int, int], pad: int = 4) -> bool:
    ox, oy, ow, oh = outer
    ix, iy, iw, ih = inner
    return (
        ix >= ox - pad
        and iy >= oy - pad
        and (ix + iw) <= (ox + ow + pad)
        and (iy + ih) <= (oy + oh + pad)
    )


def detect_button_marks(image: Image.Image) -> List[MarkBox]:
    """Detect rectangular button-like UI elements purely from screenshot pixels.

    Uses multi-channel edge detection + contour rectangularity + border contrast
    validation + non-maximum suppression. Returns top-to-bottom, left-to-right
    sorted MarkBoxes with 1-based mark IDs.
    """
    rgb = np.asarray(image.convert("RGB"))
    height, width = rgb.shape[:2]

    # Combine grayscale + per-channel Canny edges so colored borders on light/dark
    # surfaces are equally crisp without relying on hardcoded theme colors.
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    edges = cv2.Canny(gray, 50, 150)
    for ch in range(3):
        ch_edges = cv2.Canny(rgb[:, :, ch], 50, 150)
        edges = cv2.bitwise_or(edges, ch_edges)

    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel, iterations=1)

    contours, _ = cv2.findContours(closed, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)

    raw_boxes: List[Tuple[int, int, int, int]] = []
    for cnt in contours:
        x, y, w, h = cv2.boundingRect(cnt)
        # Button geometry bounds (viewport-proportional & pixel-safe)
        if not (75 <= w <= 220 and 28 <= h <= 54):
            continue
        aspect = w / float(h)
        if not (1.7 <= aspect <= 6.5):
            continue
        # Ignore outer viewport chrome margins
        if x < 10 or y < 60 or (x + w) > width - 10 or (y + h) > height - 10:
            continue

        # Rectangularity check: contour area or perimeter must trace a clean rectangle
        peri = cv2.arcLength(cnt, True)
        approx = cv2.approxPolyDP(cnt, 0.03 * peri, True)
        area = cv2.contourArea(cnt)
        rect_ratio = area / float(w * h)
        if rect_ratio < 0.78 or len(approx) > 10:
            continue

        # Verify distinct border contrast around all 4 sides of the button box
        pad_out = 3
        top_border = rgb[max(0, y - 1) : min(height, y + 3), x + 4 : x + w - 4]
        bot_border = rgb[max(0, y + h - 3) : min(height, y + h + 1), x + 4 : x + w - 4]
        outside_top = rgb[max(0, y - pad_out - 2) : max(1, y - 1), x + 4 : x + w - 4]
        if top_border.size == 0 or bot_border.size == 0 or outside_top.size == 0:
            continue

        border_diff = float(np.abs(top_border.mean(axis=(0, 1)) - outside_top.mean(axis=(0, 1))).mean())
        if border_diff < 18.0:
            continue

        # Ensure there is readable foreground/background contrast inside (text inside button)
        interior = gray[y + 4 : y + h - 4, x + 6 : x + w - 6]
        if interior.size == 0 or float(interior.std()) < 14.0:
            continue

        raw_boxes.append((x, y, w, h))

    # Deduplicate overlapping / nested border contours (keep the crisp outer rectangle)
    raw_boxes.sort(key=lambda b: b[2] * b[3], reverse=True)
    kept: List[Tuple[int, int, int, int]] = []
    for box in raw_boxes:
        if any(_iou(box, k) > 0.45 or _contains(k, box) for k in kept):
            continue
        kept.append(box)

    # Sort deterministically: top-to-bottom (row bands of 24px), then left-to-right
    kept.sort(key=lambda b: (b[1] // 24, b[0]))

    return [
        MarkBox(mark_id=idx + 1, x=x, y=y, w=w, h=h)
        for idx, (x, y, w, h) in enumerate(kept)
    ]


def _load_font(size: int) -> ImageFont.ImageFont:
    for name in ("arialbd.ttf", "DejaVuSans-Bold.ttf", "segoeui.ttf"):
        try:
            return ImageFont.truetype(name, size=size)
        except OSError:
            continue
    return ImageFont.load_default()


def render_annotated_image(
    image: Image.Image,
    marks: Sequence[MarkBox],
    highlight_mark_id: int | None = None,
) -> Image.Image:
    """Draw high-contrast Visual Set-of-Mark boxes and token-aligned numeric badges.

    Badge geometry (>= 34x26px) is sized to match VisionPsy2-850M's 32x32px
    effective visual token stride (patch_size=16, spatial_merge_size=2) so dense
    multi-card grids do not suffer sub-token digit aliasing.
    """
    canvas = image.convert("RGB").copy()
    draw = ImageDraw.Draw(canvas)
    font = _load_font(20)

    for m in marks:
        is_hl = highlight_mark_id is not None and m.mark_id == highlight_mark_id
        border_color = (220, 38, 38) if not is_hl else (234, 88, 12)
        badge_bg = (220, 38, 38) if not is_hl else (234, 88, 12)
        line_w = 3 if not is_hl else 4

        # Draw outer rectangle slightly outside button border so text stays untouched
        draw.rectangle(
            [m.x - 2, m.y - 2, m.x2 + 2, m.y2 + 2],
            outline=border_color,
            width=line_w,
        )

        # Place crisp 32px-token-aligned numeric badge right above the top-left corner
        label = str(m.mark_id)
        bbox = draw.textbbox((0, 0), label, font=font)
        tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
        bw, bh = max(34, tw + 14), max(26, th + 8)
        bx1 = max(2, m.x - 2)
        by1 = max(2, m.y - bh - 3)
        bx2 = bx1 + bw
        by2 = by1 + bh

        draw.rectangle([bx1, by1, bx2, by2], fill=badge_bg, outline=(255, 255, 255), width=2)
        tx = bx1 + (bw - tw) // 2 - bbox[0]
        ty = by1 + (bh - th) // 2 - bbox[1]
        draw.text((tx, ty), label, fill=(255, 255, 255), font=font)

    return canvas


def crop_mark_context(
    annotated_image: Image.Image,
    mark: MarkBox,
    pad_x: int = 560,
    pad_y: int = 95,
) -> Image.Image:
    """Pure-pixel context crop around a candidate mark for focused VLM verification.

    Captures the full surrounding invoice row or card purely by pixel geometry,
    ensuring the invoice ID, vendor name, amount, and highlighted button box are
    all clearly readable at native resolution.
    """
    w, h = annotated_image.size
    x1 = max(0, mark.x - pad_x)
    y1 = max(0, mark.y - pad_y)
    x2 = min(w, mark.x2 + pad_x)
    y2 = min(h, mark.y2 + pad_y)
    return annotated_image.crop((x1, y1, x2, y2))
