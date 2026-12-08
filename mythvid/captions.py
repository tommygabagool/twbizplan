"""Caption and title images (bold white, black outline) placed inside TikTok's safe zone."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from .config import H, W

FONTS = Path(__file__).parent / "fonts"
CAPTION_FONT = FONTS / "Inter-Black.otf"
TITLE_FONT = FONTS / "Cinzel-Variable.ttf"

# TikTok overlays: right-hand button rail (~15% of width) and caption/username block (~bottom 20%).
# The top ~8% holds the Following / For You tabs.
SAFE_RIGHT = int(W * 0.85)  # 918
SAFE_BOTTOM = int(H * 0.80)  # 1536
SAFE_TOP = int(H * 0.08)  # 153
SAFE_LEFT = int(W * 0.04)  # 43
CENTER_X = W // 2
MAX_TEXT_W = 2 * (SAFE_RIGHT - 24 - CENTER_X)  # 708: centred text never reaches the right rail


@dataclass
class TextImage:
    rgba: np.ndarray  # H x W x 4 uint8, premultiplied later
    x: int  # top-left in the frame
    y: int
    box: tuple[int, int, int, int]  # ink bbox in frame coords (x0, y0, x1, y1), stroke included
    font_px: int
    stroke_px: int
    lines: int


def _font(path: Path, size: int, weight: int | None = None) -> ImageFont.FreeTypeFont:
    f = ImageFont.truetype(str(path), size)
    if weight is not None:
        try:
            f.set_variation_by_axes([weight])
        except Exception:
            pass
    return f


def _wrap(text: str, font: ImageFont.FreeTypeFont, stroke: int, max_w: int, max_lines: int) -> list[str] | None:
    words = text.split()

    def width(s: str) -> int:
        b = font.getbbox(s, stroke_width=stroke)
        return b[2] - b[0]

    if width(text) <= max_w:
        return [text]
    if max_lines < 2 or len(words) < 2:
        return None
    best = None
    for k in range(1, len(words)):  # most balanced two-line split that fits
        a, b = " ".join(words[:k]), " ".join(words[k:])
        wa, wb = width(a), width(b)
        if wa <= max_w and wb <= max_w:
            score = abs(wa - wb)
            if best is None or score < best[0]:
                best = (score, [a, b])
    return best[1] if best else None


def render_text(text: str, font_path: Path, size: int, stroke: int, center: tuple[int, int],
                max_w: int = MAX_TEXT_W, max_lines: int = 2, weight: int | None = None,
                fill=(255, 255, 255), shadow: bool = True, line_gap: float = 1.06,
                anchor: str = "center") -> TextImage:
    """Render text centred at `center` (or with its top at center[1] if anchor='top')."""
    while True:
        font = _font(font_path, size, weight)
        lines = _wrap(text, font, stroke, max_w, max_lines)
        if lines is not None or size <= 40:
            break
        size -= 4
        stroke = max(5, round(stroke * 0.95))
    lines = lines or [text]
    asc, desc = font.getmetrics()
    lh = int((asc + desc) * line_gap)
    pad = stroke + 24
    widths = [font.getbbox(ln, stroke_width=stroke)[2] - font.getbbox(ln, stroke_width=stroke)[0] for ln in lines]
    cw, ch = max(widths) + 2 * pad, lh * len(lines) + 2 * pad
    canvas = Image.new("RGBA", (cw, ch), (0, 0, 0, 0))
    d = ImageDraw.Draw(canvas)
    for i, ln in enumerate(lines):
        d.text((cw // 2, pad + i * lh + lh // 2), ln, font=font, fill=fill + (255,), anchor="mm",
               stroke_width=stroke, stroke_fill=(0, 0, 0, 255))
    if shadow:
        sh = Image.new("RGBA", canvas.size, (0, 0, 0, 0))
        sh.putalpha(canvas.getchannel("A").filter(ImageFilter.GaussianBlur(7)).point(lambda a: int(a * 0.55)))
        base = Image.new("RGBA", canvas.size, (0, 0, 0, 0))
        base.alpha_composite(sh, (0, 5))
        base.alpha_composite(canvas)
        canvas = base
    arr = np.array(canvas)
    x = center[0] - cw // 2
    y = center[1] - ch // 2 if anchor == "center" else center[1] - pad
    ys, xs = np.where(arr[:, :, 3] > 24)
    box = (x + int(xs.min()), y + int(ys.min()), x + int(xs.max()) + 1, y + int(ys.max()) + 1)
    return TextImage(arr, x, y, box, size, stroke, len(lines))


def caption_image(text: str, cfg: dict) -> TextImage:
    t = text.upper() if cfg.get("uppercase", True) else text
    return render_text(t, CAPTION_FONT, int(cfg["font_size"]), int(cfg["stroke"]), (CENTER_X, int(cfg["center_y"])))


def title_images(title: str, subtitle: str) -> list[TextImage]:
    out = []
    if title:
        out.append(render_text(title.upper(), TITLE_FONT, 116, 8, (CENTER_X, 300), weight=900, max_lines=2,
                               anchor="top", line_gap=1.0))
    if subtitle:
        top = (out[-1].box[3] + 22) if out else 300
        out.append(render_text(subtitle, TITLE_FONT, 50, 6, (CENTER_X, top), weight=700, max_lines=2,
                               anchor="top", line_gap=1.05))
    return out


def composite(frame: np.ndarray, ti: TextImage, alpha: float = 1.0) -> None:
    """Alpha-blend a TextImage onto an RGB uint8 frame in place."""
    if alpha <= 0:
        return
    h, w = ti.rgba.shape[:2]
    x0, y0 = max(ti.x, 0), max(ti.y, 0)
    x1, y1 = min(ti.x + w, frame.shape[1]), min(ti.y + h, frame.shape[0])
    if x1 <= x0 or y1 <= y0:
        return
    src = ti.rgba[y0 - ti.y : y1 - ti.y, x0 - ti.x : x1 - ti.x].astype(np.float32)
    a = src[:, :, 3:4] * (alpha / 255.0)
    dst = frame[y0:y1, x0:x1].astype(np.float32)
    frame[y0:y1, x0:x1] = (src[:, :, :3] * a + dst * (1 - a)).astype(np.uint8)


def in_safe_zone(box: tuple[int, int, int, int]) -> bool:
    x0, y0, x1, y1 = box
    return x0 >= SAFE_LEFT and x1 <= SAFE_RIGHT and y0 >= SAFE_TOP and y1 <= SAFE_BOTTOM
