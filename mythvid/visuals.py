"""Still images -> moving shots: Ken Burns zoom/pan with sub-pixel smooth framing."""

from __future__ import annotations

import cv2
import numpy as np
from PIL import Image, ImageFilter, ImageOps

from .config import H, W

Image.MAX_IMAGE_PIXELS = 400_000_000  # scroll scans are huge but trusted (Commons)

ZOOM_RATE = 0.022  # zoom change per second (2.2%/s)
PAN_SPEED = 40.0  # output pixels per second


def load_rgb(path) -> Image.Image:
    im = ImageOps.exif_transpose(Image.open(path))
    if im.mode in ("RGBA", "LA", "P"):
        im = im.convert("RGBA")
        bg = Image.new("RGBA", im.size, (20, 18, 16, 255))
        bg.alpha_composite(im)
        im = bg
    return im.convert("RGB")


def _ease(p: float) -> float:
    s = p * p * (3 - 2 * p)
    return 0.6 * p + 0.4 * s  # mostly linear, softened at the ends


def _fit_rect(cw: float, ch: float, zoom: float, fx: float, fy: float) -> tuple[float, float, float, float]:
    """A 9:16 window covering 1/zoom of the largest such window, centred on (fx, fy) and clamped."""
    if cw / ch > W / H:
        bh, bw = ch, ch * W / H
    else:
        bw, bh = cw, cw * H / W
    w, h = bw / zoom, bh / zoom
    x = min(max(fx * cw - w / 2, 0), cw - w)
    y = min(max(fy * ch - h / 2, 0), ch - h)
    return x, y, w, h


class ShotRenderer:
    """Renders one still as a moving shot over its visible duration."""

    def __init__(self, path, motion: str, focus, crop, fit: str, duration: float, speed: float = 1.0):
        im = load_rgb(path)
        if crop:
            x0, y0, x1, y1 = crop
            im = im.crop((round(x0 * im.width), round(y0 * im.height), round(x1 * im.width), round(y1 * im.height)))
        if fit == "contain":
            im = self._contain_canvas(im)
        self.src_size = im.size
        cw, ch = im.size
        fx, fy = focus
        dz = float(np.clip(ZOOM_RATE * speed * duration, 0.06, 0.16 * max(1.0, speed)))
        if motion in ("pan_left", "pan_right", "pan_up", "pan_down"):
            z = 1.08
            x, y, w, h = _fit_rect(cw, ch, z, fx, fy)
            travel_out = PAN_SPEED * speed * duration  # in output pixels
            if motion in ("pan_left", "pan_right"):
                avail = cw - w
                travel = min(avail, travel_out * w / W)
                if travel < 0.02 * w:  # not wide enough to pan: zoom instead
                    motion = "zoom_in"
                else:
                    cx = min(max(fx * cw - w / 2, travel / 2), cw - w - travel / 2)
                    a, b = cx + travel / 2, cx - travel / 2  # window moves left
                    if motion == "pan_right":
                        a, b = b, a
                    self.r0, self.r1 = (a, y, w, h), (b, y, w, h)
            else:
                avail = ch - h
                travel = min(avail, travel_out * h / H)
                if travel < 0.02 * h:
                    motion = "zoom_in"
                else:
                    cy = min(max(fy * ch - h / 2, travel / 2), ch - h - travel / 2)
                    a, b = cy + travel / 2, cy - travel / 2  # window moves up
                    if motion == "pan_down":
                        a, b = b, a
                    self.r0, self.r1 = (x, a, w, h), (x, b, w, h)
        if motion in ("zoom_in", "zoom_out"):
            wide = _fit_rect(cw, ch, 1.0, fx, fy)
            close = _fit_rect(cw, ch, 1.0 + dz, fx, fy)
            self.r0, self.r1 = (wide, close) if motion == "zoom_in" else (close, wide)
        self.motion = motion

        # crop to the area the camera visits, then scale so the closest framing is ~1:1 with the output
        xs = [self.r0[0], self.r1[0], self.r0[0] + self.r0[2], self.r1[0] + self.r1[2]]
        ys = [self.r0[1], self.r1[1], self.r0[1] + self.r0[3], self.r1[1] + self.r1[3]]
        bx0, by0 = max(0, int(min(xs)) - 2), max(0, int(min(ys)) - 2)
        bx1, by1 = min(cw, int(np.ceil(max(xs))) + 2), min(ch, int(np.ceil(max(ys))) + 2)
        region = im.crop((bx0, by0, bx1, by1))
        min_w = min(self.r0[2], self.r1[2])
        scale = W / min_w
        self.upscale = scale
        new_size = (max(1, round(region.width * scale)), max(1, round(region.height * scale)))
        region = region.resize(new_size, Image.LANCZOS)
        if scale > 1.6:  # big upscale: a touch of sharpening keeps brush lines crisp
            region = region.filter(ImageFilter.UnsharpMask(radius=2, percent=60, threshold=2))
        self.canvas = np.ascontiguousarray(np.array(region))
        self.r0 = tuple(v * scale for v in (self.r0[0] - bx0, self.r0[1] - by0, self.r0[2], self.r0[3]))
        self.r1 = tuple(v * scale for v in (self.r1[0] - bx0, self.r1[1] - by0, self.r1[2], self.r1[3]))

    @staticmethod
    def _contain_canvas(im: Image.Image) -> Image.Image:
        """Whole image on a blurred, darkened copy of itself (for art that shouldn't be cropped)."""
        cw = 2160
        chh = cw * H // W
        bg = ImageOps.fit(im, (cw, chh), Image.LANCZOS).filter(ImageFilter.GaussianBlur(40))
        bg = Image.blend(bg, Image.new("RGB", bg.size, (0, 0, 0)), 0.55)
        fg = im.copy()
        fg.thumbnail((int(cw * 0.94), int(chh * 0.62)), Image.LANCZOS)
        if fg.width < int(cw * 0.94) and fg.height < int(chh * 0.62):
            r = min(cw * 0.94 / fg.width, chh * 0.62 / fg.height)
            fg = fg.resize((int(fg.width * r), int(fg.height * r)), Image.LANCZOS)
        bg.paste(fg, ((cw - fg.width) // 2, int(chh * 0.42) - fg.height // 2))
        return bg

    def frame(self, p: float) -> np.ndarray:
        e = _ease(min(max(p, 0.0), 1.0))
        x, y, w, h = (a + (b - a) * e for a, b in zip(self.r0, self.r1))
        sx, sy = w / W, h / H
        m = np.array([[sx, 0, x + 0.5 * sx - 0.5], [0, sy, y + 0.5 * sy - 0.5]], dtype=np.float64)
        return cv2.warpAffine(self.canvas, m, (W, H), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                              borderMode=cv2.BORDER_REPLICATE)


def vignette(strength: float = 0.30) -> np.ndarray:
    """uint8 multiplier (H x W x 3): 255 in the middle, darker towards the edges."""
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    nx, ny = (xx - W / 2) / (W / 2), (yy - H / 2) / (H / 2)
    r = np.sqrt(nx ** 2 * 0.9 + ny ** 2 * 0.75)
    v = 1.0 - strength * np.clip(r - 0.35, 0, None) ** 1.6
    v = np.clip(v, 0, 1)
    return np.repeat((v * 255).astype(np.uint8)[:, :, None], 3, axis=2)
