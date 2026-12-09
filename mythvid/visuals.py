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

    def frame(self, p: float, zoom: float = 1.0) -> np.ndarray:
        """The shot at progress p (0–1); zoom > 1 tightens the framing about its centre (a punch-in)."""
        e = _ease(min(max(p, 0.0), 1.0))
        x, y, w, h = (a + (b - a) * e for a, b in zip(self.r0, self.r1))
        if zoom != 1.0:
            cx, cy = x + w / 2, y + h / 2
            w, h = w / zoom, h / zoom
            x, y = cx - w / 2, cy - h / 2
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


# --------------------------------------------------------------------------- effects

PUNCH_ZOOM = 0.10  # a punch-in tightens the framing by 10%...
PUNCH_TIME = 0.22  # ...over this many seconds, then holds
PUNCH_FLASH = 0.10  # and the frame brightens by up to 10%, fading in a quarter of a second


def punch_zoom(t: float, pt: float | None) -> float:
    """Extra zoom for a punch-in at time pt (ease-out, then hold)."""
    if pt is None or t < pt:
        return 1.0
    x = min(1.0, (t - pt) / PUNCH_TIME)
    return 1.0 + PUNCH_ZOOM * (1 - (1 - x) ** 3)


def punch_flash(t: float, pt: float | None) -> float:
    if pt is None or t < pt:
        return 1.0
    return 1.0 + PUNCH_FLASH * float(np.exp(-(t - pt) / 0.09))


def flicker_gain(t: float, amount: float = 0.07) -> float:
    """Firelight: a slow, irregular swell in brightness (a few overlapping sines, so it never visibly repeats)."""
    w = (0.5 * np.sin(2 * np.pi * 0.9 * t) + 0.3 * np.sin(2 * np.pi * 2.3 * t + 1.1)
         + 0.2 * np.sin(2 * np.pi * 5.7 * t + 2.3))
    return 1.0 + amount * float(w)


def brighten(img: np.ndarray, gain: float) -> np.ndarray:
    return img if abs(gain - 1.0) < 1e-3 else cv2.convertScaleAbs(img, alpha=gain)


class Snow:
    """Falling snow in three depths (far, mid, near) that drift and sway at different speeds: parallax.

    Each depth is one seamless W x H tile of soft flakes, drawn once; a frame just slides a window over it."""

    LAYERS = (  # count, radius range (px), opacity range, fall speed (px/s), sway (px), blur sigma
        (420, (1.1, 2.1), (0.35, 0.60), 70.0, 12.0, 0.6),
        (150, (2.4, 3.8), (0.55, 0.85), 135.0, 22.0, 1.0),
        (26, (6.0, 10.0), (0.40, 0.60), 270.0, 40.0, 3.5),
    )

    def __init__(self, seed: int = 7):
        rng = np.random.default_rng(seed)
        self.tiles, self.motion = [], []
        for n, (r0, r1), (a0, a1), speed, sway, blur in self.LAYERS:
            tile = np.zeros((H, W), np.float32)
            for _ in range(n):
                x, y = rng.uniform(0, W), rng.uniform(0, H)
                r, a = rng.uniform(r0, r1), rng.uniform(a0, a1)
                for dx in (-W, 0, W):  # draw across the edges so the tile wraps seamlessly
                    for dy in (-H, 0, H):
                        cx, cy = x + dx, y + dy
                        if -2 * r1 < cx < W + 2 * r1 and -2 * r1 < cy < H + 2 * r1:
                            cv2.circle(tile, (int(round(cx * 4)), int(round(cy * 4))), int(round(r * 4)), a,
                                       -1, cv2.LINE_AA, shift=2)
            tile = cv2.GaussianBlur(tile, (0, 0), blur, borderType=cv2.BORDER_REFLECT)
            tile = np.clip(tile * 255, 0, 255).astype(np.uint8)
            self.tiles.append(np.tile(tile, (2, 2)))  # 2H x 2W: any H x W window is one slice
            self.motion.append((speed, sway, rng.uniform(5.0, 8.0), rng.uniform(0, 2 * np.pi), rng.uniform(-14, 14)))

    RISE = False  # particles fall (snow); Embers rise

    def _layer(self, k: int, t: float) -> np.ndarray:
        tex, (speed, sway, period, phase, drift) = self.tiles[k], self.motion[k]
        dy = (speed * t) % H
        dx = (sway * np.sin(2 * np.pi * t / period + phase) + drift * t) % W
        y0 = int(dy % H) if self.RISE else int((H - dy) % H)
        x0 = int((W - dx) % W)
        return tex[y0 : y0 + H, x0 : x0 + W]

    def alpha(self, t: float) -> np.ndarray:
        inv = None
        for k in range(len(self.tiles)):
            a = 255 - self._layer(k, t).astype(np.uint16)
            inv = a if inv is None else inv * a // 255
        return 255 - inv  # uint16, 0–255

    def apply(self, img: np.ndarray, t: float, strength: float = 1.0) -> np.ndarray:
        if strength <= 0.01:
            return img
        a = self.alpha(t)
        if strength < 0.99:
            a = (a * strength).astype(np.uint16)
        x = img.astype(np.uint16)
        return (x + (255 - x) * a[:, :, None] // 255).astype(np.uint8)


class Embers(Snow):
    """Sparks rising from torches below the frame: warm, glowing, twinkling, in three depths (parallax).

    Each spark is a pale-gold core in an orange halo. They are brightest near the bottom of the frame and
    fade as they rise, so they read as coming off a fire just out of shot. Blended with "screen", so they
    glow on dark scenes and stay subtle on bright ones."""

    RISE = True
    LAYERS = (  # count, radius range (px), opacity range, rise speed (px/s), sway (px), blur sigma
        (70, (1.6, 2.6), (0.75, 1.0), 95.0, 20.0, 0.8),
        (34, (2.8, 4.2), (0.80, 1.0), 165.0, 34.0, 1.2),
        (8, (9.0, 14.0), (0.22, 0.34), 250.0, 50.0, 5.0),
    )
    CORE = np.array([255, 226, 160], np.float32) / 255.0  # RGB: pale gold
    HALO = np.array([255, 120, 40], np.float32) / 255.0  # RGB: hot orange

    def __init__(self, seed: int = 13):
        super().__init__(seed)
        # a soft halo around every spark: the same tile, blurred wide
        self.halos = [cv2.GaussianBlur(tex[:H, :W], (0, 0), 7.0, borderType=cv2.BORDER_WRAP) for tex in self.tiles]
        self.halos = [np.tile(np.clip(h.astype(np.float32) * 3.2, 0, 255).astype(np.uint8), (2, 2)) for h in self.halos]
        y = np.linspace(0.0, 1.0, H, dtype=np.float32)[:, None]
        self.fade = (0.12 + 0.88 * y ** 1.3) / 255.0  # dim at the top of the frame, full at the bottom
        rng = np.random.default_rng(seed + 1)
        self.twinkle = [(rng.uniform(1.3, 2.6), rng.uniform(0, 2 * np.pi)) for _ in self.LAYERS]

    def _slide(self, tex: np.ndarray, k: int, t: float) -> np.ndarray:
        speed, sway, period, phase, drift = self.motion[k]
        y0 = int((speed * t) % H)
        x0 = int((W - (sway * np.sin(2 * np.pi * t / period + phase) + drift * t) % W) % W)
        return tex[y0 : y0 + H, x0 : x0 + W]

    def apply(self, img: np.ndarray, t: float, strength: float = 1.0) -> np.ndarray:
        if strength <= 0.01:
            return img
        core = np.zeros((H, W), np.float32)
        halo = np.zeros((H, W), np.float32)
        for k, (freq, ph) in enumerate(self.twinkle):
            pulse = 0.65 + 0.35 * np.sin(2 * np.pi * freq * t + ph)  # each depth pulses at its own rate
            core += self._slide(self.tiles[k], k, t) * pulse
            halo += self._slide(self.halos[k], k, t) * pulse
        f = self.fade * strength
        c = np.minimum(core * f, 1.0)[:, :, None]
        h = np.minimum(halo * f, 1.0)[:, :, None]
        keep = (1.0 - c * self.CORE) * (1.0 - h * self.HALO)  # screen blend of both
        out = 255.0 - (255.0 - img.astype(np.float32)) * keep
        return out.astype(np.uint8)
