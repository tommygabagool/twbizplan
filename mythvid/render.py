"""Assemble the video with MoviePy (frames) + FFmpeg (H.264/AAC), and make the thumbnail."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
from PIL import Image

from . import log
from .captions import TextImage, caption_image, composite, in_safe_zone, title_images, title_in_safe_zone
from .config import FPS, H, W, Episode
from .visuals import Embers, ShotRenderer, Snow, brighten, flicker_gain, punch_flash, punch_zoom, vignette


def _smooth(x: float) -> float:
    x = min(max(x, 0.0), 1.0)
    return x * x * (3 - 2 * x)


def build_layers(ep: Episode, images: list[dict], shots: list[dict], chunks: list[dict], T: float):
    xf = float(ep.cfg["timing"]["crossfade"])
    renderers = []
    for spec, img, s in zip(ep.shots, images, shots):
        vis0, vis1 = max(0.0, s["start"] - xf / 2), min(T, s["end"] + xf / 2)
        r = ShotRenderer(img["path"], spec.motion, spec.focus, spec.crop, spec.fit, vis1 - vis0, spec.speed)
        renderers.append((vis0, vis1, r))
        if r.upscale > 2.2:
            log(f"  note: shot {s['index']} is upscaled {r.upscale:.1f}x — a higher-resolution image would look sharper")
    caps = [(c["start"], c["end"], caption_image(c["text"], ep.cfg["captions"])) for c in chunks]
    titles = title_images(ep.cfg["title"], ep.cfg["subtitle"], ep.cfg.get("title_style"), ep.cfg.get("title_lines"))
    return renderers, caps, titles


def make_frame_fn(ep: Episode, renderers, caps, titles, shots, T: float):
    xf = float(ep.cfg["timing"]["crossfade"])
    vig = vignette()
    title_end = float(ep.cfg["timing"]["title_seconds"])
    cuts = [s["start"] for s in shots[1:]]
    specs = ep.shots
    snow = Snow() if any(sp.snow for sp in specs) else None
    embers = Embers() if any(sp.embers for sp in specs) else None

    def shot_frame(i: int, v0: float, v1: float, r: ShotRenderer, t: float) -> np.ndarray:
        pt = shots[i].get("punch_t")
        img = r.frame((t - v0) / max(1e-6, v1 - v0), punch_zoom(t, pt))
        gain = punch_flash(t, pt) * (flicker_gain(t) if specs[i].flicker else 1.0)
        return brighten(img, gain)

    def frame_at(t: float) -> np.ndarray:
        t = min(max(t, 0.0), T - 1e-3)
        active = [(i, v0, v1, r) for i, (v0, v1, r) in enumerate(renderers) if v0 <= t < v1 or (i == len(renderers) - 1 and t >= v0)]
        if len(active) == 1:
            i, v0, v1, r = active[0]
            img = shot_frame(i, v0, v1, r, t)
            snowy, fiery = float(specs[i].snow), float(specs[i].embers)
        else:
            (i, a0, a1, ra), (j, b0, b1, rb) = active[0], active[-1]
            cut = cuts[i]
            alpha = _smooth((t - (cut - xf / 2)) / xf)
            fa = shot_frame(i, a0, a1, ra, t).astype(np.float32)
            fb = shot_frame(j, b0, b1, rb, t).astype(np.float32)
            img = (fa * (1 - alpha) + fb * alpha).astype(np.uint8)
            snowy = float(specs[i].snow) * (1 - alpha) + float(specs[j].snow) * alpha
            fiery = float(specs[i].embers) * (1 - alpha) + float(specs[j].embers) * alpha
        if snow is not None:
            img = snow.apply(img, t, snowy)
        if embers is not None:
            img = embers.apply(img, t, fiery)
        img = (img.astype(np.uint16) * vig // 255).astype(np.uint8)
        if t < title_end:
            a = 1.0 if t < title_end - 0.45 else (title_end - t) / 0.45
            for ti in titles:
                composite(img, ti, a)
        for c0, c1, ci in reversed(caps):
            if c0 <= t < c1:
                composite(img, ci)
                break
        return img

    return frame_at


def render_video(ep: Episode, images, shots, chunks, T: float, mix_wav: Path) -> dict:
    from moviepy import AudioFileClip, VideoClip

    log("Preparing shots and captions…")
    renderers, caps, titles = build_layers(ep, images, shots, chunks, T)
    frame_at = make_frame_fn(ep, renderers, caps, titles, shots, T)
    clip = VideoClip(frame_function=frame_at, duration=T).with_fps(FPS)
    audio = AudioFileClip(str(mix_wav))
    if audio.duration > T + 1e-3:  # the mix is normally exactly T long; MoviePy rejects an end time equal to it
        audio = audio.subclipped(0, T)
    clip = clip.with_audio(audio)
    tmp = ep.cache / f"{ep.slug}.render.mp4"
    log(f"Rendering {T:.2f}s at {W}x{H}, {FPS} fps (MoviePy -> FFmpeg libx264/aac)…")
    clip.write_videofile(
        str(tmp), fps=FPS, codec="libx264", audio_codec="aac", audio_bitrate="192k", audio_fps=48000,
        preset="medium", threads=4, pixel_format="yuv420p", logger=None,
        # CRF 18 with a 6 Mbit/s ceiling: detailed engravings otherwise balloon past TikTok's 72 MB app
        # upload limit, and TikTok re-encodes to a lower rate anyway
        ffmpeg_params=["-crf", "18", "-maxrate", "6M", "-bufsize", "12M", "-profile:v", "high", "-level:v", "4.2",
                       "-movflags", "+faststart", "-g", str(FPS * 2)],
    )
    audio.close()
    clip.close()
    shutil.move(str(tmp), ep.mp4)

    layout = {
        "duration": T,
        "shots": shots,
        "captions": [{"text": c["text"], "start": c["start"], "end": c["end"], "box": ci.box,
                      "font_px": ci.font_px, "stroke_px": ci.stroke_px, "lines": ci.lines,
                      "safe": in_safe_zone(ci.box)} for c, (_, _, ci) in zip(chunks, caps)],
        "titles": [{"box": ti.box, "font_px": ti.font_px, "safe": title_in_safe_zone(ti.box)} for ti in titles],
        "title_seconds": float(ep.cfg["timing"]["title_seconds"]),
        "upscale": [round(r.upscale, 2) for _, _, r in renderers],
    }
    (ep.out / "layout.json").write_text(json.dumps(layout, indent=1))
    log(f"Video written: {ep.mp4}")
    return layout


def make_thumbnail(ep: Episode, images: list[dict]) -> Path:
    """1080x1920 JPEG: a strong still with the title, kept inside the centre 3:4 area of the profile grid."""
    tc = ep.cfg["thumbnail"]
    k = max(1, int(tc.get("shot", 1))) - 1
    spec, img = ep.shots[k], images[k]
    focus = tuple(tc.get("focus") or spec.focus)
    zoom = float(tc.get("zoom", 1.12))
    # a "zoom_in" renderer lasting zoom-1 / ZOOM_RATE seconds ends exactly at the requested zoom
    r = ShotRenderer(img["path"], "zoom_in", focus, spec.crop, spec.fit, max(0.0, zoom - 1.0) / 0.022)
    frame = r.frame(1.0)
    frame = (frame.astype(np.uint16) * vignette(0.45) // 255).astype(np.uint8)
    # darken the upper part a little so the title pops
    grad = np.clip(1.0 - 0.5 * np.exp(-((np.arange(H) - 560) / 480.0) ** 2), 0, 1).astype(np.float32)
    frame = (frame.astype(np.float32) * grad[:, None, None]).astype(np.uint8)
    for ti in title_images(ep.cfg["title"], ep.cfg["subtitle"], ep.cfg.get("title_style"), ep.cfg.get("title_lines")):
        composite(frame, ti)
    out = ep.out / "thumbnail.jpg"
    Image.fromarray(frame).save(out, quality=92)
    log(f"Thumbnail written: {out}")
    return out
