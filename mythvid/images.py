"""Resolve each shot to a local image (Commons download, PDF page, or own file) and write credits.txt."""

from __future__ import annotations

import datetime as dt
import hashlib
from pathlib import Path

from PIL import Image

from . import log
from .commons import CommonsClient, LicenseError, needed_width, normalize_title
from .config import Episode


def pdf_page_image(pdf: Path, page: int, out_dir: Path) -> Path:
    """Extract the scan image of one page (1-based) from a PDF, without re-encoding when possible."""
    out_dir.mkdir(parents=True, exist_ok=True)
    key = hashlib.sha1(f"{pdf.name}:{page}".encode()).hexdigest()[:16]
    for ext in (".jpg", ".png"):
        if (out_dir / f"{key}{ext}").exists():
            return out_dir / f"{key}{ext}"
    from pypdf import PdfReader

    reader = PdfReader(str(pdf))
    if not 1 <= page <= len(reader.pages):
        raise ValueError(f"{pdf.name} has {len(reader.pages)} pages; page {page} doesn't exist")
    imgs = list(reader.pages[page - 1].images)
    if not imgs:
        raise ValueError(f"page {page} of {pdf.name} has no embedded image")
    best = max(imgs, key=lambda im: im.image.width * im.image.height)
    if best.data[:3] == b"\xff\xd8\xff":  # embedded JPEG: keep the original bytes
        dest = out_dir / f"{key}.jpg"
        dest.write_bytes(best.data)
    else:
        dest = out_dir / f"{key}.png"
        best.image.convert("RGB").save(dest)
    return dest


def prepare_images(ep: Episode) -> list[dict]:
    cc = CommonsClient()
    remote = [s.image for s in ep.shots if s.image.lower().startswith("file:")]
    infos = cc.file_info(remote) if remote else {}
    out = []
    for s in ep.shots:
        if s.image.lower().startswith("file:"):
            info = infos[normalize_title(s.image)]
            if not info.license_ok:
                raise LicenseError(f"shot {s.index}: {info.title} is '{info.license_short}', "
                                   "not public domain or CC0 — pick another image")
            if s.download:  # same scan, fetched from the holding library; license comes from Commons
                path, used = cc.fetch_url(s.download, ep.cache / "images")
                used = f"{used} (same scan as the Commons file above)"
            elif info.mime == "application/pdf" or s.page:
                if not s.page:
                    raise ValueError(f"shot {s.index}: {info.title} is a PDF; add 'page: N'")
                pdf, _ = cc.download_original(info)
                path = pdf_page_image(pdf, s.page, ep.cache / "pages")
                used = f"{info.original_url} (PDF page {s.page})"
            else:
                path, used = cc.download(info, needed_width(info, s.crop), ep.cache / "images")
            with Image.open(path) as im:
                size = im.size
            out.append({
                "index": s.index, "path": str(path), "size": size, "source": "commons",
                "title": info.title, "page_url": info.page_url, "image_url": used,
                "license": info.license_short or info.license_code, "license_url": info.license_url,
                "artist": info.artist, "date": info.date, "object": info.object_name or info.description[:120],
                "why": s.why,
            })
        else:
            path = (ep.dir / s.image).resolve()
            if not path.exists():
                raise FileNotFoundError(f"shot {s.index}: {path} not found")
            with Image.open(path) as im:
                size = im.size
            out.append({
                "index": s.index, "path": str(path), "size": size, "source": "local", "title": s.image,
                "page_url": "", "image_url": s.image, "license": s.license, "license_url": "",
                "artist": s.credit, "date": "", "object": s.credit, "why": s.why,
            })
        log(f"  shot {s.index:>2}: {Path(out[-1]['title']).name[:60]}  {size[0]}x{size[1]}  [{out[-1]['license']}]")
    return out


def _mmss(t: float) -> str:
    return f"{int(t // 60):02d}:{t % 60:04.1f}"


def write_credits(ep: Episode, images: list[dict], shots: list[dict], voice: dict, audio_info: dict) -> Path:
    c = ep.cfg
    lines = [
        f"{c['title']}" + (f" — {c['subtitle']}" if c.get("subtitle") else ""),
        f"Episode: {ep.slug}    Credits generated {dt.date.today().isoformat()} by make_video.py",
        "",
        "STORY SOURCES (narration is presented as legend; see script.md for which source backs each beat)",
    ]
    lines += [f"- {s}" for s in c.get("sources", [])] or ["- (none listed)"]
    lines += ["", "IMAGES (public domain or CC0 only; verified against Wikimedia Commons license metadata)"]
    for img, sh in zip(images, shots):
        lines.append(f"{img['index']:02d}  {_mmss(sh['start'])}–{_mmss(sh['end'])}  {img['object'] or img['title']}")
        if img["artist"] or img["date"]:
            lines.append(f"    Artist/date: {img['artist'] or 'unknown'}; {img['date'] or 'n.d.'}")
        if img["page_url"]:
            lines.append(f"    File page:   {img['page_url']}")
        lines.append(f"    Image URL:   {img['image_url']}")
        lines.append(f"    License:     {img['license']}" + (f" ({img['license_url']})" if img["license_url"] else ""))
        if img["why"]:
            lines.append(f"    Used for:    {img['why']}")
    lines += [
        "",
        "VOICE",
        f"- Narration: {voice['provider_desc']}, speed {voice['speed']}.",
        "",
        "AUDIO",
        f"- Voice treatment: {audio_info.get('voice_fx', 'dry')}.",
        f"- Ambient bed: {audio_info.get('ambient')}. No music or third-party recordings.",
        "",
        "FONTS",
        "- Inter (SIL Open Font License 1.1); Cinzel (SIL Open Font License 1.1).",
        "",
        "TOOLS",
        "- Word timings: faster-whisper (MIT). Video: MoviePy (MIT) + FFmpeg.",
    ]
    path = ep.dir / "credits.txt"
    path.write_text("\n".join(lines) + "\n")
    return path
