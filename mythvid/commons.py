"""Wikimedia Commons client: search, license-checked metadata and cached downloads.

Wikimedia rate-limits anonymous API traffic per IP. This client:
  * batches metadata lookups (up to 50 files per API call),
  * waits out every HTTP 429 using the server's Retry-After header,
  * caches metadata and images on disk, so re-rendering costs no requests,
  * accepts only public-domain or CC0 files.

Optional environment variables:
  MYTHVID_CONTACT   an email or URL to put in the User-Agent (Wikimedia asks bots for one)
  WIKIMEDIA_TOKEN   an OAuth 2.0 access token; authenticated clients get much higher limits
"""

from __future__ import annotations

import hashlib
import html
import json
import math
import os
import re
import time
import urllib.parse
from dataclasses import asdict, dataclass
from pathlib import Path

import requests

from . import cache_root, log

API = "https://commons.wikimedia.org/w/api.php"
EXTMETA_FIELDS = (
    "ObjectName|Artist|DateTimeOriginal|Credit|LicenseShortName|LicenseUrl|License|"
    "UsageTerms|Copyrighted|AttributionRequired|ImageDescription"
)


class LicenseError(RuntimeError):
    pass


# widths Wikimedia pre-renders and serves to anonymous clients
THUMB_STEPS = (20, 40, 60, 120, 250, 330, 500, 960, 1280, 1920, 3840)


class RateLimitTimeout(RuntimeError):
    pass


def _user_agent() -> str:
    if os.environ.get("MYTHVID_USER_AGENT"):
        return os.environ["MYTHVID_USER_AGENT"]
    contact = os.environ.get("MYTHVID_CONTACT", "").strip()
    who = f"; contact: {contact}" if contact else ""
    return f"mythvid/0.1 (myth short-video maker{who}) python-requests/{requests.__version__}"


def strip_html(value: str) -> str:
    text = re.sub(r"<[^>]+>", " ", value or "")
    text = re.sub(r"\s+", " ", html.unescape(text)).strip()
    # Wikidata-linked templates leave "title QS:P1476,de:..." / "date QS:P,+1810-..." machine text behind
    text = re.sub(r"\s*\b(?:title|label|date)?\s*QS:.*$", "", text)
    return text.strip()


def normalize_title(title: str) -> str:
    title = title.strip()
    if title.lower().startswith("file:"):
        title = title[5:]
    title = title.replace("_", " ").strip()
    return "File:" + title[:1].upper() + title[1:]


@dataclass
class FileInfo:
    title: str
    page_url: str
    original_url: str
    width: int
    height: int
    mime: str
    license_short: str
    license_url: str
    license_code: str
    artist: str
    date: str
    object_name: str
    credit: str
    description: str

    @property
    def license_ok(self) -> bool:
        return license_is_free(self.license_code, self.license_short)


def license_is_free(code: str, short: str) -> bool:
    """True only for public-domain or CC0 files (never CC BY / CC BY-SA)."""
    c, s = (code or "").lower(), (short or "").lower()
    if "cc by" in s or "cc-by" in s or c.startswith("cc-by"):
        return False
    return c in ("pd", "cc0") or "public domain" in s or s.startswith("pd") or "cc0" in s or "cc zero" in s


class CommonsClient:
    def __init__(self, cache_dir: str | Path | None = None, max_wait: float = 1800.0):
        self.cache_dir = Path(cache_dir or os.path.join(cache_root(), "commons"))
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.meta_path = self.cache_dir / "file_info.json"
        self.meta: dict[str, dict] = json.loads(self.meta_path.read_text()) if self.meta_path.exists() else {}
        for m in self.meta.values():  # tidy entries cached by older versions
            for k in ("artist", "date", "object_name", "credit", "description"):
                if isinstance(m.get(k), str):
                    m[k] = strip_html(m[k])
        for m in self.meta.values():  # older caches kept tracking parameters on URLs
            for k in ("page_url", "original_url"):
                if isinstance(m.get(k), str):
                    m[k] = m[k].split("?")[0]
        self.session = requests.Session()
        self.session.headers["User-Agent"] = _user_agent()
        token = os.environ.get("WIKIMEDIA_TOKEN", "").strip()
        if token:
            self.session.headers["Authorization"] = f"Bearer {token}"
        self.max_wait = max_wait

    # -- HTTP ---------------------------------------------------------------
    def _get(self, url: str, params: dict | None = None, stream: bool = False,
             max_wait: float | None = None) -> requests.Response:
        max_wait = self.max_wait if max_wait is None else max_wait
        waited, attempt = 0.0, 0
        while True:
            try:
                r = self.session.get(url, params=params, timeout=90, stream=stream)
            except requests.RequestException as exc:
                attempt += 1
                if attempt > 5:
                    raise
                delay = min(60, 2 ** attempt)
                log(f"Commons request failed ({exc.__class__.__name__}); retrying in {delay}s")
                time.sleep(delay)
                waited += delay
                continue
            if r.status_code == 429 or r.status_code >= 500:
                ra = r.headers.get("retry-after", "")
                delay = (float(ra) if ra.replace(".", "", 1).isdigit() else min(120, 10 * 2 ** attempt)) + 1
                if waited + delay > max_wait:
                    raise RateLimitTimeout(
                        f"Wikimedia kept rate-limiting after {waited:.0f}s. Set WIKIMEDIA_TOKEN "
                        "(OAuth 2.0 token) or MYTHVID_CONTACT, or try again later."
                    )
                log(f"Wikimedia rate limit (HTTP {r.status_code}); waiting {delay:.0f}s as asked")
                r.close()
                time.sleep(delay)
                waited += delay
                attempt += 1
                continue
            r.raise_for_status()
            return r

    def _api(self, **params) -> dict:
        params = {"format": "json", "formatversion": "2", **params}
        return self._get(API, params=params).json()

    # -- search ------------------------------------------------------------
    def search(self, query: str, limit: int = 30) -> list[str]:
        data = self._api(action="query", list="search", srnamespace="6", srsearch=query, srlimit=str(limit))
        return [hit["title"] for hit in data.get("query", {}).get("search", [])]

    # -- metadata ----------------------------------------------------------
    def file_info(self, titles: list[str], refresh: bool = False) -> dict[str, FileInfo]:
        """Return metadata (incl. license) for each title. Batched, cached."""
        wanted = [normalize_title(t) for t in titles]
        missing = [t for t in dict.fromkeys(wanted) if refresh or t not in self.meta]
        for i in range(0, len(missing), 50):
            chunk = missing[i : i + 50]
            data = self._api(
                action="query",
                titles="|".join(chunk),
                prop="imageinfo",
                iiprop="url|size|mime|extmetadata",
                iiextmetadatafilter=EXTMETA_FIELDS,
                redirects="1",
            )
            q = data.get("query", {})
            alias = {n["from"]: n["to"] for n in q.get("normalized", [])}
            alias.update({r["from"]: r["to"] for r in q.get("redirects", [])})
            pages = {p["title"]: p for p in q.get("pages", [])}
            for t in chunk:
                target = t
                while target in alias:
                    target = alias[target]
                page = pages.get(target)
                if not page or page.get("missing") or not page.get("imageinfo"):
                    self.meta[t] = {"missing": True}
                    continue
                ii = page["imageinfo"][0]
                em = {k: (v or {}).get("value", "") for k, v in ii.get("extmetadata", {}).items()}
                self.meta[t] = asdict(
                    FileInfo(
                        title=target,
                        page_url=ii.get("descriptionurl", "").split("?")[0],
                        original_url=ii.get("url", "").split("?")[0],
                        width=int(ii.get("width") or 0),
                        height=int(ii.get("height") or 0),
                        mime=ii.get("mime", ""),
                        license_short=strip_html(em.get("LicenseShortName", "")),
                        license_url=em.get("LicenseUrl", ""),
                        license_code=strip_html(em.get("License", "")),
                        artist=strip_html(em.get("Artist", "")),
                        date=strip_html(em.get("DateTimeOriginal", "")),
                        object_name=strip_html(em.get("ObjectName", "")),
                        credit=strip_html(em.get("Credit", "")),
                        description=strip_html(em.get("ImageDescription", ""))[:500],
                    )
                )
            self.meta_path.write_text(json.dumps(self.meta, indent=1, ensure_ascii=False))
        out = {}
        for t in wanted:
            m = self.meta.get(t, {"missing": True})
            if m.get("missing"):
                raise FileNotFoundError(f"{t} not found on Wikimedia Commons")
            out[t] = FileInfo(**m)
        return out

    # -- downloads ---------------------------------------------------------
    @staticmethod
    def thumb_url(info: FileInfo, width: int) -> str:
        """URL of a resized copy (or the original if that is not bigger).

        Wikimedia's thumbnail servers only serve a fixed set of widths to most clients (others get
        HTTP 400 and count against the rate limit), so the width is rounded up to the next standard step.
        """
        width = next((w for w in THUMB_STEPS if w >= width), info.width)
        if width >= info.width or info.mime not in ("image/jpeg", "image/png", "image/tiff", "image/webp"):
            return info.original_url
        base, name = info.original_url.rsplit("/", 1)
        base = base.replace("/wikipedia/commons/", "/wikipedia/commons/thumb/", 1)
        suffix = ".jpg" if info.mime == "image/tiff" else ""
        if info.mime == "image/tiff":
            return f"{base}/{name}/lossy-page1-{width}px-{name}{suffix}"
        return f"{base}/{name}/{width}px-{name}"

    def download(self, info: FileInfo, width: int, dest_dir: str | Path | None = None) -> tuple[Path, str]:
        """Download at (at least) `width` px wide. Returns (path, url)."""
        if not info.license_ok:
            raise LicenseError(
                f"{info.title} is licensed '{info.license_short}' — only public domain or CC0 is allowed"
            )
        url = self.thumb_url(info, width)
        dest_dir = Path(dest_dir or (self.cache_dir / "images"))
        dest_dir.mkdir(parents=True, exist_ok=True)
        alt = self.thumb_php_url(info, url)
        if alt and (dest_dir / self._cache_name(alt)).exists():
            return self._fetch(alt, dest_dir)
        try:
            return self._fetch(url, dest_dir, max_wait=min(self.max_wait, 150))
        except RateLimitTimeout:
            # upload.wikimedia.org throttles shared IPs hard; Commons' own thumb.php serves the same file
            if not alt:
                raise
            log("upload.wikimedia.org keeps rate-limiting; fetching the same image through Commons' thumb.php")
            return self._fetch(alt, dest_dir)
        except requests.HTTPError as exc:  # some thumbnail sizes are refused; fall back to the original
            if url == info.original_url:
                raise
            log(f"Thumbnail refused (HTTP {exc.response.status_code}); downloading the original instead")
            return self._fetch(info.original_url, dest_dir)

    @staticmethod
    def thumb_php_url(info: FileInfo, url: str) -> str | None:
        """The same image via https://commons.wikimedia.org/w/thumb.php (None for non-images).

        For an original, it asks for a copy 1 px narrower, because thumb.php only scales down."""
        name = info.title.split(":", 1)[1].replace(" ", "_")
        m = re.search(r"/(\d+)px-[^/]+$", url)
        if m and "/thumb/" in url:
            width = int(m.group(1))
        elif url == info.original_url and name.lower().endswith((".jpg", ".jpeg", ".png", ".tif", ".tiff", ".webp")) \
                and (info.width or 0) > 2:
            width = int(info.width) - 1
        else:
            return None
        return "https://commons.wikimedia.org/w/thumb.php?" + urllib.parse.urlencode({"f": name, "w": width})

    def download_original(self, info: FileInfo, dest_dir: str | Path | None = None) -> tuple[Path, str]:
        """Download the original file (used for multi-page PDF scans: one request for all pages)."""
        if not info.license_ok:
            raise LicenseError(
                f"{info.title} is licensed '{info.license_short}' — only public domain or CC0 is allowed"
            )
        dest_dir = Path(dest_dir or (self.cache_dir / "originals"))
        dest_dir.mkdir(parents=True, exist_ok=True)
        return self._fetch(info.original_url, dest_dir)

    def fetch_url(self, url: str, dest_dir: str | Path | None = None) -> tuple[Path, str]:
        """Download any URL with the same caching and retry rules (used for library mirrors of Commons scans)."""
        return self._fetch(url, Path(dest_dir or self.cache_dir / "mirrors"))

    @staticmethod
    def _cache_name(url: str) -> str:
        ext = os.path.splitext(urllib.parse.urlparse(url).path)[1].lower()
        if ext in ("", ".php"):
            ext = os.path.splitext(urllib.parse.parse_qs(urllib.parse.urlparse(url).query).get("f", [""])[0])[1].lower()
        return f"{hashlib.sha1(url.encode()).hexdigest()[:16]}{ext or '.jpg'}"

    def _fetch(self, url: str, dest_dir: Path, max_wait: float | None = None) -> tuple[Path, str]:
        Path(dest_dir).mkdir(parents=True, exist_ok=True)
        dest = Path(dest_dir) / self._cache_name(url)
        if dest.exists() and dest.stat().st_size > 0:
            return dest, url
        r = self._get(url, stream=True, max_wait=max_wait)
        tmp = dest.with_suffix(dest.suffix + ".part")
        with open(tmp, "wb") as fh:
            for chunk in r.iter_content(1 << 16):
                fh.write(chunk)
        tmp.rename(dest)
        return dest, url


def needed_width(info: FileInfo, crop: tuple[float, float, float, float] | None, max_zoom: float = 1.2,
                 out_w: int = 1080, out_h: int = 1920) -> int:
    """Smallest download width that still covers a 1080x1920 frame at `max_zoom` without upscaling."""
    x0, y0, x1, y1 = crop or (0.0, 0.0, 1.0, 1.0)
    rw, rh = (x1 - x0) * info.width, (y1 - y0) * info.height
    if rw <= 0 or rh <= 0:
        return info.width
    aspect = rw / rh
    if aspect >= out_w / out_h:  # wider than 9:16 -> height is the limit
        f = out_h * max_zoom / rh
    else:
        f = out_w * max_zoom / rw
    return min(info.width, int(math.ceil(info.width * f * 1.03)))
