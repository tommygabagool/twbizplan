"""Load and validate an episode folder (episodes/<slug>/episode.yaml)."""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from pathlib import Path

import yaml

from .textutil import split_sentences

W, H, FPS = 1080, 1920, 30

DEFAULTS: dict = {
    "title": "",
    "subtitle": "",
    "caption": "",
    "hashtags": [],
    "sources": [],
    "voice": {
        "provider": "auto",  # auto = openai (if OPENAI_API_KEY) -> edge-tts -> kokoro
        "kokoro": {"voice": "bm_george", "lang": "en-gb", "speed": 1.0},
        "edge": {"voice": "en-GB-RyanNeural", "rate": "+0%"},
        "openai": {
            "model": "gpt-4o-mini-tts",
            "voice": "fable",
            "instructions": "Calm, warm storyteller. Unhurried, intimate, a hint of mystery. No theatrics.",
        },
        "unit": "beat",  # synthesize whole beats (flowing intonation) or "sentence" (tighter control)
        "sentence_pause": 0.30,
        "beat_pause": 0.6,
        "say": {},
        "fx": "warm",  # warm = soft low-end lift, tamed harshness, gentle compression; none = dry
        "reverb": 0.14,  # faint room reverb on the voice (0 = off)
        "deess": 12,  # de-esser: most dB the S/hiss band is turned down on an S (0 = off)
    },
    "title_lines": None,  # e.g. ["Tsukumo-", "gami"] to break a long title into big lines
    "title_style": {"size": 230, "subtitle_size": 76, "top": 300},  # top >= 280 keeps it whole in the profile grid
    "timing": {
        "min": 55.0,
        "max": 62.0,
        "target": 59.0,
        "lead_in": 0.06,
        "tail": [1.2, 3.0],
        "shot_min": 4.0,
        "shot_max": 6.0,
        "crossfade": 0.5,
        "title_seconds": 3.2,
    },
    "ambient": {"preset": "drone", "volume_db": -27.0, "bells": [], "file": None, "file_credit": None},
    "captions": {"uppercase": True, "font_size": 84, "stroke": 9, "max_words": 3, "center_y": 1180},
    "whisper": {"model": "small.en"},
    "thumbnail": {"shot": 1, "focus": None, "zoom": 1.12},
    "script": [],
    "shots": [],
}

MOTIONS = {"zoom_in", "zoom_out", "pan_left", "pan_right", "pan_up", "pan_down"}


def _merge(base: dict, override: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in (override or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _merge(out[k], v)
        else:
            out[k] = v
    return out


@dataclass
class Shot:
    index: int
    image: str
    at: str | None
    motion: str
    focus: tuple[float, float]
    crop: tuple[float, float, float, float] | None
    fit: str
    why: str
    page: int | None = None  # page number, for multi-page PDF scans on Commons
    license: str | None = None  # only for local (non-Commons) images
    credit: str | None = None
    speed: float = 1.0  # camera-move speed multiplier (zoom rate and pan speed)
    download: str | None = None  # optional: the same scan from the holding library (license still read from Commons)
    punch: str | None = None  # narration phrase where the camera punches in (a quick zoom for emphasis)
    snow: bool = False  # falling snow over this shot
    flicker: bool = False  # firelight flicker on this shot (lamp- or fire-lit scenes)
    embers: bool = False  # glowing sparks rising over this shot (torch- or fire-lit scenes)


@dataclass
class Episode:
    dir: Path
    slug: str
    cfg: dict
    shots: list[Shot] = field(default_factory=list)

    # paths -------------------------------------------------------------
    @property
    def cache(self) -> Path:
        p = self.dir / "cache"
        p.mkdir(exist_ok=True)
        return p

    @property
    def out(self) -> Path:
        p = self.dir / "output"
        p.mkdir(exist_ok=True)
        return p

    @property
    def mp4(self) -> Path:
        return self.out / f"{self.slug}.mp4"

    # narration ----------------------------------------------------------
    def beats(self) -> list[dict]:
        return self.cfg["script"]

    def sentences(self) -> list[dict]:
        """[{beat, text}] in order — the unit of TTS synthesis."""
        out = []
        for b, beat in enumerate(self.beats()):
            for s in split_sentences(beat["text"]):
                out.append({"beat": b, "text": s})
        return out

    def voice_units(self) -> list[dict]:
        """[{beat, text}]: what the TTS reads in one go (a whole beat, or one sentence)."""
        if self.cfg["voice"].get("unit", "beat") == "sentence":
            return self.sentences()
        return [{"beat": b, "text": " ".join(beat["text"].split())} for b, beat in enumerate(self.beats())]

    def narration(self) -> str:
        return " ".join(b["text"].strip() for b in self.beats())

    def word_count(self) -> int:
        return len(self.narration().split())


def load_episode(path: str | Path) -> Episode:
    d = Path(path).resolve()
    f = d / "episode.yaml"
    if not f.exists():
        raise FileNotFoundError(f"{f} not found (create one with: python make_video.py {path} --new)")
    raw = yaml.safe_load(f.read_text()) or {}
    cfg = _merge(DEFAULTS, raw)
    ep = Episode(dir=d, slug=d.name, cfg=cfg)
    problems = []
    if not cfg["script"]:
        problems.append("script: needs at least one beat")
    for i, beat in enumerate(cfg["script"], 1):
        if not str(beat.get("text", "")).strip():
            problems.append(f"script[{i}]: empty text")
        if not str(beat.get("source", "")).strip():
            problems.append(f"script[{i}]: every beat needs a source note")
    for i, s in enumerate(cfg["shots"], 1):
        motion = s.get("motion", "zoom_in")
        if motion not in MOTIONS:
            problems.append(f"shots[{i}]: motion must be one of {sorted(MOTIONS)}")
        img = str(s.get("image", ""))
        local = not img.lower().startswith("file:")
        if local and not (s.get("license") and s.get("credit")):
            problems.append(f"shots[{i}]: local image {img!r} needs 'license' and 'credit' fields")
        if s.get("download") and local:
            problems.append(f"shots[{i}]: 'download' needs a Commons 'image: File:...' for the license")
        if i > 1 and not s.get("at"):
            problems.append(f"shots[{i}]: needs 'at' (the narration phrase where it starts)")
        ep.shots.append(
            Shot(
                index=i,
                image=img,
                at=s.get("at"),
                motion=motion,
                focus=tuple(s.get("focus") or (0.5, 0.5)),
                crop=tuple(s["crop"]) if s.get("crop") else None,
                fit=s.get("fit", "cover"),
                why=s.get("why", ""),
                page=int(s["page"]) if s.get("page") else None,
                license=s.get("license"),
                credit=s.get("credit"),
                download=s.get("download"),
                speed=float(s.get("speed", 1.0)),
                punch=s.get("punch"),
                snow=bool(s.get("snow", False)),
                flicker=bool(s.get("flicker", False)),
                embers=bool(s.get("embers", False)),
            )
        )
    if not ep.shots:
        problems.append("shots: needs 10–15 shots")
    if len(cfg["caption"]) >= 150:
        problems.append(f"caption is {len(cfg['caption'])} characters; keep it under 150")
    if problems:
        raise ValueError("episode.yaml problems:\n  - " + "\n  - ".join(problems))
    return ep
