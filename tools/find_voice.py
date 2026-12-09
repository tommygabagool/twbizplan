#!/usr/bin/env python3
"""Find and audition ElevenLabs voices for an episode.

    # library voices that sound like the episode's current narration (needs the voices_read permission)
    python tools/find_voice.py similar episodes/deacon-of-myrka --top 10

    # listen to voices' free preview clips (works on any plan): list numbers from `similar`, or built-in names
    python tools/find_voice.py previews episodes/deacon-of-myrka 1 3 7
    python tools/find_voice.py previews episodes/deacon-of-myrka bill roger eric

    # read the same lines with several voices: built-in names (george, bill, ... see ELEVEN_VOICES) or voice IDs.
    # Library voices need a paid ElevenLabs plan when used through the API; built-in voices work on any plan
    python tools/find_voice.py try episodes/deacon-of-myrka george daniel brian --beats 1 2 6

`try` writes one MP3 per voice to episodes/<slug>/voice_samples/, plus the current narration's
version of the same lines (current.mp3). Each sample gets the same warm EQ, de-esser and reverb as
the finished video, so the comparison is fair. Samples are cached, so trying a voice again is free.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from mythvid import audio  # noqa: E402
from mythvid.config import load_episode  # noqa: E402
from mythvid.tts import ELEVEN_VOICES, SR, ElevenLabsTTS, spoken, trim_silence  # noqa: E402

API = "https://api.elevenlabs.io"


def key_header() -> dict:
    return {"xi-api-key": os.environ.get("ELEVENLABS_API_KEY", "") or "proxy-injected"}


def treated_mp3(x: np.ndarray, sr: int, vcfg: dict, dest: Path) -> None:
    """Apply the episode's voice treatment and write an MP3."""
    x48 = np.frombuffer(subprocess.run(
        ["ffmpeg", "-v", "error", "-f", "f32le", "-ar", str(sr), "-ac", "1", "-i", "pipe:0",
         "-ar", "48000", "-f", "f32le", "pipe:1"], input=x.astype(np.float32).tobytes(),
        capture_output=True, check=True).stdout, np.float32)
    st, _ = audio.treat_voice(x48.copy(), vcfg.get("fx", "warm"), float(vcfg.get("reverb", 0.14) or 0),
                              float(vcfg.get("deess", 12) or 0))
    st = st / (np.max(np.abs(st)) + 1e-9) * 0.89
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "f32le", "-ar", "48000", "-ac", "2", "-i", "pipe:0",
                    "-af", "loudnorm=I=-16:TP=-1.5", "-ar", "48000", "-b:a", "192k", str(dest)],
                   input=st.astype(np.float32).tobytes(), check=True)


def cmd_similar(args) -> int:
    import requests

    ep = load_episode(args.episode)
    src = ep.cache / "voice.wav"
    if not src.exists():
        print(f"No narration yet: render {ep.dir} first, or pass --audio")
        return 1
    clip = Path(args.audio) if args.audio else ep.cache / "similar_ref.mp3"
    if not args.audio:  # 30 s of the current narration, after the hook
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", "3", "-t", "30", "-i", str(src), "-ac", "1",
                        "-ar", "44100", "-b:a", "128k", str(clip)], check=True)
    with open(clip, "rb") as fh:
        r = requests.post(f"{API}/v1/similar-voices", headers=key_header(), files={"audio_file": fh},
                          data={"top_k": str(args.top)}, timeout=120)
    if r.status_code in (401, 403):
        print(f"ElevenLabs refused (HTTP {r.status_code}): {r.text[:300]}")
        print("The search needs an API key with the voices_read permission (ElevenLabs > Developers > API Keys).")
        return 1
    r.raise_for_status()
    voices = r.json().get("voices", [])
    out = ep.dir / "voice_samples" / "similar.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(voices, indent=1))
    for i, v in enumerate(voices, 1):
        tags = ", ".join(x for x in (v.get("gender"), v.get("age"), v.get("accent"), v.get("descriptive"),
                                     v.get("use_case")) if x)
        print(f"{i:2d}. {v.get('name')}  [{v.get('voice_id')}]  {tags}")
        if v.get("description"):
            print(f"      {v['description'][:140]}")
        if v.get("preview_url"):
            print(f"      preview: {v['preview_url']}")
    print(f"\n{len(voices)} voices -> {out}")
    print("Library voices may need adding to your account (Voice Library > Add) before the API can use them.")
    return 0


def cmd_try(args) -> int:
    ep = load_episode(args.episode)
    vcfg = ep.cfg["voice"]
    units = ep.voice_units()
    beats = args.beats or [1, 2]
    picked = [u for u in units if u["beat"] + 1 in beats]
    if not picked:
        print(f"No beats {beats} in {ep.dir}")
        return 1
    out_dir = ep.dir / "voice_samples"
    out_dir.mkdir(exist_ok=True)
    gap = np.zeros(int(0.6 * SR), np.float32)

    # the current narration, cut from voice.wav using the unit spans
    vj = ep.cache / "voice.json"
    if vj.exists() and (ep.cache / "voice.wav").exists():
        meta = json.loads(vj.read_text())
        wav, wsr = sf.read(ep.cache / "voice.wav", dtype="float32")
        parts = []
        for u in meta["units"]:
            if u["beat"] + 1 in beats:
                parts += [wav[int(u["start"] * wsr): int(u["end"] * wsr)], np.zeros(int(0.6 * wsr), np.float32)]
        treated_mp3(np.concatenate(parts), wsr, vcfg, out_dir / "current.mp3")
        print(f"current ({meta['provider_desc']}) -> {out_dir / 'current.mp3'}")

    el_cfg = dict(vcfg.get("elevenlabs", {}))
    found = out_dir / "similar.json"  # names for voice IDs that `similar` turned up
    names = {x["voice_id"]: x["name"] for x in json.loads(found.read_text())} if found.exists() else {}
    for v in args.voices:
        if v.lower() in ELEVEN_VOICES:
            name = v
        else:
            name = re.sub(r"[^a-z0-9]+", "-", names.get(v, v[:8]).split(" - ")[0].lower()).strip("-")
        p = ElevenLabsTTS({**el_cfg, "voice": v, "name": name})
        cache = out_dir / "cache"
        cache.mkdir(exist_ok=True)
        parts = []
        try:
            for i, u in enumerate(picked):
                text = spoken(u["text"], vcfg.get("say"))
                tag = hashlib.sha1(json.dumps([p.model, p.settings, text], sort_keys=True).encode()).hexdigest()[:12]
                f = cache / f"{p.voice_id}_{tag}.wav"
                if f.exists():
                    x, _ = sf.read(f, dtype="float32")
                else:
                    x = trim_silence(p.synth(text, 1.0))
                    sf.write(f, x, SR, subtype="FLOAT")
                parts += [x, gap]
        except Exception as exc:
            print(f"{name} ({p.voice_id}): skipped. {exc}")
            continue
        dest = out_dir / f"{name.lower()}.mp3"
        treated_mp3(np.concatenate(parts), SR, vcfg, dest)
        chars = sum(len(spoken(u["text"], vcfg.get("say"))) for u in picked)
        print(f"{name} ({p.voice_id}) -> {dest}  [{chars} characters]")
    return 0


def cmd_previews(args) -> int:
    """Download voices' free preview clips (no characters used, any plan).

    Each argument is a built-in voice name (george, bill, ...), a list number from `similar`, or a voice ID
    `similar` found. With no arguments, every voice `similar` found."""
    import requests

    ep = load_episode(args.episode)
    found = ep.dir / "voice_samples" / "similar.json"
    voices = json.loads(found.read_text()) if found.exists() else []
    picks = []  # (file prefix, name, preview URL)
    for i, v in enumerate(voices, 1):
        if not args.voices or v["voice_id"] in args.voices or str(i) in args.voices:
            picks.append((f"{i:02d}", v["name"], v.get("preview_url")))
    for a in args.voices or []:
        if a.lower() in ELEVEN_VOICES:
            r = requests.get(f"{API}/v1/voices/{ELEVEN_VOICES[a.lower()]}", headers=key_header(), timeout=30)
            r.raise_for_status()
            v = r.json()
            picks.append(("free", v["name"], v.get("preview_url")))
    if not picks:
        print("Nothing to fetch: name built-in voices, or run `similar` first.")
        return 1
    out_dir = ep.dir / "voice_samples" / "previews"
    out_dir.mkdir(parents=True, exist_ok=True)
    for prefix, name, url in picks:
        if not url:
            print(f"{name}: no preview clip")
            continue
        slug = re.sub(r"[^a-z0-9]+", "-", name.split(" - ")[0].lower()).strip("-")
        try:
            r = requests.get(url, timeout=60)
            r.raise_for_status()
        except requests.RequestException as exc:
            host = re.sub(r"^https?://([^/]+).*", r"\1", url)
            print(f"{name}: preview not downloaded ({host} unreachable: {type(exc).__name__}). "
                  "If the network blocks that host, allow it or listen on the ElevenLabs website.")
            continue
        raw = r.content
        dest = out_dir / f"{prefix}-{slug}.mp3"
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", "pipe:0", "-af", "loudnorm=I=-16:TP=-1.5",
                        "-ar", "48000", "-b:a", "192k", str(dest)], input=raw, check=True)
        print(f"{name} -> {dest}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("similar", help="list ElevenLabs library voices that sound like the current narration")
    a.add_argument("episode")
    a.add_argument("--top", type=int, default=10)
    a.add_argument("--audio", help="use this clip instead of the episode's narration")
    b = sub.add_parser("try", help="read the same lines with several ElevenLabs voices")
    b.add_argument("episode")
    b.add_argument("voices", nargs="+", help="built-in names (" + ", ".join(ELEVEN_VOICES) + ") or voice IDs")
    b.add_argument("--beats", type=int, nargs="+", help="script beats to read, counted from 1 (default 1 2)")
    c = sub.add_parser("previews", help="download voices' free preview clips")
    c.add_argument("episode")
    c.add_argument("voices", nargs="*", help="built-in names, list numbers or voice IDs from `similar` (default: all `similar` found)")
    args = ap.parse_args()
    return {"similar": cmd_similar, "try": cmd_try, "previews": cmd_previews}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
