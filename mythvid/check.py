"""Step 4: verify the rendered MP4 and save review frames.

Checks: container/format, duration, black frames, hook timing, shot cadence,
caption safe zone + readability, and caption/voice sync (re-transcribing the
final file's audio with faster-whisper).
"""

from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from . import log
from .align import align_words, load16k, snap_onsets, transcribe
from .captions import GRID_SAFE_TOP, RAIL_TOP, SAFE_BOTTOM, SAFE_LEFT, SAFE_RIGHT, SAFE_TOP
from .config import FPS, H, W, Episode
from .textutil import words as split_words


def ffprobe(path: Path) -> dict:
    out = subprocess.run(["ffprobe", "-v", "error", "-show_format", "-show_streams", "-of", "json", str(path)],
                         capture_output=True, text=True, check=True).stdout
    return json.loads(out)


def grab_frame(path: Path, t: float, dest: Path) -> Path:
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", f"{t:.3f}", "-i", str(path), "-frames:v", "1", str(dest)],
                   check=True)
    return dest


def annotate(src: Path, dest: Path, label: str) -> Image.Image:
    im = Image.open(src).convert("RGB")
    ov = Image.new("RGBA", im.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(ov)
    d.rectangle([0, SAFE_BOTTOM, W, H], fill=(255, 0, 0, 70))
    d.rectangle([SAFE_RIGHT, RAIL_TOP, W, SAFE_BOTTOM], fill=(255, 0, 0, 70))  # button rail
    d.rectangle([SAFE_RIGHT, SAFE_TOP, W, RAIL_TOP], fill=(255, 0, 0, 22))  # rail column: captions stay out
    d.rectangle([0, 0, SAFE_RIGHT, SAFE_TOP], fill=(255, 160, 0, 45))
    out = Image.alpha_composite(im.convert("RGBA"), ov).convert("RGB")
    ImageDraw.Draw(out).text((20, H - 60), label, fill=(255, 255, 255), font=ImageFont.load_default(size=40))
    out.save(dest)
    return out


def black_segments(path: Path) -> list[tuple[float, float]]:
    p = subprocess.run(["ffmpeg", "-hide_banner", "-i", str(path), "-vf", "blackdetect=d=0.04:pix_th=0.08",
                        "-an", "-f", "null", "-"], capture_output=True, text=True)
    return [(float(a), float(b)) for a, b in re.findall(r"black_start:([\d.]+) black_end:([\d.]+)", p.stderr)]


def audio_lag(ep: Episode) -> float:
    """Seconds by which the voice in the final MP4 lags cache/voice.wav (cross-correlation of the first 30 s)."""
    from .align import load16k

    a = load16k(ep.cache / "voice.wav")[: 16000 * 30]
    b = load16k(ep.mp4)[: 16000 * 30]
    n = 1 << int(np.ceil(np.log2(len(a) + len(b))))
    xc = np.fft.irfft(np.fft.rfft(b, n) * np.conj(np.fft.rfft(a, n)), n)
    lag = int(np.argmax(xc))
    if lag > n // 2:
        lag -= n
    return lag / 16000.0


def sibilance(path: Path) -> dict:
    """How hard the S's hit in the final audio. Per 10 ms frame, it compares the hiss band (4.5–10 kHz) with
    the voice body (150–3000 Hz). It returns how loud the loudest S frames are (95th percentile) against the
    loud vowel frames (90th percentile), in dB. Harsh S's sit at or above the vowels; smooth ones sit well below."""
    sr = 48000
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-ac", "1", "-ar", str(sr), "-f", "f32le", "-"],
                         capture_output=True, check=True).stdout
    x = np.frombuffer(raw, np.float32).astype(np.float64)
    win, hop = 1024, 480
    n = (len(x) - win) // hop
    w = np.hanning(win)
    f = np.fft.rfftfreq(win, 1 / sr)
    hi = np.empty(n); lo = np.empty(n); tot = np.empty(n)
    for a in range(0, n, 4096):
        b = min(n, a + 4096)
        idx = np.arange(win)[None, :] + hop * np.arange(a, b)[:, None]
        P = np.abs(np.fft.rfft(x[idx] * w, axis=1)) ** 2
        hi[a:b] = P[:, (f >= 4500) & (f < 10000)].sum(1)
        lo[a:b] = P[:, (f >= 150) & (f < 3000)].sum(1)
        tot[a:b] = P[:, f >= 80].sum(1)
    db = lambda v: 10 * np.log10(v + 1e-12)
    active = db(tot) > db(tot).max() - 45
    s_frames, v_frames = active & (hi > lo), active & (lo > 10 * hi)
    if s_frames.sum() < 20 or v_frames.sum() < 20:
        return {"s_peak_vs_vowels_db": None}
    vowel = np.percentile(db(tot[v_frames]), 90)
    return {"s_peak_vs_vowels_db": float(np.percentile(db(tot[s_frames]), 95) - vowel),
            "s_median_vs_vowels_db": float(np.median(db(tot[s_frames])) - vowel)}


def sync_report(ep: Episode, layout: dict) -> dict:
    """Re-transcribe the final MP4 and compare each caption's start with when its words are heard.

    Only words whisper recognised exactly are used (a guessed time is not a measurement), and heard
    times are kept inside the voice unit's known audio span (whisper sometimes stamps a word in the
    silence before it). A cross-correlation with the voice track checks the overall audio offset.
    """
    hyp = transcribe(ep.mp4, ep.cfg["whisper"]["model"])
    voice = json.loads((ep.cache / "voice.json").read_text())
    script_words = json.loads((ep.cache / "words.json").read_text())["words"]
    lag = audio_lag(ep)
    voice_audio = load16k(ep.cache / "voice.wav")
    heard: list[tuple[float, bool]] = []
    for s in voice["units"]:
        h = [w for w in hyp if s["start"] - 0.4 <= (w["start"] + w["end"]) / 2 <= s["end"] + 0.4]
        ref = split_words(s["text"])
        timed, _, _ = align_words(ref, h, (s["start"], s["end"]))
        # whisper tends to start the word after a pause where the pause begins; take the start from
        # where the voice actually comes back (the voice track lines up with the MP4 to within `lag`)
        uw = [{"text": w, "start": st - lag, "end": en - lag} for w, (st, en, _) in zip(ref, timed)]
        snap_onsets(uw, voice_audio)
        heard += [(u["start"] + lag, ok) for u, (_, _, ok) in zip(uw, timed)]
    offsets, skipped, i = [], 0, 0
    for c in layout["captions"]:
        n = len(c["text"].split())
        k = next((k for k in range(i, min(i + n, len(heard))) if heard[k][1]), None)
        if k is None:
            skipped += 1
        else:  # where the caption's first word should be, judged from the first word that was heard clearly
            expected_first = heard[k][0] - (script_words[k]["start"] - script_words[i]["start"])
            offsets.append(c["start"] - expected_first)
        i += n
    a = np.abs(np.array(offsets)) if offsets else np.array([0.0])
    return {"captions": len(offsets), "skipped": skipped, "mean_abs_offset": float(a.mean()),
            "p90_abs_offset": float(np.percentile(a, 90)), "max_abs_offset": float(a.max()),
            "over_0.25s": int((a > 0.25).sum()), "audio_lag": lag, "asr_words": len(hyp)}


def run_checks(ep: Episode, layout: dict | None = None, review_dir: Path | None = None) -> dict:
    mp4 = ep.mp4
    layout = layout or json.loads((ep.out / "layout.json").read_text())
    rd = review_dir or (ep.out / "check")
    rd.mkdir(parents=True, exist_ok=True)
    t = ep.cfg["timing"]
    results: list[dict] = []

    def add(name: str, ok: bool, detail: str) -> None:
        results.append({"check": name, "ok": bool(ok), "detail": detail})
        log(f"  [{'PASS' if ok else 'FAIL'}] {name}: {detail}")

    log("Checking the render…")
    pr = ffprobe(mp4)
    v = next(s for s in pr["streams"] if s["codec_type"] == "video")
    a = next((s for s in pr["streams"] if s["codec_type"] == "audio"), None)
    num, den = (int(x) for x in v["avg_frame_rate"].split("/"))
    fps = num / den if den else 0
    dur = float(pr["format"]["duration"])
    add("format", v["codec_name"] == "h264" and v["width"] == W and v["height"] == H and abs(fps - FPS) < 0.01
        and v.get("pix_fmt") == "yuv420p" and a is not None and a["codec_name"] == "aac",
        f"{v['codec_name']} {v['width']}x{v['height']} {fps:g} fps {v.get('pix_fmt')}, "
        f"audio {a['codec_name'] if a else 'none'} {a.get('sample_rate') if a else ''} Hz")
    add("duration", t["min"] <= dur <= t["max"], f"{dur:.2f}s (allowed {t['min']}–{t['max']}s)")
    mb = mp4.stat().st_size / 1e6
    add("file size", mb <= 50, f"{mb:.1f} MB (kept under 50 MB; TikTok's app upload limit is 72 MB on Android)")

    # review frames
    times = [0.0, 15.0, 30.0, 45.0, max(0.0, dur - 0.5)]
    labels = ["0s", "15s", "30s", "45s", f"final ({dur - 0.5:.1f}s)"]
    tiles, lumas = [], []
    for tt, lab in zip(times, labels):
        name = lab.split(" ")[0]
        f = grab_frame(mp4, tt, rd / f"frame_{name}.png")
        arr = np.asarray(Image.open(f).convert("L"), dtype=np.float32)
        lumas.append(float(arr.mean()))
        tiles.append(annotate(f, rd / f"frame_{name}_safezone.png", lab))
    sheet = Image.new("RGB", (W * 5 // 3, H // 3), (0, 0, 0))
    for k, tile in enumerate(tiles):
        sheet.paste(tile.resize((W // 3, H // 3)), (k * W // 3, 0))
    sheet.save(rd / "contact_sheet.jpg", quality=90)
    add("review frames not black", min(lumas) > 12, "mean luma " + ", ".join(f"{x:.0f}" for x in lumas))

    blacks = black_segments(mp4)
    add("no black frames", not blacks, "none detected" if not blacks else f"black at {blacks}")

    voice = json.loads((ep.cache / "voice.json").read_text())
    hook_end, how = voice["units"][0]["end"], "end of its audio"
    wpath = ep.cache / "words.json"
    if wpath.exists():
        first = [w for w in json.loads(wpath.read_text())["words"] if w["sentence"] == 0]
        if first:
            hook_end, how = first[-1]["end"], f"last word '{first[-1]['text']}' ends"
    add("hook lands < 2s", hook_end <= 2.0, f"first sentence spoken by {hook_end:.2f}s ({how})")

    lens = [s["end"] - s["start"] for s in layout["shots"]]
    add("shot cadence 4–6s", all(t["shot_min"] - 0.01 <= x <= t["shot_max"] + 0.01 for x in lens),
        f"{len(lens)} shots, {min(lens):.2f}–{max(lens):.2f}s each")

    caps = layout["captions"]
    unsafe = [c["text"] for c in caps if not c["safe"]]
    worst = (max(c["box"][2] for c in caps), max(c["box"][3] for c in caps)) if caps else (0, 0)
    add("captions in safe zone", not unsafe,
        f"all {len(caps)} captions inside x {SAFE_LEFT}–{SAFE_RIGHT}, y {SAFE_TOP}–{SAFE_BOTTOM} "
        f"(rightmost edge {worst[0]}px, lowest edge {worst[1]}px)" if not unsafe else f"outside: {unsafe[:5]}")
    tboxes = [t["box"] for t in layout["titles"]]
    if tboxes:
        tb = (min(b[0] for b in tboxes), min(b[1] for b in tboxes), max(b[2] for b in tboxes), max(b[3] for b in tboxes))
        add("title in safe zone", all(t["safe"] for t in layout["titles"]),
            f"title {layout['titles'][0]['font_px']}px spans x {tb[0]}–{tb[2]}, y {tb[1]}–{tb[3]}: whole in the profile "
            f"grid's 3:4 crop (y ≥ {GRID_SAFE_TOP}), so below the top tabs too, and above the button rail "
            f"(y < {RAIL_TOP}), clear of the bottom 20%")
    small = [c for c in caps if c["font_px"] < 64 or c["stroke_px"] < 6 or c["lines"] > 2]
    words_per = [len(c["text"].split()) for c in caps]
    add("captions readable", not small and max(words_per) <= 3,
        f"font {min(c['font_px'] for c in caps)}–{max(c['font_px'] for c in caps)}px Inter Black, "
        f"{min(c['stroke_px'] for c in caps)}px black outline, ≤2 lines, {min(words_per)}–{max(words_per)} words each")

    sync = sync_report(ep, layout)
    add("captions in sync", abs(sync["audio_lag"]) <= 0.04 and sync["p90_abs_offset"] <= 0.2
        and sync["max_abs_offset"] <= 0.35,
        f"voice offset in the MP4 {sync['audio_lag'] * 1000:+.0f} ms; caption vs heard word over "
        f"{sync['captions']} captions: mean {sync['mean_abs_offset'] * 1000:.0f} ms, "
        f"90% within {sync['p90_abs_offset'] * 1000:.0f} ms, worst {sync['max_abs_offset'] * 1000:.0f} ms "
        "(captions appear 50 ms early on purpose)")

    sib = sibilance(mp4)
    if sib["s_peak_vs_vowels_db"] is not None:
        add("smooth S's", sib["s_peak_vs_vowels_db"] <= -4.0,
            f"loudest S's sit {sib['s_peak_vs_vowels_db']:+.1f} dB vs the loud vowels (typical S "
            f"{sib['s_median_vs_vowels_db']:+.1f} dB); harsh at > -4 dB")

    report = {"ok": all(r["ok"] for r in results), "checks": results, "sync": sync, "sibilance": sib, "duration": dur,
              "frames": [str(rd / f"frame_{lab.split(' ')[0]}.png") for lab in labels]}
    (rd / "report.json").write_text(json.dumps(report, indent=1))
    md = ["# Render check", "", f"File: `{mp4.name}`  ", f"Duration: {dur:.2f}s", ""]
    md += [f"- {'✅' if r['ok'] else '❌'} **{r['check']}** — {r['detail']}" for r in results]
    md += ["", "Frames: " + ", ".join(f"`frame_{lab.split(' ')[0]}.png`" for lab in labels),
           "(the `_safezone` versions shade TikTok's button rail, caption area and top tabs)"]
    (rd / "report.md").write_text("\n".join(md) + "\n")
    return report
