"""Ambient bed (synthesized here, so no copyright issues) + voice mix, loudness-normalized."""

from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path

import numpy as np
import soundfile as sf

from . import log
from .config import Episode

SR = 48000


def _lfo(t: np.ndarray, rng: np.random.Generator, lo: float = 0.03, hi: float = 0.11) -> np.ndarray:
    f = rng.uniform(lo, hi)
    return 0.5 + 0.5 * np.sin(2 * np.pi * f * t + rng.uniform(0, 2 * np.pi))


def _lowpass(x: np.ndarray, cutoff: float) -> np.ndarray:
    a = np.exp(-2 * np.pi * cutoff / SR)
    from scipy.signal import lfilter  # optional dependency; fall back below

    return lfilter([1 - a], [1, -a], x)


def _onepole(x: np.ndarray, cutoff: float) -> np.ndarray:
    try:
        return _lowpass(x, cutoff)
    except ImportError:  # FFT brick-wall low-pass (fine for noise)
        spec = np.fft.rfft(x)
        freqs = np.fft.rfftfreq(len(x), 1 / SR)
        spec *= 1 / np.sqrt(1 + (freqs / cutoff) ** 2)
        return np.fft.irfft(spec, n=len(x))


def singing_bowl(f0: float = 196.0, seconds: float = 9.0) -> np.ndarray:
    t = np.arange(int(seconds * SR)) / SR
    ratios, amps, decays = [1.0, 2.71, 5.15, 8.42], [1.0, 0.45, 0.22, 0.1], [3.2, 2.0, 1.2, 0.7]
    x = np.zeros_like(t)
    for r, a, d in zip(ratios, amps, decays):
        f = f0 * r
        x += a * np.exp(-t / d) * (np.sin(2 * np.pi * f * t) + 0.6 * np.sin(2 * np.pi * (f + 0.7) * t))
    attack = np.clip(t / 0.006, 0, 1)
    return (x * attack / np.max(np.abs(x))).astype(np.float32)


def synth_ambient(preset: str, seconds: float, bells: list[float], seed: int = 11) -> np.ndarray:
    """Stereo float32 bed: slow drone + soft air noise (+ optional singing-bowl strikes)."""
    rng = np.random.default_rng(seed)
    n = int(seconds * SR)
    t = np.arange(n) / SR
    out = np.zeros((n, 2), np.float32)
    if preset in ("drone", "temple"):
        for f, a in [(55.0, 1.0), (82.41, 0.7), (110.0, 0.5), (164.81, 0.25), (220.0, 0.12)]:
            env = 0.55 + 0.45 * _lfo(t, rng)
            for ch, det in ((0, -0.15), (1, 0.15)):
                out[:, ch] += (a * env * np.sin(2 * np.pi * (f + det) * t + rng.uniform(0, 6.28))).astype(np.float32)
    if preset in ("drone", "temple", "wind"):
        for ch in (0, 1):
            noise = np.cumsum(rng.standard_normal(n)).astype(np.float64)  # brown noise
            noise -= _onepole(noise, 0.5)  # remove drift
            noise = _onepole(noise, 500.0)
            noise /= np.max(np.abs(noise)) + 1e-9
            swell = 0.35 + 0.65 * _lfo(t, rng, 0.02, 0.07)
            level = 0.9 if preset == "wind" else 0.35
            out[:, ch] += (level * swell * noise).astype(np.float32)
    bowl = singing_bowl()
    for at in bells:
        i = int(at * SR)
        if 0 <= i < n:
            seg = bowl[: n - i]
            out[i : i + len(seg), 0] += 1.4 * seg
            out[i : i + len(seg), 1] += 1.4 * seg * 0.92
    fade_in, fade_out = int(1.5 * SR), int(2.5 * SR)
    out[:fade_in] *= np.linspace(0, 1, fade_in, dtype=np.float32)[:, None]
    out[-fade_out:] *= np.linspace(1, 0, fade_out, dtype=np.float32)[:, None]
    return out / (np.max(np.abs(out)) + 1e-9) * 0.5


def _rms_db(x: np.ndarray) -> float:
    x = x[np.abs(x) > 1e-4] if np.any(np.abs(x) > 1e-4) else x
    return float(20 * np.log10(np.sqrt(np.mean(x.astype(np.float64) ** 2)) + 1e-12))


# EQ + gentle compression for a warmer, softer narrator: lift the chest resonance a touch, tame the
# 3 kHz "edge" and the top-end fizz, then even out the level so quiet words don't drop away.
WARM_CHAIN = ("highpass=f=60,lowshelf=f=170:g=2.5,equalizer=f=3200:t=q:w=1.1:g=-2.5,"
              "equalizer=f=6500:t=q:w=1.5:g=-1.5,highshelf=f=9000:g=-2.5,"
              "acompressor=threshold=0.1:ratio=2.2:attack=20:release=250:knee=4")


def _room_ir(seconds: float = 0.9, predelay: float = 0.018, seed: int = 0) -> np.ndarray:
    """A small warm room: exponentially decaying, low-passed noise (RT60 ~ `seconds`)."""
    rng = np.random.default_rng(seed)
    n = int(seconds * SR)
    t = np.arange(n) / SR
    ir = rng.standard_normal(n) * np.exp(-6.91 * t / seconds)  # -60 dB at `seconds`
    ir = _lowpass_fft(ir, 3500.0)
    ir = np.concatenate([np.zeros(int(predelay * SR)), ir])
    return (ir / np.sqrt(np.sum(ir ** 2))).astype(np.float32)


def _lowpass_fft(x: np.ndarray, cutoff: float) -> np.ndarray:
    X = np.fft.rfft(x)
    f = np.fft.rfftfreq(len(x), 1 / SR)
    X *= 1 / (1 + (f / cutoff) ** 4)
    return np.fft.irfft(X, len(x))


def _convolve(x: np.ndarray, ir: np.ndarray) -> np.ndarray:
    n = len(x) + len(ir) - 1
    size = 1 << int(np.ceil(np.log2(n)))
    return np.fft.irfft(np.fft.rfft(x, size) * np.fft.rfft(ir, size), size)[: len(x)].astype(np.float32)


def deess(v: np.ndarray, depth_db: float = 12.0, below_vowels_db: float = 16.0, ratio: float = 4.0,
          lo_hz: float = 3800.0, full_hz: float = 5200.0) -> np.ndarray:
    """Split-band de-esser that is zero-phase, so timing is unchanged.

    Works on a 128-sample-hop STFT. A frame's hiss band (lo_hz and up) is turned down when it rises above
    a threshold set `below_vowels_db` under the voice's loud vowels. The reduction uses `ratio` and goes at
    most `depth_db` deep, with fast attack and about 40 ms release. Only the hiss band is touched, so vowels
    keep their brightness and the S's stop spiking above them.
    """
    n = len(v)
    win, hop, block = 1024, 128, 2048
    w = np.hanning(win)
    pad = np.concatenate([np.zeros(win), v.astype(np.float64), np.zeros(win + hop)])
    frames = (len(pad) - win) // hop
    f = np.fft.rfftfreq(win, 1 / SR)
    hi_bins, body_bins = f >= lo_hz, (f >= 150) & (f < 3000)

    def spectra(a, b):  # STFT of frames a..b-1
        idx = np.arange(win)[None, :] + hop * np.arange(a, b)[:, None]
        return np.fft.rfft(pad[idx] * w, axis=1)

    hi, body = np.empty(frames), np.empty(frames)
    for a in range(0, frames, block):
        P = np.abs(spectra(a, min(frames, a + block))) ** 2
        hi[a:a + len(P)], body[a:a + len(P)] = P[:, hi_bins].sum(1), P[:, body_bins].sum(1)
    db = lambda x: 10 * np.log10(x + 1e-14)
    loud = db(body) > db(body).max() - 40
    if not loud.any():
        return v
    vowels = loud & (body > 10 * hi)
    vowel_level = np.percentile(db(body[vowels] if vowels.any() else body[loud]), 90)
    over = db(hi) - (vowel_level - below_vowels_db)
    red = np.clip(over * (1 - 1 / ratio), 0, depth_db)            # dB of reduction per frame
    # fast attack (2 frames either side, ~5 ms) and ~40 ms release, run both ways so it stays zero-phase
    red = np.maximum.reduce([np.roll(red, k) for k in (-2, -1, 0, 1, 2)])
    rel = np.exp(-hop / (0.040 * SR))
    for i in range(1, len(red)):
        red[i] = max(red[i], red[i - 1] * rel)
    for i in range(len(red) - 2, -1, -1):
        red[i] = max(red[i], red[i + 1] * rel)
    weight = np.clip((f - lo_hz) / (full_hz - lo_hz), 0, 1)       # smooth crossover into the hiss band
    out = np.zeros(len(pad))
    norm = np.zeros(len(pad))
    for a in range(0, frames, block):
        b = min(frames, a + block)
        gain = 10 ** (-(red[a:b, None] * weight[None, :]) / 20)
        y = np.fft.irfft(spectra(a, b) * gain, win, axis=1) * w
        for k in range(b - a):  # overlap-add with window-power normalization
            s0 = (a + k) * hop
            out[s0:s0 + win] += y[k]
            norm[s0:s0 + win] += w ** 2
    out = out / np.maximum(norm, 1e-8)
    return out[win:win + n].astype(np.float32)


def treat_voice(v: np.ndarray, fx: str, reverb: float, deess_db: float = 12.0) -> tuple[np.ndarray, str]:
    """Mono 48 kHz voice -> stereo (N, 2). Timing is unchanged: the dry signal is never delayed."""
    desc = []
    if fx == "warm":
        n = len(v)
        v = np.frombuffer(subprocess.run(
            ["ffmpeg", "-v", "error", "-f", "f32le", "-ar", str(SR), "-ac", "1", "-i", "pipe:0",
             "-af", WARM_CHAIN, "-f", "f32le", "-ar", str(SR), "-ac", "1", "pipe:1"],
            input=v.astype(np.float32).tobytes(), capture_output=True, check=True).stdout, np.float32)[:n]
        v = np.pad(v, (0, n - len(v)))
        desc.append("warm EQ + gentle compression")
    if deess_db and deess_db > 0:
        v = deess(v, depth_db=deess_db)
        desc.append(f"de-essed (up to {deess_db:g} dB)")
    out = np.stack([v, v], axis=1)
    if reverb and reverb > 0:
        dry_rms = float(np.sqrt(np.mean(v ** 2)) + 1e-9)
        for ch, seed in ((0, 1), (1, 2)):  # slightly different rooms per side = a little width
            wet = _convolve(v, _room_ir(seed=seed))
            wet *= dry_rms / (float(np.sqrt(np.mean(wet ** 2))) + 1e-9)
            out[:, ch] = v + reverb * wet
        desc.append(f"faint room reverb ({reverb:.0%})")
    return out, ", ".join(desc) or "dry"


def build_mix(ep: Episode, video_len: float, bell_times: list[float]) -> tuple[Path, dict]:
    """cache/mix.wav: voice + ambient, 48 kHz stereo, -14 LUFS integrated, -1.5 dBTP."""
    acfg = ep.cfg["ambient"]
    voice, vsr = sf.read(ep.cache / "voice.wav", dtype="float32")
    voice48 = np.frombuffer(subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(ep.cache / "voice.wav"), "-ac", "1", "-ar", str(SR), "-f", "f32le", "-"],
        capture_output=True, check=True).stdout, np.float32)
    n = int(round(video_len * SR))
    v = np.zeros(n, np.float32)
    v[: min(n, len(voice48))] = voice48[:n]
    vcfg = ep.cfg["voice"]
    mix, voice_desc = treat_voice(v, vcfg.get("fx", "warm"), float(vcfg.get("reverb", 0) or 0),
                                  float(vcfg.get("deess", 12) or 0))
    v = mix[:, 0]
    info = {"ambient": "none", "voice_fx": voice_desc}
    preset = acfg.get("preset", "drone")
    if acfg.get("file"):
        bed = np.frombuffer(subprocess.run(
            ["ffmpeg", "-v", "error", "-stream_loop", "-1", "-i", str(ep.dir / acfg["file"]), "-t", f"{video_len:.3f}",
             "-ac", "2", "-ar", str(SR), "-f", "f32le", "-"], capture_output=True, check=True).stdout,
            np.float32).reshape(-1, 2)
        info["ambient"] = f"file {acfg['file']} ({acfg.get('file_credit') or 'credit missing!'})"
    elif preset and preset != "none":
        bed = synth_ambient(preset, video_len, bell_times)
        info["ambient"] = f"synthesized '{preset}' bed" + (f" with {len(bell_times)} bowl strike(s)" if bell_times else "")
    else:
        bed = None
    if bed is not None:
        bed = np.pad(bed, ((0, max(0, n - len(bed))), (0, 0)))[:n]
        gain_db = _rms_db(v) + float(acfg.get("volume_db", -24)) - _rms_db(bed)
        mix += bed * (10 ** (gain_db / 20))
        info["ambient_rel_db"] = float(acfg.get("volume_db", -24))
    pre = ep.cache / "premix.wav"
    sf.write(pre, mix, SR, subtype="FLOAT")

    target = "I=-14:TP=-1.5:LRA=11"
    p1 = subprocess.run(["ffmpeg", "-hide_banner", "-i", str(pre), "-af", f"loudnorm={target}:print_format=json",
                         "-f", "null", "-"], capture_output=True, text=True)
    m = json.loads(re.findall(r"\{[^{}]+\}", p1.stderr)[-1])
    out = ep.cache / "mix.wav"
    af = (f"loudnorm={target}:measured_I={m['input_i']}:measured_TP={m['input_tp']}:"
          f"measured_LRA={m['input_lra']}:measured_thresh={m['input_thresh']}:offset={m['target_offset']}:linear=true")
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(pre), "-af", af, "-ar", str(SR), "-ac", "2",
                    "-c:a", "pcm_s16le", str(out)], check=True)
    info["loudness_in"] = m["input_i"]
    log(f"Audio mix: voice {info['voice_fx']}; {info['ambient']}; normalized to -14 LUFS -> {out.relative_to(ep.dir)}")
    return out, info
