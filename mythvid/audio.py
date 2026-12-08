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
    info = {"ambient": "none"}
    mix = np.stack([v, v], axis=1)
    preset = acfg.get("preset", "drone")
    if acfg.get("file"):
        bed = np.frombuffer(subprocess.run(
            ["ffmpeg", "-v", "error", "-stream_loop", "-1", "-i", str(ep.dir / acfg["file"]), "-t", f"{video_len:.3f}",
             "-ac", "2", "-ar", str(SR), "-f", "f32le", "-"], capture_output=True, check=True).stdout,
            np.float32).reshape(-1, 2)
        info = {"ambient": f"file {acfg['file']} ({acfg.get('file_credit') or 'credit missing!'})"}
    elif preset and preset != "none":
        bed = synth_ambient(preset, video_len, bell_times)
        info = {"ambient": f"synthesized '{preset}' bed" + (f" with {len(bell_times)} bowl strike(s)" if bell_times else "")}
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
    log(f"Audio mix: {info['ambient']}; normalized to -14 LUFS -> {out.relative_to(ep.dir)}")
    return out, info
