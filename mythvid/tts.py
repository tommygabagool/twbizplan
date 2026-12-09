"""Text-to-speech: OpenAI (if OPENAI_API_KEY) -> edge-tts -> Kokoro (local, free), or ElevenLabs when an
episode sets `voice.provider: elevenlabs`.

Each sentence is synthesized separately, trimmed, and joined with controlled
pauses, so sentence boundaries are known exactly. The speaking speed is then
adjusted until the finished video lands inside the allowed duration.
"""

from __future__ import annotations

import asyncio
import hashlib
import io
import json
import os
import re
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf

from . import cache_root, log
from .config import Episode

SR = 24000
KOKORO_FILES = {
    "kokoro-v1.0.onnx": "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/kokoro-v1.0.onnx",
    "voices-v1.0.bin": "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/voices-v1.0.bin",
}


# --------------------------------------------------------------------------- audio utils
def decode_to_array(data_or_path, sr: int = SR) -> np.ndarray:
    """Decode any audio (bytes or path) to mono float32 at `sr` using ffmpeg."""
    src = "pipe:0" if isinstance(data_or_path, (bytes, bytearray)) else str(data_or_path)
    proc = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", src, "-ac", "1", "-ar", str(sr), "-f", "f32le", "pipe:1"],
        input=data_or_path if isinstance(data_or_path, (bytes, bytearray)) else None,
        capture_output=True,
        check=True,
    )
    return np.frombuffer(proc.stdout, np.float32).copy()


def trim_silence(x: np.ndarray, sr: int = SR, thresh_db: float = -42.0, pre: float = 0.03, post: float = 0.09,
                 speech_db: float = -30.0) -> np.ndarray:
    """Cut leading/trailing silence, plus stray breaths or clicks the model leaves after the last word:
    keep from the onset of the first speech-level frame to where the last one has decayed."""
    hop = int(sr * 0.01)
    if len(x) < hop * 3:
        return x
    frames = len(x) // hop
    rms = np.sqrt(np.mean(x[: frames * hop].reshape(frames, hop) ** 2, axis=1) + 1e-12)
    db = 20 * np.log10(rms / (np.max(np.abs(x)) + 1e-9))
    speech = np.where(db > speech_db)[0]
    if len(speech) == 0:
        return x
    first, last = int(speech[0]), int(speech[-1])
    while first > 0 and db[first - 1] > thresh_db:  # walk back to the soft onset
        first -= 1
    while last < frames - 1 and db[last + 1] > thresh_db:  # and forward through the natural decay
        last += 1
    a = max(0, first * hop - int(pre * sr))
    b = min(len(x), (last + 1) * hop + int(post * sr))
    out = x[a:b].copy()
    fade = min(len(out) // 4, int(0.012 * sr))
    if fade > 0:
        out[:fade] *= np.linspace(0, 1, fade, dtype=np.float32)
        out[-fade:] *= np.linspace(1, 0, fade, dtype=np.float32)
    return out


# --------------------------------------------------------------------------- providers
class Kokoro:
    name = "kokoro"

    def __init__(self, cfg: dict):
        from kokoro_onnx import Kokoro as _K

        d = Path(cache_root()) / "kokoro"
        d.mkdir(parents=True, exist_ok=True)
        for fname, url in KOKORO_FILES.items():
            if not (d / fname).exists():
                log(f"Downloading Kokoro voice model file {fname} (one time)…")
                subprocess.run(["curl", "-sSfL", "-o", str(d / fname), url], check=True)
        self.k = _K(str(d / "kokoro-v1.0.onnx"), str(d / "voices-v1.0.bin"))
        self.voice = cfg.get("voice", "bm_george")
        self.lang = cfg.get("lang") or ("en-gb" if self.voice.startswith("b") else "en-us")

    def describe(self) -> str:
        return f"Kokoro-82M (Apache-2.0, runs locally), voice {self.voice}"

    def synth(self, text: str, speed: float) -> np.ndarray:
        samples, sr = self.k.create(text, voice=self.voice, speed=float(speed), lang=self.lang)
        x = np.asarray(samples, np.float32)
        return x if sr == SR else decode_to_array(_wav_bytes(x, sr))


class EdgeTTS:
    name = "edge"

    def __init__(self, cfg: dict):
        import edge_tts  # noqa: F401

        self.voice = cfg.get("voice", "en-GB-RyanNeural")

    def describe(self) -> str:
        return f"Microsoft Edge TTS (edge-tts), voice {self.voice}"

    def synth(self, text: str, speed: float) -> np.ndarray:
        import edge_tts

        rate = f"{round((speed - 1) * 100):+d}%"

        async def run() -> bytes:
            buf = bytearray()
            async for chunk in edge_tts.Communicate(text, self.voice, rate=rate).stream():
                if chunk["type"] == "audio":
                    buf += chunk["data"]
            return bytes(buf)

        data = asyncio.run(asyncio.wait_for(run(), timeout=60))
        if not data:
            raise RuntimeError("edge-tts returned no audio")
        return decode_to_array(data)


class OpenAITTS:
    name = "openai"

    def __init__(self, cfg: dict):
        self.key = os.environ.get("OPENAI_API_KEY", "")
        if not self.key:
            raise RuntimeError("OPENAI_API_KEY is not set")
        self.model = cfg.get("model", "gpt-4o-mini-tts")
        self.voice = cfg.get("voice", "fable")
        self.instructions = cfg.get("instructions", "")

    def describe(self) -> str:
        return f"OpenAI {self.model}, voice {self.voice}"

    def synth(self, text: str, speed: float) -> np.ndarray:
        import requests

        body = {"model": self.model, "voice": self.voice, "input": text, "response_format": "wav", "speed": speed}
        if self.instructions and "gpt-4o" in self.model:
            body["instructions"] = self.instructions
        r = requests.post(
            "https://api.openai.com/v1/audio/speech",
            headers={"Authorization": f"Bearer {self.key}"},
            json=body,
            timeout=120,
        )
        r.raise_for_status()
        return decode_to_array(r.content)


# ElevenLabs' built-in voices: any API key can use these IDs without adding them to the account.
ELEVEN_VOICES = {
    # ElevenLabs' built-in ("premade") voices: free on every plan, including through the API
    "george": "JBFqnCBsd6RMkjVDRZzb",   # British, middle-aged, warm storyteller
    "daniel": "onwK4e9ZLuTAKqWW03F9",   # British, middle-aged, steady broadcaster
    "brian": "nPczCjzI2devNBz1zQrb",    # American, middle-aged, deep and resonant
    "bill": "pqHfZKP75CvOlQylNhV4",     # American, older, wise and mature
    "roger": "CwhRBWXzGAHq8TQ4Fs17",    # American, middle-aged, laid-back, resonant
    "eric": "cjVigY5qzO86Huf0OWal",     # American, middle-aged, smooth
    "chris": "iP95p4xoKVk53GoZ742B",    # American, middle-aged, down-to-earth
    "adam": "pNInz6obpgDQGcFmaJgB",     # American, middle-aged, firm
    "callum": "N2lVS1w4EtoT3dr4eOWO",   # American, middle-aged, husky character voice
    "charlie": "IKne3meq5aSn9XLyUdCD",  # Australian, young, energetic
    "harry": "SOYHLrjzK2X1ezoPC6cr",    # American, young, rough character voice
    "liam": "TX3LPaxmHKxFdv7VOQHJ",     # American, young, social-media energy
    "will": "bIHbv24MWmeRgasZH58o",     # American, young, relaxed
    "river": "SAz9YHcvj6GT2YYXdXww",    # American, gender-neutral, calm
    "alice": "Xb7hH8MSUJpSbSDYk0k2",    # British, middle-aged, clear educator
    "lily": "pFZP5JQG7iQjIQuC4Bku",     # British, middle-aged, velvety
    "sarah": "EXAVITQu4vr4xnSDxMaL",    # American, young, reassuring
    "matilda": "XrExE9yKIg1WjnnlVkGX",  # American, middle-aged, professional
    "bella": "hpp4J3VqNfWAUOO0d1Us",    # American, middle-aged, bright, warm
    "jessica": "cgSgspJ2msm6clMCkdW9",  # American, young, playful
    "laura": "FGY2WhTYpPnrIDTdsKH5",    # American, young, quirky
}


class ElevenLabsTTS:
    """ElevenLabs text-to-speech. `voice` is a voice ID or one of the built-in names in ELEVEN_VOICES.

    The API key comes from ELEVENLABS_API_KEY. In a cloud session whose network proxy injects the key,
    the variable can be left unset. Each unit is sent with the neighbouring units as context, so the
    intonation carries across beats. Results are cached per unit, so a re-render costs no characters."""

    name = "elevenlabs"
    uses_context = True
    metered = True  # charged per character: see synthesize()

    def __init__(self, cfg: dict):
        self.key = os.environ.get("ELEVENLABS_API_KEY", "") or "proxy-injected"
        v = str(cfg.get("voice", "george"))
        self.voice_id = ELEVEN_VOICES.get(v.lower(), v)
        self.voice_name = cfg.get("name") or v
        self.model = cfg.get("model", "eleven_multilingual_v2")
        self.settings = {
            "stability": float(cfg.get("stability", 0.5)),          # lower = more expressive, higher = steadier
            "similarity_boost": float(cfg.get("similarity_boost", 0.75)),
            "style": float(cfg.get("style", 0.0)),
            "use_speaker_boost": bool(cfg.get("speaker_boost", True)),
        }
        self.host = cfg.get("host", "https://api.elevenlabs.io").rstrip("/")

    def describe(self) -> str:
        return f"ElevenLabs {self.model}, voice {self.voice_name} ({self.voice_id})"

    def synth(self, text: str, speed: float, prev: str | None = None, nxt: str | None = None) -> np.ndarray:
        import requests

        body = {"text": text, "model_id": self.model,
                "voice_settings": {**self.settings, "speed": float(np.clip(speed, 0.7, 1.2))}}
        if prev:
            body["previous_text"] = prev
        if nxt:
            body["next_text"] = nxt
        r = requests.post(f"{self.host}/v1/text-to-speech/{self.voice_id}", params={"output_format": "mp3_44100_128"},
                          headers={"xi-api-key": self.key, "Content-Type": "application/json"}, json=body, timeout=180)
        if r.status_code in (401, 403):
            raise RuntimeError(f"ElevenLabs refused the request (HTTP {r.status_code}): {r.text[:200]}. "
                               "Set ELEVENLABS_API_KEY to a key with the text_to_speech permission.")
        if r.status_code == 402:  # e.g. library voices need a paid plan when used through the API
            try:
                msg = r.json()["detail"]["message"]
            except Exception:
                msg = r.text[:200]
            raise RuntimeError(f"ElevenLabs: {msg}")
        r.raise_for_status()
        return decode_to_array(r.content)


def atempo(x: np.ndarray, factor: float) -> np.ndarray:
    """Change speech speed without changing pitch (factor > 1 = faster)."""
    factor = float(np.clip(factor, 0.5, 2.0))
    proc = subprocess.run(
        ["ffmpeg", "-v", "error", "-f", "f32le", "-ar", str(SR), "-ac", "1", "-i", "pipe:0",
         "-filter:a", f"atempo={factor:.4f}", "-f", "f32le", "pipe:1"],
        input=x.astype(np.float32).tobytes(), capture_output=True, check=True,
    )
    return np.frombuffer(proc.stdout, np.float32).copy()


def _wav_bytes(x: np.ndarray, sr: int) -> bytes:
    buf = io.BytesIO()
    sf.write(buf, x, sr, format="WAV", subtype="FLOAT")
    return buf.getvalue()


def pick_provider(vcfg: dict):
    wanted = vcfg.get("provider", "auto")
    order = {"auto": ["openai", "edge", "kokoro"], "openai": ["openai"], "edge": ["edge"], "kokoro": ["kokoro"],
             "elevenlabs": ["elevenlabs"]}
    if wanted not in order:
        raise ValueError(f"voice.provider must be auto, openai, elevenlabs, edge or kokoro (got {wanted!r})")
    errors = []
    for name in order[wanted]:
        try:
            if name == "openai":
                p = OpenAITTS(vcfg.get("openai", {}))
            elif name == "elevenlabs":
                p = ElevenLabsTTS(vcfg.get("elevenlabs", {}))
            elif name == "edge":
                p = EdgeTTS(vcfg.get("edge", {}))
                p.synth("Test.", 1.0)  # probe: edge-tts needs a WebSocket connection to Microsoft
            else:
                p = Kokoro(vcfg.get("kokoro", {}))
            return p
        except Exception as exc:  # fall through to the next provider
            errors.append(f"{name}: {exc.__class__.__name__}: {str(exc)[:120]}")
            if wanted != "auto":
                raise
            log(f"TTS provider {name} unavailable ({errors[-1]}); trying the next one")
    raise RuntimeError("No TTS provider worked:\n" + "\n".join(errors))


# --------------------------------------------------------------------------- main entry
def spoken(text: str, say: dict) -> str:
    """Apply pronunciation overrides (display word -> what the voice should say)."""
    for k, v in (say or {}).items():
        text = re.sub(rf"(?<![\w']){re.escape(k)}(?![\w'])", v, text)
    return text


def synthesize(ep: Episode, force: bool = False) -> dict:
    """Create cache/voice.wav (lead-in included) + cache/voice.json. Returns the manifest."""
    vcfg, tcfg = ep.cfg["voice"], ep.cfg["timing"]
    out_wav, out_json = ep.cache / "voice.wav", ep.cache / "voice.json"
    synth_cfg = {k: v for k, v in vcfg.items() if k not in ("fx", "reverb", "deess")}  # fx are applied at the mix
    sig = hashlib.sha1(json.dumps([synth_cfg, tcfg, ep.voice_units()], sort_keys=True).encode()).hexdigest()[:12]
    if not force and out_wav.exists() and out_json.exists():
        meta = json.loads(out_json.read_text())
        if meta.get("signature") == sig:
            log(f"Voiceover up to date ({meta['provider_desc']}, {meta['duration']:.2f}s)")
            return meta

    provider = pick_provider(vcfg)
    log(f"Voice: {provider.describe()}")
    sents = ep.voice_units()
    tts_dir = ep.cache / "tts"
    tts_dir.mkdir(exist_ok=True)
    tail_lo, tail_hi = tcfg["tail"]
    lead = float(tcfg["lead_in"])
    goal_voice = tcfg["target"] - lead - (tail_lo + tail_hi) / 2  # speech + pauses we want

    pcfg = vcfg.get(provider.name)
    speed = float(pcfg.get("speed", 1.0)) if isinstance(pcfg, dict) else 1.0
    # A metered provider (charged per character) re-voices the script at most once; small corrections are
    # made by time-stretching instead, which costs nothing.
    metered = getattr(provider, "metered", False)
    tempo = 1.0
    stretch = False  # time-stretch the speech to the target instead of re-voicing it
    for attempt in range(2 if metered else 4):
        clips = []
        for i, s in enumerate(sents):
            text = spoken(s["text"], vcfg.get("say"))
            ctx = {}
            if getattr(provider, "uses_context", False):  # neighbouring units help the intonation flow
                ctx = {"prev": spoken(sents[i - 1]["text"], vcfg.get("say")) if i > 0 else None,
                       "nxt": spoken(sents[i + 1]["text"], vcfg.get("say")) if i + 1 < len(sents) else None}
            ctx_tag = f"|{ctx.get('prev')}|{ctx.get('nxt')}" if ctx else ""
            key = hashlib.sha1(f"{provider.describe()}|{speed:.3f}|{text}|trim2{ctx_tag}".encode()).hexdigest()[:16]
            f = tts_dir / f"{key}.wav"
            if f.exists():
                x, _ = sf.read(f, dtype="float32")
            else:
                x = trim_silence(provider.synth(text, speed, **ctx))
                sf.write(f, x, SR, subtype="FLOAT")
            clips.append(x)
        pauses = []
        for i in range(len(sents) - 1):
            new_beat = sents[i + 1]["beat"] != sents[i]["beat"]
            pauses.append(float(vcfg["beat_pause"] if new_beat else vcfg["sentence_pause"]))
        speech = sum(len(c) for c in clips) / SR
        voice_len = speech + sum(pauses)
        total_lo, total_hi = lead + voice_len + tail_lo, lead + voice_len + tail_hi
        log(f"TTS pass {attempt + 1}: speed {speed:.3f} -> voice {voice_len:.2f}s "
            f"(video {total_lo:.1f}–{total_hi:.1f}s)")
        in_range = total_lo <= tcfg["max"] and total_hi >= tcfg["min"]
        if in_range and abs(voice_len - goal_voice) < 1.5:
            break
        if metered and abs(speech / max(1.0, goal_voice - sum(pauses)) - 1) <= 0.08:
            stretch = True  # close enough to stretch rather than pay for another pass
            break
        # speech time scales ~1/speed; pauses stay fixed
        new_speed = speed * speech / max(1.0, goal_voice - sum(pauses))
        new_speed = float(np.clip(new_speed, 0.8, 1.3))
        if abs(new_speed - speed) < 0.005:
            break
        speed = new_speed

    if stretch or lead + speech + sum(pauses) + tail_lo > tcfg["max"] or \
            lead + speech + sum(pauses) + tail_hi < tcfg["min"]:
        factor = speech / max(1.0, goal_voice - sum(pauses))
        why = "Fitting without re-voicing" if stretch else "Speed limits reached"
        log(f"{why}; time-stretching speech by {factor:.3f} with ffmpeg atempo")
        clips = [atempo(c, factor) for c in clips]
        tempo = factor

    # assemble with lead-in and pauses, recording each unit's span
    parts = [np.zeros(int(lead * SR), np.float32)]
    t = lead
    spans = []
    for i, (s, c) in enumerate(zip(sents, clips)):
        spans.append({"beat": s["beat"], "text": s["text"], "start": round(t, 3), "end": round(t + len(c) / SR, 3)})
        parts.append(c)
        t += len(c) / SR
        if i < len(pauses):
            parts.append(np.zeros(int(pauses[i] * SR), np.float32))
            t += pauses[i]
    audio = np.concatenate(parts)
    peak = float(np.max(np.abs(audio)) or 1.0)
    audio = (audio / peak * 0.89).astype(np.float32)  # -1 dBFS peak; loudness is set at the mix
    sf.write(out_wav, audio, SR, subtype="FLOAT")

    meta = {
        "signature": sig,
        "provider": provider.name,
        "provider_desc": provider.describe(),
        "speed": round(speed, 3),
        "tempo": round(tempo, 3),  # time-stretch applied after synthesis (1 = none)
        "lead_in": lead,
        "duration": round(len(audio) / SR, 3),
        "unit": vcfg.get("unit", "beat"),
        "units": spans,
    }
    out_json.write_text(json.dumps(meta, indent=1))
    log(f"Voiceover: {meta['duration']:.2f}s at speed {speed:.2f} -> {out_wav.relative_to(ep.dir)}")
    return meta
