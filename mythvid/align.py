"""Word-level timings: faster-whisper timestamps mapped onto the script's own words.

Captions show the script's spelling and punctuation, timed by what whisper heard.
Matching is done one voice unit at a time inside that unit's known audio span,
so a misheard word can never drag the rest of the captions out of sync.
A unit is whatever the voice read in one go: a whole beat (default) or one sentence.
"""

from __future__ import annotations

import json
import os
import subprocess
from difflib import SequenceMatcher
from pathlib import Path

import numpy as np

from . import log
from .config import Episode
from .textutil import is_sentence_end, norm, norm_tokens, words

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")  # plain HTTPS downloads work behind strict proxies

_MODELS: dict = {}

# words whisper often writes differently from the script; both sides are mapped to one spelling
_SAME = {"eight": "ate", "two": "to", "too": "to", "four": "for", "won": "one", "their": "there",
         "theyre": "there", "knew": "new", "knight": "night", "buy": "by", "bye": "by", "write": "right",
         "rite": "right", "hour": "our", "son": "sun", "see": "sea", "prey": "pray", "sole": "soul",
         "tail": "tale", "grate": "great", "wait": "weight", "wood": "would", "wear": "where",
         "weather": "whether", "witch": "which", "whole": "hole", "dye": "die", "mourning": "morning",
         "allowed": "aloud", "heard": "herd", "peace": "piece", "threw": "through", "thru": "through"}


def _canon(tokens: list[str]) -> list[str]:
    return [_SAME.get(t, t) for t in tokens]


def load16k(path: str | Path) -> np.ndarray:
    raw = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(path), "-vn", "-ac", "1", "-ar", "16000", "-f", "f32le", "pipe:1"],
        capture_output=True, check=True,
    ).stdout
    return np.frombuffer(raw, np.float32).copy()


def transcribe(audio_path: str | Path, model_name: str = "small.en") -> list[dict]:
    from faster_whisper import WhisperModel

    if model_name not in _MODELS:
        log(f"Loading faster-whisper model {model_name}…")
        _MODELS[model_name] = WhisperModel(model_name, device="cpu", compute_type="int8")
    segments, _ = _MODELS[model_name].transcribe(
        load16k(audio_path), language="en", word_timestamps=True, beam_size=5,
        condition_on_previous_text=False, vad_filter=False,
    )
    return [
        {"word": w.word.strip(), "start": float(w.start), "end": float(w.end), "p": float(w.probability)}
        for seg in segments for w in seg.words if w.word.strip()
    ]


def _spread(i1: int, i2: int, a: float, b: float, lens: list[int], times: list) -> None:
    tot = float(sum(lens[i1:i2])) or 1.0
    acc = 0.0
    for i in range(i1, i2):
        times[i] = (a + (b - a) * acc / tot, a + (b - a) * (acc + lens[i]) / tot)
        acc += lens[i]


def align_words(ref_words: list[str], hyp: list[dict], span: tuple[float, float]) -> tuple[list[tuple], int, int]:
    """Map display words to times. Returns ([(start, end, matched)], n_matched_tokens, n_tokens)."""
    ref_tok, owner = [], []
    for i, w in enumerate(ref_words):
        toks = _canon(norm_tokens(w)) or [norm(w) or "_"]
        ref_tok += toks
        owner += [i] * len(toks)
    hyp_tok, hyp_t = [], []
    for h in hyp:
        toks = _canon(norm_tokens(h["word"]))
        n = len(toks)
        for k, t in enumerate(toks):
            a = h["start"] + (h["end"] - h["start"]) * k / n
            hyp_tok.append(t)
            hyp_t.append((a, h["start"] + (h["end"] - h["start"]) * (k + 1) / n))

    times: list = [None] * len(ref_tok)
    exact = [False] * len(ref_tok)
    lens = [max(1, len(t)) for t in ref_tok]
    for tag, i1, i2, j1, j2 in SequenceMatcher(None, ref_tok, hyp_tok, autojunk=False).get_opcodes():
        if tag == "equal":
            for k in range(i2 - i1):
                times[i1 + k] = hyp_t[j1 + k]
                exact[i1 + k] = True
        elif tag == "replace":  # e.g. 'tsukumogami' heard as 'tsukumigami', or '100' vs 'a hundred'
            _spread(i1, i2, hyp_t[j1][0], hyp_t[j2 - 1][1], lens, times)
            if "".join(ref_tok[i1:i2]) == "".join(hyp_tok[j1:j2]):  # 'every one' / 'everyone', 'cast offs'
                exact[i1:i2] = [True] * (i2 - i1)

    # fill gaps by interpolating between known neighbours (or the sentence span)
    s0, s1 = span
    i = 0
    while i < len(times):
        if times[i] is not None:
            i += 1
            continue
        j = i
        while j < len(times) and times[j] is None:
            j += 1
        left = times[i - 1][1] if i > 0 else s0
        right = times[j][0] if j < len(times) else s1
        if right < left:
            right = left
        _spread(i, j, left, right, lens, times)
        i = j

    # clamp to the sentence span and keep monotonic
    out = []
    prev_end = s0
    for wi in range(len(ref_words)):
        ks = [k for k, o in enumerate(owner) if o == wi]
        st = min(times[k][0] for k in ks)
        en = max(times[k][1] for k in ks)
        st = min(max(st, prev_end, s0), s1)
        en = min(max(en, st + 0.04), s1)
        out.append((st, en, all(exact[k] for k in ks)))
        prev_end = st
    return out, sum(exact), len(ref_tok)


def word_timings(ep: Episode, voice_meta: dict, force: bool = False) -> dict:
    """Write cache/words.json: every script word with start/end in video time."""
    out = ep.cache / "words.json"
    if not force and out.exists():
        data = json.loads(out.read_text())
        if data.get("voice_signature") == voice_meta["signature"]:
            log(f"Word timings up to date ({data['match_rate']:.0%} of words matched exactly)")
            return data
    hyp = transcribe(ep.cache / "voice.wav", ep.cfg["whisper"]["model"])
    all_words, matched, total, sentence = [], 0, 0, 0
    for ui, s in enumerate(voice_meta["units"]):
        s0, s1 = s["start"], s["end"]
        h = [w for w in hyp if s0 - 0.25 <= (w["start"] + w["end"]) / 2 <= s1 + 0.25]
        ref = words(s["text"])
        timed, m, n = align_words(ref, h, (s0, s1))
        matched, total = matched + m, total + n
        for w, (st, en, ok) in zip(ref, timed):
            all_words.append({"text": w, "start": round(st, 3), "end": round(en, 3), "sentence": sentence,
                              "unit": ui, "beat": s["beat"], "exact": ok})
            if is_sentence_end(w):
                sentence += 1
        if all_words and not is_sentence_end(all_words[-1]["text"]):
            sentence += 1  # a unit always ends a sentence
    data = {"voice_signature": voice_meta["signature"], "match_rate": matched / max(1, total), "words": all_words,
            "asr": hyp}
    out.write_text(json.dumps(data, indent=1))
    log(f"Word timings: {len(all_words)} words, {data['match_rate']:.0%} matched exactly")
    return data
