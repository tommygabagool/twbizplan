"""Shot cuts (4–6 s each, snapped to word boundaries) and 2–3-word caption chunks."""

from __future__ import annotations

import math

from .config import Episode
from .textutil import is_clause_end, is_sentence_end, norm_tokens

# words a caption chunk should not end on, and words a new chunk likes to start with
_BAD_END = {"a", "an", "the", "their", "his", "her", "its", "my", "your", "our", "of", "for", "to", "in", "on",
            "at", "by", "with", "from", "into", "new", "old", "every", "each", "this", "that", "as", "and", "or"}
_GOOD_START = {"and", "but", "or", "for", "to", "in", "on", "at", "by", "with", "from", "of", "then", "so", "if",
               "when", "while", "who", "which", "that"}


# --------------------------------------------------------------------------- shots
def find_phrase(words: list[dict], phrase: str, after: int) -> int:
    target = norm_tokens(phrase)
    flat, owner = [], []
    for i, w in enumerate(words):
        for t in norm_tokens(w["text"]):
            flat.append(t)
            owner.append(i)
    for k in range(len(flat) - len(target) + 1):
        if owner[k] >= after and flat[k : k + len(target)] == target:
            return owner[k]
    raise ValueError(f"shot cue {phrase!r} not found in the narration (searching after word {after})")


def plan_shots(ep: Episode, words: list[dict], voice_end: float) -> tuple[list[dict], float]:
    """Return (shots with start/end/cut times, total video length)."""
    t = ep.cfg["timing"]
    smin, smax = float(t["shot_min"]), float(t["shot_max"])
    tail_lo, tail_hi = t["tail"]
    T_lo = max(float(t["min"]), voice_end + tail_lo)
    T_hi = min(float(t["max"]), voice_end + tail_hi)
    if T_lo > T_hi:
        raise ValueError(f"voice ends at {voice_end:.1f}s, so the video can't be {t['min']}–{t['max']}s long; "
                         "shorten or lengthen the script, or change voice speed")
    n = len(ep.shots)
    if n * smin > T_hi or n * smax < T_lo:
        raise ValueError(f"{n} shots can't each last {smin}–{smax}s in a {T_lo:.1f}–{T_hi:.1f}s video; "
                         f"use {math.ceil(T_lo / smax)}–{math.floor(T_hi / smin)} shots")

    desired, idx, at_idx = [], 0, [0]
    for s in ep.shots[1:]:
        idx = find_phrase(words, s.at, idx)
        desired.append(words[idx]["start"])
        at_idx.append(idx)

    sent_starts = {i for i, w in enumerate(words) if i == 0 or words[i - 1]["sentence"] != w["sentence"]}
    cands = []  # (time, penalty)
    for i, w in enumerate(words[1:], 1):
        gap = w["start"] - words[i - 1]["end"]
        cut = w["start"] - min(0.12, max(0.0, gap) / 2)  # just before the word starts
        cands.append((round(cut, 3), 0.0 if i in sent_starts else 0.35))
    target = float(t["target"])

    def solve(cands):
        cands = sorted(set(cands))
        m = len(cands)
        INF = float("inf")
        cost = [[INF] * m for _ in range(n - 1)]
        back = [[-1] * m for _ in range(n - 1)]
        for j, (cj, pj) in enumerate(cands):
            if smin <= cj <= smax:
                cost[0][j] = abs(cj - desired[0]) + pj
        for i in range(1, n - 1):
            for j, (cj, pj) in enumerate(cands):
                best, arg = INF, -1
                for k in range(j):
                    ck = cands[k][0]
                    if smin <= cj - ck <= smax and cost[i - 1][k] < best:
                        best, arg = cost[i - 1][k], k
                if arg >= 0:
                    cost[i][j] = best + abs(cj - desired[i]) + pj
                    back[i][j] = arg
        best, arg, best_T = INF, -1, None
        for j, (cj, _) in enumerate(cands):
            lo, hi = max(T_lo, cj + smin), min(T_hi, cj + smax)
            if lo > hi or cost[n - 2][j] == INF:
                continue
            T = min(max(target, lo), hi)
            c = cost[n - 2][j] + 0.05 * abs(T - target)
            if c < best:
                best, arg, best_T = c, j, T
        if arg < 0:
            return None
        cuts = [0.0] * (n - 1)
        j = arg
        for i in range(n - 2, -1, -1):
            cuts[i] = cands[j][0]
            j = back[i][j]
        return cuts, best_T

    res = solve(cands) if n > 1 else ([], min(max(target, T_lo), T_hi))
    if res is None:  # allow cuts between words too (crossfades hide them), at a small cost
        extra = [(round(x * 0.1, 3), 0.6) for x in range(int(T_lo * 10))]
        res = solve(cands + extra)
    if res is None:
        raise ValueError("couldn't place cuts so every shot lasts "
                         f"{smin}–{smax}s; move some shot cues ('at') or change the number of shots")
    cuts, T = res
    bounds = [0.0] + cuts + [T]
    shots = []
    for i, s in enumerate(ep.shots):
        shot = {"index": i + 1, "start": round(bounds[i], 3), "end": round(bounds[i + 1], 3),
                "desired": round(([0.0] + desired)[i], 3), "image": s.image}
        if s.punch:  # the camera punches in as this word starts
            pt = words[find_phrase(words, s.punch, at_idx[i])]["start"]
            if not shot["start"] <= pt < shot["end"] - 0.3:
                raise ValueError(f"shot {i + 1}: punch {s.punch!r} is spoken at {pt:.2f}s, outside the shot "
                                 f"({shot['start']:.2f}–{shot['end']:.2f}s)")
            shot["punch_t"] = round(pt, 3)
        shots.append(shot)
    return shots, round(T, 3)


# --------------------------------------------------------------------------- captions
def _split_clause(clause: list[dict], max_words: int) -> list[list[dict]]:
    n = len(clause)
    if n <= max_words:
        return [clause]
    texts = [norm_tokens(w["text"])[:1] or [""] for w in clause]
    texts = [x[0] for x in texts]
    INF = float("inf")
    best = [INF] * (n + 1)
    back = [0] * (n + 1)
    best[0] = 0.0
    for i in range(1, n + 1):
        for size in (2, 3) if max_words >= 3 else (2,):
            j = i - size
            if j < 0 or best[j] == INF:
                continue
            c = best[j] + 0.25  # each extra chunk costs a little
            if i < n:  # a break after word i-1
                if texts[i - 1] in _BAD_END:
                    c += 1.0
                if texts[i] in _GOOD_START:
                    c -= 0.3
            if c < best[i]:
                best[i], back[i] = c, j
    if best[n] == INF:  # e.g. n == 1 can't happen here; fall back to fixed groups
        return [clause[k : k + max_words] for k in range(0, n, max_words)]
    out, i = [], n
    while i > 0:
        out.append(clause[back[i] : i])
        i = back[i]
    return out[::-1]


def caption_chunks(words: list[dict], max_words: int = 3, video_end: float | None = None) -> list[dict]:
    clauses, cur = [], []
    for w in words:
        cur.append(w)
        if is_clause_end(w["text"]):
            clauses.append(cur)
            cur = []
    if cur:
        clauses.append(cur)
    # a lone word ("So", "Then,") joins the next clause of the same sentence — unless it's a label like "Next:"
    merged: list[list[dict]] = []
    for cl in clauses:
        prev = merged[-1] if merged else None
        if (prev and len(prev) == 1 and not is_sentence_end(prev[-1]["text"])
                and not prev[-1]["text"].endswith(":") and prev[-1]["sentence"] == cl[0]["sentence"]):
            merged[-1] = prev + cl
        else:
            merged.append(cl)
    groups = [g for cl in merged for g in _split_clause(cl, max_words)]

    chunks = []
    for k, g in enumerate(groups):
        start = max(0.0, g[0]["start"] - 0.05)
        natural_end = g[-1]["end"] + 0.2
        if k + 1 < len(groups):
            nxt = max(0.0, groups[k + 1][0]["start"] - 0.05)
            end = nxt if nxt - natural_end < 0.35 else natural_end
        else:
            end = natural_end + 0.4
            if video_end:
                end = min(end, video_end)
        end = max(end, start + 0.3)
        chunks.append({"text": " ".join(w["text"] for w in g), "start": round(start, 3), "end": round(end, 3),
                       "word_starts": [w["start"] for w in g]})
    return chunks
