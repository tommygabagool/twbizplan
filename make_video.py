#!/usr/bin/env python3
"""Render a myth episode into a 1080x1920 TikTok video.

    python make_video.py episodes/<slug>            # build everything, then run the checks
    python make_video.py episodes/<slug> --new      # start a new episode from the template
    python make_video.py episodes/<slug> --redo voice   # force a stage: voice | words | images | video
    python make_video.py episodes/<slug> --check    # only re-run the checks on the existing MP4

Each stage caches its output in episodes/<slug>/cache/, so re-running after a
small edit only redoes what changed.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from mythvid import log  # noqa: E402


def rel(p: Path) -> str:
    try:
        return str(Path(p).resolve().relative_to(Path.cwd()))
    except ValueError:
        return str(p)


def new_episode(path: Path) -> int:
    if path.exists():
        print(f"{path} already exists")
        return 1
    shutil.copytree(ROOT / "episodes" / "_template", path)
    print(f"Created {path}. Edit {path / 'episode.yaml'} and {path / 'script.md'}, then run:\n"
          f"  python make_video.py {path}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("episode", help="episode folder, e.g. episodes/tsukumogami-ki")
    ap.add_argument("--new", action="store_true", help="create the folder from episodes/_template")
    ap.add_argument("--redo", action="append", default=[], choices=["voice", "words", "images", "video"],
                    help="force a stage to run again")
    ap.add_argument("--check", action="store_true", help="only run the checks")
    args = ap.parse_args()
    path = Path(args.episode)
    if args.new:
        return new_episode(path)

    from mythvid.config import load_episode

    ep = load_episode(path)
    if args.check:
        from mythvid.check import run_checks

        return 0 if run_checks(ep)["ok"] else 2

    from mythvid.align import word_timings
    from mythvid.audio import build_mix
    from mythvid.check import run_checks
    from mythvid.images import prepare_images, write_credits
    from mythvid.render import make_thumbnail, render_video
    from mythvid.timeline import caption_chunks, find_phrase, plan_shots
    from mythvid.tts import synthesize

    t0 = time.time()
    log(f"Episode '{ep.slug}': {ep.word_count()} words of narration, {len(ep.shots)} shots")
    if not 150 <= ep.word_count() <= 160:
        log(f"  note: narration is {ep.word_count()} words (aim for 150–160)")

    log("1/6 Images")
    if "images" in args.redo:
        shutil.rmtree(ep.cache / "images", ignore_errors=True)
        shutil.rmtree(ep.cache / "pages", ignore_errors=True)
    images = prepare_images(ep)

    log("2/6 Voiceover")
    voice = synthesize(ep, force="voice" in args.redo)

    log("3/6 Word timings (faster-whisper)")
    words = word_timings(ep, voice, force="words" in args.redo or "voice" in args.redo)
    w = words["words"]

    log("4/6 Timeline")
    shots, T = plan_shots(ep, w, voice["duration"])
    chunks = caption_chunks(w, int(ep.cfg["captions"]["max_words"]), T)
    for s in shots:
        log(f"  shot {s['index']:>2}: {s['start']:6.2f}–{s['end']:6.2f}s ({s['end'] - s['start']:.2f}s)")
    bells, idx = [], 0
    for phrase in ep.cfg["ambient"].get("bells") or []:
        idx = find_phrase(w, phrase, 0)
        bells.append(max(0.0, w[idx]["start"] - 0.05))
    log(f"  video length {T:.2f}s, {len(chunks)} caption chunks")
    (ep.cache / "timeline.json").write_text(json.dumps({"T": T, "shots": shots, "chunks": chunks}, indent=1))

    log("5/6 Audio mix + render")
    mix, audio_info = build_mix(ep, T, bells)
    layout = render_video(ep, images, shots, chunks, T, mix)
    make_thumbnail(ep, images)
    credits = write_credits(ep, images, shots, voice, audio_info)
    log(f"  credits: {rel(credits)}")

    log("6/6 Checks")
    report = run_checks(ep, layout)
    log(f"Done in {time.time() - t0:.0f}s -> {rel(ep.mp4)}"
        + ("" if report["ok"] else "  (some checks FAILED — see output/check/report.md)"))
    return 0 if report["ok"] else 2


if __name__ == "__main__":
    sys.exit(main())
