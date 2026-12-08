#!/usr/bin/env python3
"""Search Wikimedia Commons for public-domain / CC0 art and make a contact sheet.

    python tools/find_art.py "Hyakki Yagyo Emaki" "Toriyama Sekien" --limit 12 --sheet art.jpg

Prints every hit that passes the license check (title, size, license) and saves
a numbered contact sheet so you can pick images for an episode's shots.
Add a title with --file "File:Something.jpg" to inspect specific files.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont, ImageOps

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from mythvid.commons import CommonsClient  # noqa: E402

THUMB = 330


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("queries", nargs="*", help="Commons search queries")
    ap.add_argument("--file", action="append", default=[], help="specific File: titles to include")
    ap.add_argument("--limit", type=int, default=12, help="results per query")
    ap.add_argument("--sheet", default="art_candidates.jpg", help="contact sheet output path")
    ap.add_argument("--all-licenses", action="store_true", help="also list non-free files (never usable)")
    args = ap.parse_args()

    cc = CommonsClient()
    titles: list[str] = list(args.file)
    for q in args.queries:
        hits = cc.search(q, limit=args.limit)
        print(f"# {q!r}: {len(hits)} hits")
        titles += hits
    titles = list(dict.fromkeys(titles))
    if not titles:
        print("no results")
        return 1
    infos = cc.file_info(titles)

    rows = []
    for t, info in infos.items():
        ok = info.license_ok
        if not ok and not args.all_licenses:
            continue
        rows.append((t, info, ok))
    print(f"\n{'#':>3}  {'size':>11}  {'license':<22} title")
    for i, (t, info, ok) in enumerate(rows, 1):
        flag = "" if ok else "  (NOT FREE)"
        print(f"{i:>3}  {info.width:>5}x{info.height:<5}  {info.license_short[:22]:<22} {t}{flag}")

    # contact sheet
    font = ImageFont.load_default(size=16)
    cols = 6
    cell_w, cell_h = THUMB, THUMB + 44
    n = len(rows)
    sheet = Image.new("RGB", (cols * cell_w, ((n + cols - 1) // cols) * cell_h), (24, 24, 24))
    draw = ImageDraw.Draw(sheet)
    for i, (t, info, ok) in enumerate(rows):
        x, y = (i % cols) * cell_w, (i // cols) * cell_h
        try:
            path, _ = cc._fetch(cc.thumb_url(info, THUMB), cc.cache_dir / "thumbs")
            im = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
            im.thumbnail((THUMB - 8, THUMB - 8))
            sheet.paste(im, (x + (cell_w - im.width) // 2, y + (THUMB - im.height) // 2))
        except Exception as exc:  # keep going; one bad thumb shouldn't sink the sheet
            draw.text((x + 8, y + 8), f"thumb failed: {exc.__class__.__name__}", fill=(255, 90, 90), font=font)
        label = f"{i + 1}. {t[5:]}"[:38]
        draw.text((x + 6, y + THUMB + 4), label, fill=(255, 255, 255), font=font)
        draw.text((x + 6, y + THUMB + 22), f"{info.width}x{info.height} {info.license_short[:18]}",
                  fill=(170, 170, 170), font=font)
    sheet.save(args.sheet, quality=88)
    print(f"\ncontact sheet: {args.sheet}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
