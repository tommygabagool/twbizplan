# Render check

File: `bona-dea.mp4`  
Duration: 59.18s

- ✅ **format** — h264 1080x1920 30 fps yuv420p, audio aac 48000 Hz
- ✅ **duration** — 59.18s (allowed 55.0–62.0s)
- ✅ **file size** — 45.9 MB (kept under 50 MB; TikTok's app upload limit is 72 MB on Android)
- ✅ **review frames not black** — mean luma 99, 107, 90, 130, 86
- ✅ **no black frames** — none detected
- ✅ **hook lands < 2s** — first sentence spoken by 1.44s (last word 'girl.' ends)
- ✅ **shot cadence 4–6s** — 12 shots, 4.10–6.00s each
- ✅ **captions in safe zone** — all 70 captions inside x 43–918, y 153–1536 (rightmost edge 895px, lowest edge 1302px)
- ✅ **title in safe zone** — title 158px spans x 77–1013, y 318–696: whole in the profile grid's 3:4 crop (y ≥ 280), so below the top tabs too, and above the button rail (y < 902), clear of the bottom 20%
- ✅ **captions readable** — font 76–84px Inter Black, 9px black outline, ≤2 lines, 2–3 words each
- ✅ **captions in sync** — voice offset in the MP4 +0 ms; caption vs heard word over 70 captions: mean 50 ms, 90% within 70 ms, worst 170 ms (captions appear 50 ms early on purpose)
- ✅ **smooth S's** — loudest S's sit -8.9 dB vs the loud vowels (typical S -14.1 dB); harsh at > -4 dB

Frames: `frame_0s.png`, `frame_15s.png`, `frame_30s.png`, `frame_45s.png`, `frame_final.png`
(the `_safezone` versions shade TikTok's button rail, caption area and top tabs)
