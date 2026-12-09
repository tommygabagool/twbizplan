# Render check

File: `ara-the-beautiful.mp4`  
Duration: 60.84s

- ✅ **format** — h264 1080x1920 30 fps yuv420p, audio aac 48000 Hz
- ✅ **duration** — 60.84s (allowed 55.0–62.0s)
- ✅ **file size** — 44.8 MB (kept under 50 MB; TikTok's app upload limit is 72 MB on Android)
- ✅ **review frames not black** — mean luma 116, 49, 142, 89, 95
- ✅ **no black frames** — none detected
- ✅ **hook lands < 2s** — first sentence spoken by 1.10s (last word 'queen.' ends)
- ✅ **shot cadence 4–6s** — 13 shots, 4.00–5.74s each
- ✅ **captions in safe zone** — all 67 captions inside x 43–918, y 153–1536 (rightmost edge 877px, lowest edge 1302px)
- ✅ **title in safe zone** — title 150px spans x 65–1021, y 242–771: below the top tabs (y ≥ 153) and above the button rail (y < 902), clear of the bottom 20%
- ✅ **captions readable** — font 84–84px Inter Black, 9px black outline, ≤2 lines, 2–3 words each
- ✅ **captions in sync** — voice offset in the MP4 +0 ms; caption vs heard word over 67 captions: mean 58 ms, 90% within 84 ms, worst 210 ms (captions appear 50 ms early on purpose)
- ✅ **smooth S's** — loudest S's sit -8.6 dB vs the loud vowels (typical S -14.4 dB); harsh at > -4 dB

Frames: `frame_0s.png`, `frame_15s.png`, `frame_30s.png`, `frame_45s.png`, `frame_final.png`
(the `_safezone` versions shade TikTok's button rail, caption area and top tabs)
