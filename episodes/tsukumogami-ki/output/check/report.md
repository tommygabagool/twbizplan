# Render check

File: `tsukumogami-ki.mp4`  
Duration: 59.92s

- ✅ **format** — h264 1080x1920 30 fps yuv420p, audio aac 48000 Hz
- ✅ **duration** — 59.92s (allowed 55.0–62.0s)
- ✅ **review frames not black** — mean luma 147, 168, 155, 161, 179
- ✅ **no black frames** — none detected
- ✅ **hook lands < 2s** — first sentence spoken by 1.76s (last word 'revenge.' ends)
- ✅ **shot cadence 4–6s** — 13 shots, 4.02–6.00s each
- ✅ **captions in safe zone** — all 66 captions inside x 43–918, y 153–1536 (rightmost edge 896px, lowest edge 1302px)
- ✅ **title in safe zone** — title 150px spans x 66–1010, y 242–800: below the top tabs (y ≥ 153) and above the button rail (y < 902), clear of the bottom 20%
- ✅ **captions readable** — font 84–84px Inter Black, 9px black outline, ≤2 lines, 1–3 words each
- ✅ **captions in sync** — voice offset in the MP4 +0 ms; caption vs heard word over 66 captions: mean 50 ms, 90% within 70 ms, worst 90 ms (captions appear 50 ms early on purpose)
- ✅ **smooth S's** — loudest S's sit -7.5 dB vs the loud vowels (typical S -13.6 dB); harsh at > -4 dB

Frames: `frame_0s.png`, `frame_15s.png`, `frame_30s.png`, `frame_45s.png`, `frame_final.png`
(the `_safezone` versions shade TikTok's button rail, caption area and top tabs)
