# Myth shorts: video pipeline

Turns an obscure myth or legend into a 60-second vertical TikTok video:

- 1080×1920, 30 fps, H.264/AAC, 55–62 s long
- voiceover, Ken Burns motion over public-domain art, and burned-in word-timed captions
- a quiet ambient bed and no music, so posts stay eligible for TikTok Promote

Each episode lives in its own folder:

```
episodes/<slug>/
  episode.yaml   script beats (with sources), title, caption, hashtags, shots, voice, ambient
  script.md      the narration with the source for each beat, for review
  credits.txt    written by the build: every image URL and license, plus voice, fonts and tools
  output/        <slug>.mp4, thumbnail.jpg, layout.json, check/ (review frames + report.md)
  cache/         TTS, word timings, downloads (git-ignored, safe to delete)
```

## Weekly routine

1. Pick the story from `episodes/BACKLOG.md`.
2. Create the episode folder:
   ```
   python make_video.py episodes/<slug> --new
   ```
3. Write the script in `episode.yaml` and `script.md`:
   - 150–160 words
   - a hook that lands in under 2 s
   - one arc: setup, twist, strange ending
   - told as legend, with a source on every beat
   - optionally, a one-line tease for the next myth at the end
4. Find art. This tool searches Commons and keeps only public-domain and CC0 files:
   ```
   python tools/find_art.py "tsukumogami emaki" "hyakki yagyo" --sheet sheet.jpg
   ```
   Add 10–15 shots with an `at:` cue phrase each. The cue is where the cut should land; cuts are placed every 4–6 s.
5. Optional: audition ElevenLabs voices on a few lines of the script (samples go to `episodes/<slug>/voice_samples/`):
   ```
   python tools/find_voice.py try episodes/<slug> george daniel brian --beats 1 2 6
   python tools/find_voice.py similar episodes/<slug>     # library voices that sound like the current narration
   python tools/find_voice.py previews episodes/<slug> 1 3 bill roger   # free preview clips: list numbers or built-in names
   ```
   Built-in voices (the names in `ELEVEN_VOICES` in `mythvid/tts.py`) work on ElevenLabs' free plan. Library voices need a paid plan when used through the API.
6. Render:
   ```
   python make_video.py episodes/<slug>
   ```
7. Read `output/check/report.md` and look at the frames in `output/check/`. The command exits with code 2 if any check fails.

Re-running is cheap because every stage is cached. Force a stage with `--redo voice|words|images|video`, or run `--check` to re-check the existing MP4.

## Shot options (`episode.yaml`)

| Key | Meaning |
|-----|---------|
| `image` | A Commons file (`"File:..."`, public domain or CC0 only), or a local file, which then needs `license:` and `credit:` |
| `page` | Page number, for a multi-page Commons PDF scan |
| `download` | Optional. The same scan fetched from the library that holds it, such as a IIIF region URL. The license is still read from the Commons file, and both URLs go in `credits.txt`. Use it when a scan is huge or Wikimedia is rate-limiting. |
| `at` | The narration phrase where the shot starts. Required for every shot after the first. |
| `motion` | `zoom_in`, `zoom_out`, `pan_left`, `pan_right`, `pan_up` or `pan_down` |
| `focus` | The point the camera favours, as `[x, y]` from 0 to 1 |
| `crop` | The part of the image to use, as `[x0, y0, x1, y1]` from 0 to 1 |
| `speed` | Camera-move speed multiplier (default 1). For example, 2 makes a pan cover twice the distance. |
| `fit` | `cover` (default) fills the frame. `contain` shows the whole image over a blurred copy of itself. |
| `punch` | Optional. A narration phrase within the shot. As its first word starts, the camera punches in 10% in a fifth of a second, with a brief brighten. Use it on the beat's big word ("No butter.") for emphasis. |
| `snow` | `true` for falling snow over the shot: three depths that fall and sway at different speeds (parallax). It fades in and out with the shot. |
| `flicker` | `true` for a firelight flicker (a slow, irregular swell in brightness of about 7%) on lamp- or fire-lit scenes. |
| `embers` | `true` for glowing sparks rising over the shot, as if from torches just out of frame: three depths that rise, sway and twinkle at different speeds, brightest at the bottom. They glow on dark scenes and stay faint on bright ones, so use them on night and fire-lit shots. |

## What the build does

| Stage | What happens |
|-------|--------------|
| Images | Downloads each Commons file at the size the shot needs, or extracts a page from a Commons PDF scan. Refuses anything that isn't public domain or CC0. |
| Voice | Uses OpenAI TTS if `OPENAI_API_KEY` is set, then edge-tts (free, needs internet), then Kokoro-82M (free, runs offline). Set `voice.provider: elevenlabs` and `voice.elevenlabs.voice` (a voice ID, or a built-in name such as `george`, `daniel`, `brian`, `bill` or `eric`; see `ELEVEN_VOICES` in `mythvid/tts.py`) to use ElevenLabs instead; each beat is sent with its neighbours as context, and every beat is cached, so re-renders cost no characters. The default Kokoro voice is `bm_george`, a deep British male voice; `bm_fable` is a softer storyteller. Each beat is read in one go so the intonation flows across sentences. Stray breaths are trimmed, and beats are joined with set pauses. The speed is fitted so the video lands near `timing.target`. ElevenLabs is charged per character, so its narration is voiced once (twice at most): if the length is off by up to 8%, the speech is time-stretched to fit instead of re-voiced. |
| Word timings | faster-whisper (`small.en`) transcribes the voice, and the script's own words are matched to it one sentence at a time. |
| Timeline | Puts cuts on word boundaries near each shot's `at:` phrase, keeping every shot 4–6 s long. Groups captions into chunks of 2–3 words without ending a chunk on words like "the" or "a". |
| Audio | Warms the voice (soft low-end lift, tamed 3 kHz edge, gentle compression, faint room reverb) and de-esses it: on each S, only the hiss band above about 4 kHz is turned down, by up to `voice.deess` dB (default 12). None of this shifts the timing. Synthesizes an ambient bed (`drone`, `temple` or `wind`) about 24 dB under the voice, with optional singing-bowl strikes, then normalizes to −14 LUFS. |
| Render | Ken Burns zoom or pan with sub-pixel motion, 0.5 s crossfades, a vignette, a big title card for the first 3 s (as wide as the screen allows; `title_lines` splits a long title), and captions. MoviePy sends the frames to FFmpeg (libx264, CRF 18, AAC 192k, faststart). |
| Checks | Format and length; frames at 0, 15, 30 and 45 s and the final second, saved with the safe zone shaded; black-frame detection; hook timing; shot cadence; caption safe zone and size; caption sync; smooth S's (the loudest S's must sit at least 4 dB under the loud vowels). Sync is measured by re-transcribing the final MP4 and cross-correlating it with the voice track. |

**Caption safe zone.** Captions and title stay out of:
- the bottom 20% of the frame (y > 1536), where the caption and music bar sit
- the right 15% (x > 918), where the like and share buttons sit
- the top 8% (y < 153), where the For You/Following tabs sit

The title card sits in the top band, from y = 280 down to y = 902, where the button rail begins. It may use the full width, minus 64 px margins in case a phone crops the sides. The top limit is set by the profile grid rather than the tabs: the grid shows each cover cropped to 3:4 around the centre (y = 240 to 1680), so a title starting higher loses its top there. Titles start at y = 300 by default.

Captions are Inter Black at 84 px, white, with a 9 px black outline and a soft shadow, centred at y = 1180.

## Setup

Requirements: Python 3.10+ and `ffmpeg`/`ffprobe` on PATH.

```
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
```

The first run downloads:
- the faster-whisper `small.en` model (about 480 MB) from Hugging Face
- the Kokoro voice files (about 340 MB), only if no other voice is available

They are stored in `~/.cache/huggingface` and `~/.cache/mythvid`.

Optional environment variables:

- `OPENAI_API_KEY`: use OpenAI's `gpt-4o-mini-tts` voice.
- `ELEVENLABS_API_KEY`: the ElevenLabs key, when an episode uses `provider: elevenlabs`. It needs the `text_to_speech` permission; `find_voice.py similar` also needs `voices_read`. Leave it unset in a cloud session whose network proxy adds the key.
- `MYTHVID_CONTACT`: a URL or email added to the User-Agent sent to Wikimedia, as their API etiquette asks.
- `WIKIMEDIA_TOKEN`: a Wikimedia OAuth 2.0 access token. Anonymous requests are rate-limited hard, so a token speeds up downloads. Downloads are cached either way.

## Licensing notes

- **Images:** public domain or CC0 only. The license is read from Commons metadata at build time, and anything else is refused.
- **Fonts:** Inter and Cinzel, both under the SIL Open Font License (`mythvid/fonts/`).
- **Voice:** Kokoro-82M is Apache-2.0. The ambient bed is synthesized by the pipeline itself, so there is nothing to clear.
- **Your own ambient file:** set `ambient.file` and `ambient.file_credit`. Use only CC0 or your own recordings.
