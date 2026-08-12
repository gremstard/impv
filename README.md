# impv

Preview an image or video in the terminal as a grid of colored blocks, with
synced audio for video.

```
impv photo.png
impv clip.mp4
impv https://example.com/video.m3u8 -H "User-Agent: ..."   # stream a URL directly
```

- Video plays with synced audio (`ffmpeg` decodes, `ffplay` plays audio via a
  named pipe) and buffers ahead of playback so a slow network stalls into a
  "Buffering..." indicator instead of stuttering.
- Interactive controls while a video plays (no Enter needed): `1` play/pause,
  `2`/`3` seek -5s/+5s, `4`/`5` volume down/up, `0` quit.
- On Terminal.app, automatically shrinks the font and switches to full
  per-pixel color fidelity (two real sampled pixels per cell via a half-block
  character) for a sharper picture — restored to your normal font size on
  exit. Left alone on terminals this isn't known to be safe on.
- `--truecolor` / `--256` force a color mode if auto-detection guesses wrong
  for your terminal; `-c`/`-r` pin an exact size; `-t`/`--tiny [PT]` manually
  shrinks Terminal.app's font (opt-in, does not auto-restore).

## Setup

```
python3 -m venv .venv
.venv/bin/pip install pillow numpy
brew install ffmpeg
```

Or, once published: `brew install gremstard/tap/impv`.
