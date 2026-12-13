# Replay viewer

`index.html` plays one replay JSON, or two side by side. Open it in a browser and load files from
`research_log/replays/`, or serve the repo and use `?a=path.json&b=path.json&t=40`.

## Export to video

`export.mjs` renders the same drawing to MP4 (or PNG frames) on a fixed game clock, so every export
of the same arguments gives the same frames, whatever the machine speed.

```bash
# landscape 1920x1080, one replay, turns 60 to the end at 4 turns per second
node tools/replay_viewer/export.mjs --a research_log/replays/ep-dagger2_camp_seed122526.json --from 60 --out a0_dies.mp4

# vertical 1080x1920 for Shorts, two policies stacked
node tools/replay_viewer/export.mjs --a research_log/replays/ep-dagger2_camp_seed122526.json \
     --b research_log/replays/ep-dagger2_wait_seed988319.json --format vertical --tps 6 --out compare_9x16.mp4

# PNG frames instead of MP4 (for the video engine or an editor)
node tools/replay_viewer/export.mjs --a research_log/replays/X.json --frames frames/
```

| Option | Default | Meaning |
| --- | --- | --- |
| `--a`, `--b` | | replay JSON files (`--b` optional) |
| `--format` | `landscape` | `landscape` (side by side) or `vertical` (stacked) |
| `--from`, `--to` | `0`, last turn | turn range |
| `--tps` | `4` | game turns per second of video |
| `--fps` | `30` | video frame rate |
| `--scale` | 1.5 vertical, 1.25 one replay, 1 two replays | text and board size; higher reads better on phones |
| `--hold` | `1.5` | seconds to hold the last frame |
| `--out` / `--frames` | `replay.mp4` | MP4 path, or a folder for PNG frames |

Needs Node 18+, Playwright with Chromium (`npm i -D playwright && npx playwright install chromium`)
and ffmpeg on PATH. It runs on the laptop, not the DGX (no ffmpeg or working node there).
