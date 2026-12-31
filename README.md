# renderlint

renderlint checks a finished video for technical defects before publication.

[Read in Russian](README.ru.md)

A black rectangle can appear for a single frame and disappear before you notice it at playback speed. A loud audio mix can sound fine with the volume turned down. Run the checks on the exported file and use the frame numbers and timestamps to review each finding.

## Install

Use Python 3.10 or newer. Put both `ffmpeg` and `ffprobe` on your PATH. The audio check uses the FFmpeg `ebur128` filter with true peak support.

```sh
pip install git+https://github.com/sdovi/renderlint
```

## Quick start

Generate a gray clip with a black box on frame 8, then check it.

```sh
ffmpeg -v error -f lavfi -i "color=gray:s=320x180:r=30000/1001:d=0.6,drawbox=x=80:y=60:w=60:h=40:color=black:t=fill:enable=eq(n\,8)" -c:v ffv1 demo.mkv
renderlint check demo.mkv
```

```text
Video: 18 frames at 30000/1001 fps
Transitions and flashes: 0
Shot [0, 18) (00:00:00.000 to 00:00:00.601): 0.00 px/s, +0.00%/s zoom, 100.0% static
Blocks: 1
  Frame 8 (00:00:00.267), box [120, 90, 90, 60]
Flicker: 1
  Frame 8 (00:00:00.267), changes: 1
No audio stream (skipped)
Findings: 2
```

The box disappears on the next frame. Both checks flag the same location, so the command exits with code 1. Frame numbers start at zero. Box coordinates are `[x, y, width, height]` on a 480 × 270 grid.

## Commands

| Command | Output |
| --- | --- |
| `renderlint cuts VIDEO [--json F]` | Transition boundaries and flashes. Only flashes count as findings here. |
| `renderlint camera VIDEO [--json F]` | Mean global speed, zoom and static fraction per shot. Measurements only. |
| `renderlint blocks VIDEO` | Short-lived black rectangles tracked within each shot. |
| `renderlint flicker VIDEO [--threshold 14]` | Groups of local color changes that reverse within three frames. Raise the threshold to reduce sensitivity. |
| `renderlint loudness FILE [--target -14 --tolerance 1 --max-true-peak -1]` | Integrated LUFS, loudness range in LU and true peak in dBTP. Checks target ± tolerance and the peak ceiling. |
| `renderlint check VIDEO [--json F] [--markdown F] [--skip NAME ...]` | Combined report. Use command names after `--skip`, for example `--skip camera loudness`. |

The combined check shares one set of boundaries across camera and block analysis. Skipping cuts suppresses transition reporting and flash findings. Camera and blocks still use boundaries internally. The first audio stream is measured. A video without audio skips that check. Running `loudness` directly requires audio.

Shot intervals include the start and exclude the stop. Speed uses a 1280-pixel reference width. Zoom compounds the mean log scale change over one second. Static fraction counts pairs with zero estimated motion among measured pairs. JSON includes the measured pair count. A shot without usable pairs is marked unmeasured.

## Exit codes and GitHub Actions

| Code | Meaning |
| --- | --- |
| 0 | Completed with no findings |
| 1 | One or more findings |
| 2 | Bad arguments, input, decoding or report error |

Add these steps after the job produces `render.mp4` on an Ubuntu runner with Python and Git.

```yaml
- run: sudo apt-get update && sudo apt-get install -y ffmpeg
- run: pip install git+https://github.com/sdovi/renderlint
- run: renderlint check render.mp4 --json report.json --markdown report.md
- uses: actions/upload-artifact@v4
  if: always()
  with:
    name: renderlint-report
    path: |
      report.json
      report.md
```

## Limitations

- Intentional flashes, dark overlays and rapid local motion can trigger false positives. Small or persistent defects may pass. Flicker needs three following frames to evaluate a change.
- Textureless shots can leave the motion estimator without matches. Foreground motion can bias the estimate. Missed boundaries can affect camera and block results.
- Timestamps use the average frame rate, including fractional rates. Variable-rate sources can drift from presentation timestamps.
- Loudness and peak limits cannot detect every audible defect or verify audio sync. The checks also miss problems such as incorrect text and missing objects.
- Checks stream frames in multiple decoding passes. Long, high-resolution files can take time.

## Who maintains this and why

I’m Shokhrukh Dovlatov ([@sdovi](https://github.com/sdovi)). I built these tools for my own YouTube channel, where I make 3D animations with Remotion and three.js. A single render can contain thousands of frames. I couldn’t reliably spot every brief glitch by watching the whole video, so I wanted a list of frames to inspect before uploading.

Much of the code was written with AI agents (Codex and Claude) under my direction. This is a new project, and 0.1.0 is its first public release.

[MIT license](LICENSE)
