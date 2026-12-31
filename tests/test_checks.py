"""Small lossless fixtures generated entirely at test time."""
import json
import subprocess
from fractions import Fraction

import numpy as np
from PIL import Image

from renderlint import blocks, camera, cuts, flicker, loudness
from renderlint.cli import main
from renderlint.media import probe

FPS = Fraction(30000, 1001)


def clip(tmp_path, name, images):
    path = tmp_path / (name + ".mkv")
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
                    "-s", "320x180", "-r", str(FPS), "-i", "-", "-c:v", "ffv1", str(path)],
                   input=b"".join(image.tobytes() for image in images), check=True)
    return probe(path)


def texture(seed=1):
    return np.random.default_rng(seed).integers(40, 220, (180, 320, 3), dtype=np.uint8)


def test_cuts(tmp_path):
    a, b = texture(), texture(2) // 2 + 125
    white = np.full_like(a, 255)
    video = clip(tmp_path, "events", [a] * 8 + [white] + [a] * 10 + [b] * 10)
    assert video.fps == FPS
    path = tmp_path / "cuts.json"
    assert main(["cuts", video.path, "--json", path]) == 1
    events = json.loads(path.read_text())["cuts"]
    assert [(e["kind"], e["frame"]) for e in events] == [("flash", 8), ("hard", 19)]
    assert events[0]["frame_time"] == "00:00:00.267"
    clean = clip(tmp_path, "hold", [a] * 12)
    assert cuts.scan(clean, cuts.crop(clean)) == (12, [])


def test_camera(tmp_path):
    a = texture()
    moving = clip(tmp_path, "pan", [np.roll(a, i, axis=1) for i in range(7)])
    shot, = camera.scan(moving, cuts.crop(moving), set())
    assert abs(shot["speed_px_s"] - 4 * float(FPS)) < 2
    assert abs(shot["zoom_pct_s"]) < 1
    assert shot["static_fraction"] == 0
    image = Image.fromarray(a)
    enlarged = image.resize((324, 182), Image.Resampling.BICUBIC).crop((2, 1, 322, 181))
    zoom = clip(tmp_path, "zoom", [a, np.asarray(enlarged)])
    shot, = camera.scan(zoom, cuts.crop(zoom), set())
    assert 30 < shot["zoom_pct_s"] < 55
    still = clip(tmp_path, "hold", [a] * 6)
    shot, = camera.scan(still, cuts.crop(still), set())
    assert shot["speed_px_s"] == 0 and shot["static_fraction"] == 1


def test_blocks_and_flicker(tmp_path):
    base = np.full((180, 320, 3), 128, np.uint8)
    bad = base.copy()
    bad[60:100, 80:140] = 0
    video = clip(tmp_path, "block", [base] * 8 + [bad] + [base] * 9)
    path, md = tmp_path / "report.json", tmp_path / "report.md"
    assert main(["check", video.path, "--json", path, "--markdown", md]) == 1
    report = json.loads(path.read_text())
    assert report["blocks"][0]["first"] == report["flicker"][0]["first"] == 8
    assert "00:00:00.267" in md.read_text()
    assert main(["check", video.path, "--skip", "blocks", "flicker"]) == 0
    assert main(["loudness", video.path]) == 2
    clean = clip(tmp_path, "clean", [base] * 10)
    assert not blocks.scan(clean, set())
    assert not flicker.scan(clean)
    assert main(["check", clean.path]) == 0


def test_flicker_threshold(tmp_path):
    base = np.full((180, 320, 3), 128, np.uint8)
    changed = base.copy()
    changed[40:90, 60:100] = 190
    video = clip(tmp_path, "pulse", [base] * 5 + [changed] * 2 + [base] * 5)
    assert main(["flicker", video.path]) == 1
    assert main(["flicker", video.path, "--threshold", "80"]) == 0


def test_loudness(tmp_path):
    for gain, expected in [(2.25, 0), (8, 1)]:
        path = tmp_path / f"tone{gain}.wav"
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i",
                        f"sine=frequency=1000:duration=4:sample_rate=48000,volume={gain}",
                        str(path)], check=True)
        result = loudness.scan(path)
        assert len(result["findings"]) == expected * 2
        assert main(["loudness", path]) == expected


def test_combined_audio(tmp_path):
    path = tmp_path / "combined.mkv"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i",
                    "color=gray:s=320x180:r=10:d=1", "-f", "lavfi", "-i",
                    "sine=frequency=1000:duration=1:sample_rate=48000,volume=2.25",
                    "-c:v", "ffv1", "-c:a", "pcm_s16le", str(path)], check=True)
    assert main(["check", path]) == 0
    assert main(["loudness", path, "--target", "-16", "--tolerance", "0.5",
                 "--max-true-peak", "-1"]) == 1


def test_invalid_media(tmp_path):
    path = tmp_path / "invalid.mkv"
    path.write_bytes(b"invalid")
    assert main(["check", path]) == 2


def test_missing_input(tmp_path):
    assert main(["check", tmp_path / "missing.mp4"]) == 2
