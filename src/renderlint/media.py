"""Stream selection and RGB decoding."""
import json
import subprocess
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

import numpy as np


@dataclass
class Video:
    path: Path
    width: int
    height: int
    fps: Fraction
    count: int
    audio: bool


def probe(path, audio_only=False):
    path = Path(path).resolve()
    if not path.is_file():
        raise ValueError(f"Input file not found: {path.name}")
    result = subprocess.run(["ffprobe", "-v", "error", "-show_streams", "-of", "json", str(path)],
                            check=True, capture_output=True)
    streams = json.loads(result.stdout).get("streams", [])
    audio = any(s["codec_type"] == "audio" for s in streams)
    if audio_only:
        if not audio:
            raise ValueError("No audio stream")
        return path
    for stream in streams:
        if stream["codec_type"] != "video" or stream.get("disposition", {}).get("attached_pic"):
            continue
        for key in ("avg_frame_rate", "r_frame_rate"):
            try:
                fps = Fraction(stream.get(key, "0"))
            except (ValueError, ZeroDivisionError):
                continue
            if fps > 0:
                return Video(path, stream["width"], stream["height"], fps,
                             int(stream.get("nb_frames", 0)), audio)
        raise ValueError("Invalid frame rate")
    raise ValueError("No video stream")


def frames(video, width, height, filters=None):
    filters = filters or f"scale={width}:{height}:flags=area,format=rgb24"
    command = ["ffmpeg", "-v", "error", "-nostdin", "-xerror", "-noautorotate",
               "-i", str(video.path), "-map", "0:V:0", "-vf", filters,
               "-vsync", "0", "-f", "rawvideo", "pipe:1"]
    size = width * height * 3
    with subprocess.Popen(command, stdout=subprocess.PIPE) as decoder:
        count = 0
        try:
            while raw := decoder.stdout.read(size):
                if len(raw) != size:
                    raise ValueError(f"Incomplete frame {count}")
                yield np.frombuffer(raw, np.uint8).reshape(height, width, 3)
                count += 1
        finally:
            decoder.stdout.close()
        if decoder.wait() or not count:
            raise ValueError("Video decoding failed")
