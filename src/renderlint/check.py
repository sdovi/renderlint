"""Coordinate checks and build a serializable report."""
from dataclasses import asdict

from . import blocks, camera, cuts, flicker, loudness
from .media import probe

NAMES = ("cuts", "camera", "blocks", "flicker", "loudness")


def timestamp(frame, fps):
    seconds, ms = divmod(round(frame * 1000 / fps), 1000)
    minutes, seconds = divmod(seconds, 60)
    hours, minutes = divmod(minutes, 60)
    return f"{hours:02}:{minutes:02}:{seconds:02}.{ms:03}"


def run(args):
    command = args.command
    if command == "loudness":
        path = probe(args.file, audio_only=True)
        audio = loudness.scan(path, args.target, args.tolerance, args.max_true_peak)
        return {"loudness": audio, "findings": len(audio["findings"])}

    selected = set(NAMES).difference(args.skip) if command == "check" else {command}
    video = probe(args.file)
    report = {"fps": str(video.fps), "findings": 0}

    def timed(row, *keys):
        for key in keys:
            row[key + "_time"] = timestamp(row[key], video.fps)
        return row

    if selected.intersection(("cuts", "camera", "blocks")):
        region = cuts.crop(video)
        count, events = cuts.scan(video, region)
        boundaries = {e.frame for e in events if e.kind != "flash"}
        report["frames"] = count
        if "cuts" in selected:
            report["cuts"] = [timed(asdict(e), "frame", "start", "stop") for e in events]
            report["findings"] += sum(e.kind == "flash" for e in events)
        if "camera" in selected:
            shots = camera.scan(video, region, boundaries)
            report["camera"] = [timed(s, "start", "stop") for s in shots]
        if "blocks" in selected:
            report["blocks"] = [timed(b, "first", "last") for b in blocks.scan(video, boundaries)]
            report["findings"] += len(report["blocks"])
    if "flicker" in selected:
        groups = flicker.scan(video, getattr(args, "threshold", 14))
        report["flicker"] = [timed(g, "first", "last") for g in groups]
        report["findings"] += len(groups)
    if "loudness" in selected:
        audio = loudness.scan(video.path) if video.audio else None
        report["loudness"] = audio
        if audio:
            report["findings"] += len(audio["findings"])
    return report


def summary(report):
    if "frames" in report:
        yield f"Video: {report['frames']} frames at {report['fps']} fps"
    if "cuts" in report:
        yield f"Transitions and flashes: {len(report['cuts'])}"
        for event in report["cuts"]:
            yield f"  {event['kind']} at frame {event['frame']} ({event['frame_time']})"
    for shot in report.get("camera", []):
        value = "unmeasured"
        if shot["pairs"]:
            value = (f"{shot['speed_px_s']:.2f} px/s, {shot['zoom_pct_s']:+.2f}%/s zoom, "
                     f"{shot['static_fraction']:.1%} static")
        yield (f"Shot [{shot['start']}, {shot['stop']}) "
               f"({shot['start_time']} to {shot['stop_time']}): {value}")
    for name in ("blocks", "flicker"):
        if name in report:
            yield f"{name.title()}: {len(report[name])}"
            for item in report[name]:
                detail = f"box {item['box']}" if name == "blocks" else f"changes: {item['count']}"
                if item["first"] == item["last"]:
                    yield f"  Frame {item['first']} ({item['first_time']}), {detail}"
                else:
                    yield (f"  Frames {item['first']}-{item['last']} "
                           f"({item['first_time']} to {item['last_time']}), {detail}")
    if "loudness" in report:
        audio = report["loudness"]
        if audio is None:
            yield "No audio stream (skipped)"
        else:
            peak = audio["dbtp"] if audio["dbtp"] is not None else "-inf"
            yield f"Audio: {audio['lufs']} LUFS, LRA {audio['lra']} LU, true peak {peak} dBTP"
            yield from audio["findings"]
    yield f"Findings: {report['findings']}"
