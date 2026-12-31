"""Track short-lived black rectangles."""
from dataclasses import dataclass

import numpy as np
from scipy import ndimage

from .media import frames

WIDTH, HEIGHT = 480, 270
BLACK = 25
MAX_LIFETIME = 12


@dataclass
class Track:
    box: tuple[int, int, int, int]
    first: int
    last: int


def boxes(frame):
    rgb = np.frombuffer(frame, dtype=np.uint8).reshape(HEIGHT, WIDTH, 3)
    labels, count = ndimage.label(np.max(rgb, axis=2) <= BLACK)
    sizes = np.bincount(labels.ravel())
    areas = sizes[1:] / (WIDTH * HEIGHT)
    candidates = np.flatnonzero((areas >= .001) & (areas <= .25)) + 1
    if not candidates.size:
        return []
    bounds = ndimage.find_objects(labels, max_label=count)
    rects = []
    for i in candidates:
        y, x = bounds[i - 1]
        w, h = x.stop - x.start, y.stop - y.start
        if sizes[i] <= .93 * w * h:
            continue
        # One-pixel tolerance for scaling/compression at the edge of a matte.
        if (w >= WIDTH - 2 and (y.start <= 1 or y.stop >= HEIGHT - 1) or
                h >= HEIGHT - 2 and (x.start <= 1 or x.stop >= WIDTH - 1)):
            continue
        rects.append((x.start, y.start, x.stop, y.stop))
    return rects


def overlap(a, b):
    intersection = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - intersection
    return intersection / union


def scan(video, cuts):
    tracks, findings = [], []
    shot = 0

    def finish(track, stop):
        length = track.last - track.first + 1
        if length < MAX_LIFETIME and (track.first > shot or track.last + 1 < stop):
            x, y, right, bottom = track.box
            findings.append({"first": track.first, "last": track.last, "length": length,
                             "box": [x, y, right - x, bottom - y]})

    for f, frame in enumerate(frames(video, WIDTH, HEIGHT)):
        if f in cuts:
            for track in tracks:
                finish(track, f)
            tracks, shot = [], f
        rects = boxes(frame)
        pairs = sorted(((overlap(track.box, rect), i, j)
                        for i, track in enumerate(tracks) for j, rect in enumerate(rects)), reverse=True)
        used_tracks, used_rects = set(), set()
        active = []
        for score, i, j in pairs:
            if score < .5:
                break
            if i in used_tracks or j in used_rects:
                continue
            used_tracks.add(i)
            used_rects.add(j)
            active.append(Track(rects[j], tracks[i].first, f))
        for i, track in enumerate(tracks):
            if i not in used_tracks:
                finish(track, f + 1)
        tracks = active + [Track(rect, f, f) for j, rect in enumerate(rects) if j not in used_rects]
    for track in tracks:
        finish(track, f + 1)
    return sorted(findings, key=lambda finding: (finding["first"], finding["box"]))
