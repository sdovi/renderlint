"""Detect a local change followed by a rapid return."""
from collections import deque

import numpy as np
from PIL import Image

from .media import frames


def scan(video, threshold=14):
    history = deque(maxlen=5)
    groups = []
    for index, rgb in enumerate(frames(video, video.width, video.height, "format=rgb24")):
        small = Image.fromarray(rgb).resize((96, 54), Image.Resampling.BILINEAR)
        grid = np.asarray(small, dtype=np.float32).reshape(9, 6, 16, 6, 3).mean((1, 3))
        history.append(grid)
        if len(history) < 5:
            continue
        before, changed, *following = history
        delta = np.abs(changed - before)
        if delta.mean() > 9:
            continue
        strength = delta.max(-1)
        previous = changed
        for current in following:
            if np.abs(current - previous).mean() > 9:
                break
            previous = current
            back = np.abs(current - before).max(-1)
            if np.count_nonzero((strength > threshold) & (back < .35 * strength)) >= 2:
                frame = index - 3
                if groups and frame - groups[-1]["last"] <= 6:
                    groups[-1]["last"] = frame
                    groups[-1]["count"] += 1
                else:
                    groups.append({"first": frame, "last": frame, "count": 1})
                break
    return groups
