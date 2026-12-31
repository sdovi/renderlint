"""Detect transitions using a bounded frame history."""
import math
from dataclasses import dataclass

import numpy as np
from scipy import fft, ndimage

from .media import frames

WIDTH = 320
LOOKAHEAD = 128
MAX_BLEND = 40
MIN_SHOT = 3
LUMA = (0.2126, 0.7152, 0.0722)
PRIORITY = {"hard": 1, "whip": 2, "dissolve": 3, "fade_in": 3, "fade_out": 3,
                "dip_black": 4, "dip_white": 4, "flash": 5}


def scale_filter(width, height, matrix, color_range):
    return (f"scale={width}:{height}:flags=area+accurate_rnd:"
            f"in_color_matrix={matrix}:in_range={color_range}:out_range=full,format=rgb24")


def luma(rgb):
    return np.einsum("ijk,k->ij", rgb, LUMA_F32, dtype=np.float32)


LUMA_F32 = np.array(LUMA, np.float32)


def find_bars(frames):
    row_sum = peak = None
    count = 0
    for rgb in frames:
        y = luma(rgb) / 255
        row_mean, row_peak = y.mean(axis=1), y.max(axis=1)
        if row_sum is None:
            row_sum = row_mean.astype(np.float64)
            peak = row_peak
        else:
            row_sum += row_mean
            np.maximum(peak, row_peak, out=peak)
        count += 1
    if not count:
        raise ValueError("No video frames in letterbox sample")
    active = np.flatnonzero((row_sum / count >= 0.03) | (peak >= 0.08))
    if not len(active):
        return (0, 0), count
    return (int(active[0]), int(len(peak) - 1 - active[-1])), count


@dataclass(slots=True)
class Frame:
    n: int
    rgb: np.ndarray
    small: np.ndarray
    block_diff: float
    hist_dist: float
    edge_change: float
    luma: float
    luma_var: float
    comp_diff: float
    dx: int
    dy: int
    phase_peak: float
    near_white: float
    near_black: float
    sharpness: float


def overlap(old, new, dx, dy):
    height, width = old.shape
    y0, y1 = max(0, dy), min(height, height + dy)
    x0, x1 = max(0, dx), min(width, width + dx)
    return old[y0 - dy:y1 - dy, x0 - dx:x1 - dx], new[y0:y1, x0:x1]


def shift_from_fft(old, new, shape):
    cross = new * old.conj()
    cross /= np.maximum(np.abs(cross), 1e-7)
    corr = fft.irfft2(cross, s=shape, workers=1)
    y, x = np.unravel_index(corr.argmax(), shape)
    height, width = shape
    dx = int(x if x <= width // 2 else x - width)
    dy = int(y if y <= height // 2 else y - height)
    return dx, dy, float(corr[y, x])


def difference(a, b):
    return float(np.abs(a - b).mean())


def block_grid(y):
    height, width = y.shape
    rows = (height // 10) * 10
    core = y[:rows].reshape(rows // 10, 10, width // 10, 10).mean(axis=(1, 3))
    if rows < height:
        tail = y[rows:].reshape(height - rows, width // 10, 10).mean(axis=(0, 2))
        return np.vstack((core, tail))
    return core


class Extractor:
    def __init__(self):
        self.previous = None

    def __call__(self, n, rgb):
        y = luma(rgb) / 255
        mean = float(y.mean())
        blocks = block_grid(y)
        bins = ((rgb[:, :, 0].astype(np.uint16) >> 5) * 64
                + (rgb[:, :, 1].astype(np.uint16) >> 5) * 8 + (rgb[:, :, 2] >> 5))
        hist = np.sqrt(np.bincount(bins.ravel(), minlength=512) / y.size)
        sx = ndimage.sobel(y, axis=1, mode="nearest")
        sy = ndimage.sobel(y, axis=0, mode="nearest")
        gradient = sx * sx + sy * sy
        edges = gradient >= 0.22**2
        dilated = ndimage.maximum_filter(edges, size=5, mode="constant")
        sharpness = float(np.sqrt(gradient).mean() / 8)
        variance = float(y.var())
        if self.previous is None:
            self.window = np.outer(np.hanning(y.shape[0]), np.hanning(y.shape[1])).astype(np.float32)
        transform = fft.rfft2((y - mean) * self.window, workers=1)
        block = hist_dist = edge = comp = 0.0
        dx = dy = 0
        phase = 1.0
        if self.previous is not None:
            old_y, old_blocks, old_hist, old_edges, old_dilated, old_fft, old_var = self.previous
            block = difference(old_blocks, blocks)
            hist_dist = float(np.linalg.norm(old_hist - hist) / math.sqrt(2))
            incoming = np.count_nonzero(edges & ~old_dilated) / max(1, int(edges.sum()))
            outgoing = np.count_nonzero(old_edges & ~dilated) / max(1, int(old_edges.sum()))
            edge = max(incoming, outgoing)
            comp = difference(old_y, y)
            if min(variance, old_var) >= 1e-6:
                dx, dy, phase = shift_from_fft(old_fft, transform, y.shape)
                if phase >= 0.10 and abs(dx) <= y.shape[1] * .35 and abs(dy) <= y.shape[0] * .35:
                    before, after = overlap(old_y, y, dx, dy)
                    comp = min(comp, difference(before, after))
            else:
                phase = 0.0
        self.previous = y, blocks, hist, edges, dilated, transform, variance
        small = np.array(rgb[2::4, 2::4], np.float32, copy=True) / 255
        white = float(np.count_nonzero(y >= .92) / y.size)
        black = float(np.count_nonzero(y <= .08) / y.size)
        return Frame(n, rgb.copy(), small.ravel(), block, hist_dist, edge, mean,
                     variance, comp, dx, dy, phase, white, black, sharpness)


@dataclass(slots=True)
class Event:
    frame: int
    kind: str
    start: int
    stop: int
    confidence: float
    fit_error: float | None = None
    variance_drop: float | None = None
    flat: str | None = None


def flat_color(frame):
    if frame.near_black >= .94 and frame.luma <= .075:
        return "black"
    if frame.near_white >= .94 and frame.luma >= .925:
        return "white"
    return None


def matching_scene(a, b):
    return (abs(a.luma - b.luma) < .075
            and difference(a.small, b.small) <= .062)


def near_inversion(image, reference):
    return (reference.luma_var >= .008
            and float(np.abs(image.small + reference.small - 1).mean()) < .10
            and difference(image.small, reference.small) > .18)


class Detector:
    def __init__(self, on_frame):
        self.on_frame = on_frame
        self.extract = Extractor()
        self.frames = {}
        self.pending = {}
        self.next_frame = 0
        self.last_boundary = 0
        self.n = 0
        self.trend_first = self.trend_last = None

    def push(self, rgb):
        n = self.n
        frame = self.extract(n, rgb)
        self.frames[n] = frame
        self.n += 1
        self.process(n)
        if n >= LOOKAHEAD:
            self.commit(n - LOOKAHEAD)
            self.frames.pop(n - LOOKAHEAD - 8, None)
        return frame

    def process(self, n):
        last = self.n - 1
        if n >= 4 and n - 2 <= last - 2:
            self.track_blend(n - 2)
        if n >= 6 and n - 5 <= last - 2:
            self.detect_flash(n - 5)
        if n >= 9 and n - 8 <= last - 4:
            self.detect_whip(n - 8)
        if n >= 16 and n - 15 <= last:
            self.detect_hard(n - 15)

    def finish(self):
        for n in range(self.n, self.n + 15):
            self.process(n)
        self.flush_blend()
        while self.next_frame < self.n:
            self.commit(self.next_frame)

    def commit(self, k):
        event = self.pending.pop(k, None)
        if event is not None and event.kind != "flash":
            if k - self.last_boundary < MIN_SHOT or self.n - k < MIN_SHOT:
                event = None
            else:
                self.last_boundary = k
        self.on_frame(k, event, self.frames)
        self.next_frame = k + 1

    def conflicts(self, a, b):
        if a.kind == b.kind == "hard" or {a.kind, b.kind} == {"hard", "whip"}:
            return abs(a.frame - b.frame) < MIN_SHOT
        if a.kind == "hard" or b.kind == "hard":
            hard, other = (a, b) if a.kind == "hard" else (b, a)
            inside = other.start <= hard.frame <= other.stop
            return inside or (other.kind != "flash" and abs(a.frame - b.frame) < MIN_SHOT)
        if "flash" in (a.kind, b.kind):
            flash, other = (a, b) if a.kind == "flash" else (b, a)
            return other.start < flash.stop and flash.start < other.stop
        return (a.start < b.stop and b.start < a.stop
                or abs(a.frame - b.frame) < MIN_SHOT)

    def offer(self, event):
        if event.frame < max(1, self.next_frame):
            return
        if event.kind != "flash" and not MIN_SHOT <= event.frame <= self.n - MIN_SHOT:
            return
        conflict = [other for other in self.pending.values() if self.conflicts(event, other)]
        rating = (PRIORITY[event.kind], event.confidence, -event.frame)
        if any((PRIORITY[c.kind], c.confidence, -c.frame) >= rating for c in conflict):
            return
        for previous in conflict:
            self.pending.pop(previous.frame)
        self.pending[event.frame] = event

    def detect_hard(self, k):
        f = self.frames[k]
        if f.comp_diff < .048:
            return
        nearby = [self.frames[i] for i in range(max(1, k - 15), min(self.n, k + 16)) if i != k]
        if not nearby:
            return
        block_base = float(np.median([p.block_diff for p in nearby]))
        comp_base = float(np.median([p.comp_diff for p in nearby]))
        if f.comp_diff < max(.048, 2.05 * comp_base + .017):
            return
        blocks = f.block_diff >= max(.066, 3.0 * block_base + .018)
        edges = f.edge_change >= .61 and f.comp_diff >= .061 and f.block_diff >= max(.026, 1.8 * block_base)
        histogram = f.hist_dist >= .30 and f.block_diff >= max(.037, 2.0 * block_base)
        if blocks or edges or histogram:
            strength = max(f.block_diff / .16, f.hist_dist / .60, f.edge_change / 1.4)
            excess = (f.comp_diff - comp_base) / .28
            confidence = min(.99, .48 + .30 * strength + .25 * excess)
            self.offer(Event(k, "hard", k, k + 1, confidence))

    def detect_flash(self, k):
        before = self.frames[k - 1]
        for span in range(1, 5):
            end = k + span
            if end + 1 >= self.n:
                break
            after = self.frames[end]
            if not (matching_scene(before, after) and matching_scene(before, self.frames[end + 1])):
                continue
            frames = [self.frames[i] for i in range(k, end)]
            if any(matching_scene(before, f) for f in frames):
                break
            bright = all(f.luma - max(before.luma, after.luma) >= .16 for f in frames)
            monochrome = all(f.luma_var <= .0025 and difference(f.small, before.small) >= .17 for f in frames)
            inverse = all(near_inversion(f, before) for f in frames)
            if bright or monochrome or inverse:
                self.offer(Event(k, "flash", k, end, .94 if monochrome or inverse else .84))
                break

    def detect_whip(self, k):
        frames = self.frames
        f = frames[k]
        if f.comp_diff < .080 or (f.hist_dist < .21 and f.edge_change < .63):
            return
        zone = [frames[i] for i in range(max(1, k - 2), k + 3)]
        if f.comp_diff < max(p.comp_diff for p in zone) or not any(
            p.phase_peak >= .10 and 7 <= math.hypot(p.dx, p.dy) <= 72 for p in zone
        ):
            return
        base_frames = [frames[i] for i in (max(0, k - 4), max(0, k - 3), k + 3, k + 4)]
        baseline = float(np.median([p.sharpness for p in base_frames]))
        blur = min(p.sharpness for p in zone)
        companion = float(np.median([p.comp_diff for p in zone if p.n != k]))
        if baseline < .012 or blur > .74 * baseline or f.comp_diff < 1.6 * companion + .020:
            return
        if matching_scene(base_frames[0], base_frames[-1]):
            return
        self.offer(Event(k, "whip", max(0, k - 2), k + 3, min(.96, .66 + .24 * (1 - blur / baseline))))

    def track_blend(self, k):
        a, b, c = (self.frames[j].small for j in (k - 2, k, k + 2))
        left, right = b - a, c - b
        ll, rr = float(np.dot(left, left)), float(np.dot(right, right))
        strong = min(ll, rr) >= .006**2 * left.size
        if strong and np.dot(left, right) >= .76 * math.sqrt(ll * rr):
            if self.trend_first is None:
                self.trend_first = k
            self.trend_last = k
        elif self.trend_last is not None and k - self.trend_last >= 3:
            self.flush_blend()

    def flush_blend(self):
        first, last = self.trend_first, self.trend_last
        self.trend_first = self.trend_last = None
        if first is None or not 5 <= last - first + 1 <= MAX_BLEND:
            return
        start, stop = max(0, first - 3), min(self.n - 1, last + 3)
        stack = np.stack([self.frames[j].small for j in range(start, stop + 1)])
        # Pairwise dot products fit every endpoint pair without repeatedly forming RGB images.
        centered = stack - stack[0]
        gram = np.einsum("ij,kj->ik", centered, centered)
        candidates = []
        for a in range(start, first + 1):
            for b in range(last, stop + 1):
                event, score = self.fit_blend(a, b, gram, start, stack.shape[1])
                if event is not None:
                    candidates.append((score, event))
        if candidates:
            self.offer_blend(max(candidates, key=lambda item: item[0])[1])

    def fit_blend(self, a, b, gram, start, size):
        if not 6 <= b - a <= MAX_BLEND + 1:
            return None, 0
        i, j = a - start, b - start
        endpoint = gram[i, i] + gram[j, j] - 2 * gram[i, j]
        if endpoint < .050**2 * size:
            return None, 0
        selection = slice(i, j + 1)
        projection = gram[selection, j] - gram[selection, i] - gram[i, j] + gram[i, i]
        weight = projection / endpoint
        step = np.diff(weight)
        if step.min() < -.07 or step[0] < .014 or step[-1] < .014 or step.max() > .32:
            return None, 0
        sq_distance = gram.diagonal()[selection] - 2 * gram[selection, i] + gram[i, i]
        error = np.sqrt(np.maximum(0, sq_distance / endpoint - weight**2))[1:-1]
        fit = float(np.sqrt((error**2).mean()))
        if fit > .16 or error.max() > .25:
            return None, 0
        left, right = self.frames[a], self.frames[b]
        old_flat, new_flat = flat_color(left), flat_color(right)
        flat = None
        # Allow rounding at exactly a 50:50 mixture without moving the boundary a frame.
        boundary = a + int(np.flatnonzero(weight >= .498)[0])
        var_drop = None
        first, stop = a + 1, b
        if old_flat or new_flat:
            if (old_flat and new_flat) or abs(left.luma - right.luma) < .13:
                return None, 0
            if new_flat:
                kind, flat, boundary, stop = "fade_out", new_flat, b, b + 1
            else:
                kind, flat, boundary, stop = "fade_in", old_flat, a + 1, b + 1
        else:
            middle = self.frames[boundary]
            alpha = float(weight[boundary - a])
            variance_baseline = (1 - alpha) * left.luma_var + alpha * right.luma_var
            var_drop = variance_baseline - middle.luma_var
            if var_drop < max(.00015, .06 * variance_baseline):
                return None, 0
            kind = "dissolve"
        confidence = min(.99, .74 + (.16 - fit) * 1.25 + .001 * (b - a))
        # A small length preference includes low-opacity tails inside the actual blend.
        score = (b - a) - 42 * fit
        return Event(boundary, kind, first, stop, confidence, fit, var_drop, flat), score

    def offer_blend(self, event):
        if event.kind == "fade_in":
            for prior in list(self.pending.values()):
                if prior.kind != "fade_out" or prior.flat != event.flat:
                    continue
                gap = event.frame - prior.frame
                if not 1 <= gap <= 12:
                    continue
                if all(flat_color(self.frames[k]) == event.flat for k in range(prior.frame, event.frame)):
                    dip = Event((prior.frame + event.frame - 1) // 2, f"dip_{event.flat}",
                                prior.start, event.stop, min(prior.confidence, event.confidence),
                                max(prior.fit_error, event.fit_error), flat=event.flat)
                    self.offer(dip)
                    return
        self.offer(event)



def crop(video):
    step = max(1, math.ceil(video.count / 32) if video.count else round(18 * video.fps))
    select = f"select=not(mod(n\\,{step}))"
    scale = scale_filter(video.width, video.height, "auto", "auto")
    (top, bottom), _ = find_bars(frames(video, video.width, video.height, f"{select},{scale}"))
    active = video.height - top - bottom
    if round(active * WIDTH / video.width) < 24:
        raise ValueError("Active picture too narrow in height for analysis")
    return f"crop={video.width}:{active}:0:{top}:exact=1,", active


def scan(video, region):
    prefix, active = region
    height = round(active * WIDTH / video.width)
    filters = prefix + scale_filter(WIDTH, height, "auto", "auto")
    events = []

    def accept(index, event, history):
        if event:
            events.append(event)

    detector = Detector(accept)
    for rgb in frames(video, WIDTH, height, filters):
        detector.push(rgb)
    detector.finish()
    return detector.n, events
