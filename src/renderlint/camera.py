"""Estimate global motion within each shot."""
import math

import numpy as np
from scipy.fft import irfft2, next_fast_len, rfft2
from scipy.ndimage import map_coordinates, spline_filter

from .media import frames

W = 320
REFERENCE_SCALE = 1280 / W
BLOCK, STEP, RADIUS = 16, 24, 4
LUMA_WEIGHTS = np.array([.2126, .7152, .0722], dtype=np.float32)


def window_sum(images, width):
    # Double-precision integral sums avoid cancellation in low-contrast windows.
    integral = np.pad(images.cumsum(1, dtype=np.float64).cumsum(2), ((0, 0), (1, 0), (1, 0)))
    return (integral[:, width:, width:] - integral[:, :-width, width:]
            - integral[:, width:, :-width] + integral[:, :-width, :-width])


def subpixel(left, center, right):
    denominator = left - 2 * center + right
    return np.clip(np.divide(0.5 * (left - right), denominator,
                             out=np.zeros_like(center), where=denominator < -1e-7), -0.75, 0.75)


class MotionEstimator:
    def __init__(self, height):
        self.height = height
        self.cx, self.cy = (W - 1) / 2, (height - 1) / 2
        self.window = np.outer(np.hanning(height), np.hanning(W)).astype(np.float32)
        gy, gx = np.meshgrid(np.arange(RADIUS, height - BLOCK - RADIUS + 1, STEP),
                             np.arange(RADIUS, W - BLOCK - RADIUS + 1, STEP), indexing="ij")
        self.by, self.bx = gy.ravel(), gx.ravel()
        self.yy, self.xx = np.mgrid[:height, :W].astype(np.float32)
        self.patch = BLOCK + 2 * RADIUS
        self.fft_size = next_fast_len(self.patch + BLOCK - 1)
        self.rng = np.random.default_rng(1729)
        # Fixed sample points for mean global speed (includes zoom and rotation).
        sy, sx = np.meshgrid(np.linspace(-0.4 * height, 0.4 * height, 5),
                             np.linspace(-0.4 * W, 0.4 * W, 7), indexing="ij")
        self.speed_points = sx.ravel() + 1j * sy.ravel()

    def spectrum(self, image):
        return rfft2((image - image.mean()) * self.window, workers=1)

    def coarse_shift(self, previous_fft, current_fft):
        cross = current_fft * previous_fft.conj()
        cross /= np.maximum(np.abs(cross), 1e-8)
        corr = irfft2(cross, s=(self.height, W), workers=1)
        y, x = np.unravel_index(np.argmax(corr), corr.shape)
        dx = int(x if x <= W // 2 else x - W)
        dy = int(y if y <= self.height // 2 else y - self.height)
        # Large phase-correlation jumps often come from animation or a dissolve.
        return (dx, dy) if abs(dx) <= 16 and abs(dy) <= 16 else (0, 0)

    def match_blocks(self, previous, current, seed):
        dx, dy = seed
        x, y = self.bx, self.by
        px, py = x + dx - RADIUS, y + dy - RADIUS
        valid = (px >= 0) & (py >= 0) & (px + self.patch <= W) & (py + self.patch <= self.height)
        x, y, px, py = x[valid], y[valid], px[valid], py[valid]
        if len(x) < 6:
            return None
        templates = np.lib.stride_tricks.sliding_window_view(previous, (BLOCK, BLOCK))[y, x].copy()
        templates -= templates.mean((1, 2), keepdims=True)
        energy = np.square(templates).sum((1, 2))
        textured = energy >= BLOCK * BLOCK * 3.0 ** 2  # luma std >= 3/255
        x, y, px, py = x[textured], y[textured], px[textured], py[textured]
        templates, energy = templates[textured], energy[textured]
        if len(x) < 6:
            return None
        patches = np.lib.stride_tricks.sliding_window_view(current, (self.patch, self.patch))[py, px]
        shape = (self.fft_size, self.fft_size)
        corr = irfft2(rfft2(patches, s=shape, workers=1)
                      * rfft2(templates, s=shape, workers=1).conj(), s=shape, workers=1)
        side = 2 * RADIUS + 1
        corr = corr[:, :side, :side]
        sums = window_sum(patches, BLOCK)
        variance = np.maximum(window_sum(patches * patches, BLOCK) - sums * sums / (BLOCK * BLOCK), 1e-6)
        scores = np.clip(corr / np.sqrt(energy[:, None, None] * variance), -1, 1)
        peak = scores.reshape(len(x), -1).argmax(1)
        iy, ix = peak // side, peak % side
        rows = np.arange(len(x))
        quality = scores[rows, iy, ix]
        # Reject peaks on the search boundary and ambiguous periodic/edge matches.
        other = scores.copy()
        for oy in (-1, 0, 1):
            for ox in (-1, 0, 1):
                other[rows, np.clip(iy + oy, 0, side - 1), np.clip(ix + ox, 0, side - 1)] = -1
        unique = quality - other.max((1, 2)) >= 0.01
        good = (quality >= 0.65) & unique & (ix > 0) & (ix < side - 1) & (iy > 0) & (iy < side - 1)
        rows, ix, iy = rows[good], ix[good], iy[good]
        if len(rows) < 6:
            return None
        fx = subpixel(scores[rows, iy, ix - 1], scores[rows, iy, ix], scores[rows, iy, ix + 1])
        fy = subpixel(scores[rows, iy - 1, ix], scores[rows, iy, ix], scores[rows, iy + 1, ix])
        centers = ((x[good] + (BLOCK - 1) / 2 - self.cx)
                   + 1j * (y[good] + (BLOCK - 1) / 2 - self.cy))
        flow = (dx + ix - RADIUS + fx) + 1j * (dy + iy - RADIUS + fy)
        return centers, flow, quality[good]

    def fit(self, matches, images):
        """Fit flow = (alpha + i*beta)*position + translation, robustly."""
        if matches is None:
            return None
        points, flow, quality = matches
        count = len(points)
        first = self.rng.integers(0, count, 128)
        second = self.rng.integers(0, count, 128)
        separated = np.abs(points[first] - points[second]) >= 0.25 * W
        first, second = first[separated], second[separated]
        slopes = (flow[first] - flow[second]) / (points[first] - points[second])
        offsets = flow[first] - slopes * points[first]
        slopes = np.r_[0j, slopes]
        offsets = np.r_[np.median(flow.real) + 1j * np.median(flow.imag), offsets]
        plausible = (np.abs(slopes.real) <= 0.08) & (np.abs(slopes.imag) <= 0.05)
        slopes, offsets = slopes[plausible], offsets[plausible]
        errors = np.abs(flow[None, :] - slopes[:, None] * points[None, :] - offsets[:, None])
        inliers = errors < 0.8
        best = int(np.argmax(inliers.sum(1) - np.minimum(errors, 0.8).mean(1) * 0.01))
        keep = inliers[best]
        if keep.sum() < max(6, math.ceil(0.35 * count)):
            return None
        # Require support across the picture, not just one small moving face.
        if (np.ptp(points[keep].real) < 0.3 * W
                or np.ptp(points[keep].imag) < 0.25 * self.height):
            return None
        p, target = points[keep], flow[keep]
        design = np.zeros((2 * len(p), 4), dtype=np.float64)
        design[0::2, 0], design[0::2, 1], design[0::2, 2] = p.real, -p.imag, 1
        design[1::2, 0], design[1::2, 1], design[1::2, 3] = p.imag, p.real, 1
        values = np.column_stack((target.real, target.imag)).ravel()
        weights = np.ones(len(p))
        for _ in range(4):
            ww = np.repeat(np.sqrt(weights), 2)
            params, _, rank, _ = np.linalg.lstsq(design * ww[:, None], values * ww, rcond=None)
            if rank < 4:
                return None
            residual = np.hypot(*(design @ params - values).reshape(-1, 2).T)
            weights = np.minimum(1.0, 0.25 / np.maximum(residual, 1e-6))
        alpha, beta, tx, ty = params
        u, v = 1 + float(alpha), float(beta)
        scale = math.hypot(u, v)
        if not 0.92 <= scale <= 1.08 or abs(math.atan2(v, u)) > 0.05:
            return None
        if float(np.median(residual)) > 0.65:
            return None
        estimate = u, v, float(tx), float(ty), float(keep.sum() / count), float(quality[keep].mean())
        refined = self.refine(*images, points[keep], estimate[:4])
        u, v, tx, ty = refined
        block_errors = flow - (complex(u - 1, v) * points + complex(tx, ty))
        rms = float(np.sqrt(np.mean(np.abs(block_errors) ** 2))) * 4
        return (*refined, *estimate[4:], rms, count)

    def refine(self, previous, current, centers, initial):
        """Refine the NCC consensus against subpixel samples in its own textured blocks."""
        # Offsets from half-integer block centers yield integer source samples.
        oy, ox = np.meshgrid([-5.5, -1.5, 2.5, 6.5], [-5.5, -1.5, 2.5, 6.5])
        x = centers.real[:, None] + ox.ravel()
        y = centers.imag[:, None] + oy.ravel()
        u, v, tx, ty = initial
        px, py = u * x - v * y + tx + self.cx, v * x + u * y + ty + self.cy
        inside = ((px > 2) & (px < W - 3) & (py > 2) & (py < self.height - 3)).all(axis=1)
        if inside.sum() < 6:
            return initial
        x, y = x[inside], y[inside]
        ref = previous[(y + self.cy).astype(int), (x + self.cx).astype(int)]
        ref = ref - ref.mean(axis=1, keepdims=True)
        ref /= np.maximum(ref.std(axis=1, keepdims=True), 2)
        coeff = spline_filter(current, order=3, output=np.float32)
        span = W / 2

        def sample(px, py):
            return map_coordinates(coeff, [py, px], order=3, mode="mirror", prefilter=False)

        for _ in range(2):
            px, py = u * x - v * y + tx + self.cx, v * x + u * y + ty + self.cy
            cur = sample(px, py)
            cur -= cur.mean(axis=1, keepdims=True)
            std = np.maximum(cur.std(axis=1, keepdims=True), 2)
            cur /= std
            error = ref - cur
            gx = (sample(px + .25, py) - sample(px - .25, py)) * 2
            gy = (sample(px, py + .25) - sample(px, py - .25)) * 2
            jac = np.stack(((gx * x + gy * y) / span, (-gx * y + gy * x) / span, gx, gy), axis=2)
            jac = (jac - jac.mean(axis=1, keepdims=True)) / std[..., None]
            jac -= cur[..., None] * (jac * cur[..., None]).mean(axis=1, keepdims=True)
            # Reduce the influence of occlusions, moving foreground and block boundaries.
            weight = np.sqrt(np.minimum(1., .45 / np.maximum(np.abs(error), 1e-6)))
            delta, _, rank, _ = np.linalg.lstsq((jac * weight[..., None]).reshape(-1, 4),
                                                 (error * weight).ravel(), rcond=None)
            if rank < 4 or not np.isfinite(delta).all():
                return initial
            u, v = u + delta[0] / span, v + delta[1] / span
            tx, ty = tx + delta[2], ty + delta[3]
        change = ((complex(u, v) - complex(*initial[:2])) * self.speed_points
                  + complex(tx - initial[2], ty - initial[3]))
        if (np.abs(change).max() > .65 or not 0.92 <= math.hypot(u, v) <= 1.08
                or abs(math.atan2(v, u)) > .05):
            return initial
        return float(u), float(v), float(tx), float(ty)

    def estimate(self, previous, current, previous_fft, current_fft):
        seed = self.coarse_shift(previous_fft, current_fft)
        images = (previous, current)
        result = self.fit(self.match_blocks(previous, current, seed), images)
        # A foreground-dominated phase peak must not prevent testing stationary background.
        if result is None and seed != (0, 0):
            result = self.fit(self.match_blocks(previous, current, (0, 0)), images)
        return result


def scan(video, region, boundaries):
    prefix, active = region
    height = math.floor(W * active / video.width + .5)
    if height < 40:
        raise ValueError("Active picture too short for camera block matching")
    estimator = MotionEstimator(height)
    filters = prefix + f"scale={W}:{height}:flags=area,format=rgb24"
    previous = previous_fft = None
    shots = []
    speeds, log_scales = [], []
    fps = float(video.fps)
    start = 0

    def finish(stop):
        shots.append({"start": start, "stop": stop, "pairs": len(speeds),
                          "speed_px_s": float(np.mean(speeds)) if speeds else None,
                          "zoom_pct_s": math.expm1(float(np.mean(log_scales)) * fps) * 100 if speeds else None,
                          "static_fraction": speeds.count(0) / len(speeds) if speeds else None})
        speeds.clear()
        log_scales.clear()

    for index, rgb in enumerate(frames(video, W, height, filters)):
        current = rgb.astype(np.float32) @ LUMA_WEIGHTS
        if index in boundaries:
            finish(index)
            start = index
            previous_fft = None
        elif previous is not None:
            if np.array_equal(previous, current):
                speeds.append(0)
                log_scales.append(0)
            else:
                if previous_fft is None:
                    previous_fft = estimator.spectrum(previous)
                spectrum = estimator.spectrum(current)
                estimate = estimator.estimate(previous, current, previous_fft, spectrum)
                previous_fft = spectrum
                if estimate:
                    u, v, tx, ty = estimate[:4]
                    displacement = complex(u - 1, v) * estimator.speed_points + complex(tx, ty)
                    speeds.append(float(np.abs(displacement).mean()) * REFERENCE_SCALE * fps)
                    log_scales.append(math.log(math.hypot(u, v)))
        previous = current
    finish(index + 1)
    return shots
