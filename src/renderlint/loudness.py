"""Read the final EBU R128 summary for the first audio stream."""
import math
import re
import subprocess


def scan(path, target=-14, tolerance=1, max_true_peak=-1):
    result = subprocess.run(
        ["ffmpeg", "-nostdin", "-hide_banner", "-nostats", "-xerror", "-i", str(path),
         "-map", "0:a:0", "-af", "ebur128=peak=true", "-f", "null", "-"],
        capture_output=True, encoding="utf8", errors="replace", check=True)
    summary = result.stderr.rpartition("Summary:")[2]

    def read(label):
        match = re.search(rf"{label}:\s+(-?\d+(?:\.\d+)?|-inf)\s", summary)
        if not match:
            raise ValueError("Incomplete ffmpeg ebur128 summary")
        return float(match[1])

    integrated, lra, peak = read("I"), read("LRA"), read("Peak")
    issues = []
    if abs(integrated - target) > tolerance:
        issues.append("Integrated loudness outside tolerance")
    if peak > max_true_peak:
        issues.append("True peak above limit")
    return {"lufs": integrated, "lra": lra, "dbtp": peak if math.isfinite(peak) else None,
                "findings": issues}
