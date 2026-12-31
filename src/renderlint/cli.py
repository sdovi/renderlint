"""Command-line interface."""
import argparse
import json
import math
import subprocess
import sys
from pathlib import Path

from .check import NAMES, run, summary


def number(value):
    parsed = float(value)
    if not math.isfinite(parsed):
        raise argparse.ArgumentTypeError("Expected a finite number")
    return parsed


def main(argv=None):
    parser = argparse.ArgumentParser(prog="renderlint", description="Check a finished render.")
    commands = parser.add_subparsers(required=True, dest="command")
    for name in (*NAMES, "check"):
        sub = commands.add_parser(name)
        sub.add_argument("file", metavar="FILE" if name == "loudness" else "VIDEO", type=Path)
        if name in ("check", "camera", "cuts"):
            sub.add_argument("--json", type=Path)
        if name == "check":
            sub.add_argument("--markdown", type=Path)
            sub.add_argument("--skip", nargs="+", choices=NAMES, default=[])
        if name == "flicker":
            sub.add_argument("--threshold", type=number, default=14)
        if name == "loudness":
            sub.add_argument("--target", type=number, default=-14)
            sub.add_argument("--tolerance", type=number, default=1)
            sub.add_argument("--max-true-peak", type=number, default=-1)
    args = parser.parse_args(None if argv is None else list(map(str, argv)))
    try:
        if args.command == "check" and len(set(args.skip)) == len(NAMES):
            raise ValueError("Select at least one check")
        if getattr(args, "threshold", 14) < 0 or getattr(args, "tolerance", 1) < 0:
            raise ValueError("Threshold and tolerance must be nonnegative")
        outputs = [p.resolve() for p in (getattr(args, "json", None), getattr(args, "markdown", None)) if p]
        if args.file.resolve() in outputs or len(set(outputs)) != len(outputs):
            raise ValueError("Use separate input and report paths")
        report = run(args)
        body = "\n".join(summary(report)) + "\n"
        if getattr(args, "json", None):
            args.json.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf8")
        if getattr(args, "markdown", None):
            args.markdown.write_text("# Renderlint report\n\n```text\n" + body + "```\n", encoding="utf8")
        print(body, end="")
        return int(bool(report["findings"]))
    except subprocess.CalledProcessError as exc:
        print(f"renderlint: {exc.cmd[0]} failed", file=sys.stderr)
        return 2
    except (OSError, ValueError, RuntimeError, OverflowError) as exc:
        print(f"renderlint: {exc}", file=sys.stderr)
        return 2
