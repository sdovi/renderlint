# Contributing

Use Python 3.10 or later with ffmpeg and ffprobe on PATH.

```sh
python -m pip install -e ".[dev]"
ruff check .
pytest -q
```

Describe the issue and include a minimal synthetic example. Keep fixtures small
and generate them in tmp_path. Include the expected frame number for timing bugs.
