"""Read per-frame tracks without Blender or NumPy."""
import json
from pathlib import Path


def _rows(sample, file, shot):
    with (Path(sample) / file).open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            if shot is None or row["shot_id"] == shot:
                yield row


def camera_path(sample, shot=None):
    rows = list(_rows(sample, "camera.jsonl", shot))
    if not rows:
        raise ValueError("No matching camera frames")
    return rows


def motion_path(sample, subject, shot=None):
    rows = []
    for row in _rows(sample, "tracks.jsonl", shot):
        actor = next((p for p in row["people"] if p["subject"] == subject), None)
        if actor is None:
            raise ValueError(f"Missing subject {subject} in frame {row['frame']}")
        rows.append(dict(frame=row["frame"], shot_id=row["shot_id"], **actor))
    if not rows:
        raise ValueError("No matching actor frames")
    return rows
