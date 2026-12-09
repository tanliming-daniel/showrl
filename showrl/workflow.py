"""Compose existing files or render new conditions. No model or web service is required."""
import json
import os
import tempfile
from argparse import Namespace
from pathlib import Path

from .captions import request
from .libraries import ROOT, profile, read, scenes, sha


def discover(blender, *, data=ROOT):
    from pipeline import discover as worker
    data = Path(data).resolve()
    if not (data / "scene").is_dir():
        raise FileNotFoundError(data / "scene")
    worker.execute(Namespace(blender=Path(blender).resolve(), scenes=data / "scene",
                             output=data / "runs/catalog", runtime=data / "runtime",
                             config=ROOT / "pipeline/production.json"))
    return scenes(data / "runs/catalog/catalog.json")


def produce(scene, *, bank, blender, ffmpeg, camera="cinematic", motion="approach_step",
            variant=0, identities=None, cast_seed=None, codec="libx264", reuse_layout=None, data=ROOT):
    """Render or reuse one QC-passed sample. All heavy imports happen inside this function."""
    profile(camera, motion)
    if identities is not None and cast_seed is not None:
        raise ValueError("Choose explicit cast or cast_seed")
    data = Path(data).resolve()
    runtime = data / "runtime"
    runtime.mkdir(parents=True, exist_ok=True)
    from pipeline import run_arrival as worker
    worker.cv2.setNumThreads(1)
    return worker.execute(Namespace(
        scene=scene, reference_bank=Path(bank), cast=identities, cast_seed=cast_seed,
        blender=Path(blender).resolve(), ffmpeg=Path(ffmpeg).resolve(), codec=codec,
        cinematic=camera == "cinematic", motion=motion, variant=variant,
        reuse_layout=Path(reuse_layout) if reuse_layout else None,
        catalog=data / "runs/catalog/catalog.json", scenes=data / "scene",
        runs=data / "runs/arrival", runtime=runtime))


def export(samples, output, *, model, seed=42, server_root=None):
    """Export an atomic JSONL index. Each row.request is one complete Ref2VA body."""
    paths = [Path(d).resolve() for d in samples]
    if not paths or len({d.name for d in paths}) != len(paths):
        raise ValueError("Supply one or more samples with unique directory names")
    output = Path(output)
    if output.suffix != ".jsonl":
        raise ValueError("Caption library output must end in .jsonl")
    output.parent.mkdir(parents=True, exist_ok=True)
    temp = tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=output.parent, delete=False)
    try:
        with temp as stream:
            for root in paths:
                server = f"{server_root.rstrip('/')}/{root.name}" if server_root else None
                body = request(root, model=model, seed=seed, media_root=server)
                record = read(root / "training_record.json")
                job = read(root / "take.json")["job"]
                shots = read(root / "shots.json")
                row = dict(contract=1, sample=root.name, scene=job["scene_file"],
                           scene_revision=record["scene_revision"], variant=job["variant_index"],
                           template=record["template"], camera=record.get("camera") or
                           ("cinematic" if len(shots) == 5 else "classic"),
                           motion=record.get("motion", "legacy"), shots=shots,
                           cast=[{k: a[k] for k in ("subject", "bank_id", "sha256")}
                                 for a in record["references"]],
                           video_sha256=sha(root / record["previs"]), request=body)
                stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
        os.replace(temp.name, output)
    finally:
        Path(temp.name).unlink(missing_ok=True)
    return output
