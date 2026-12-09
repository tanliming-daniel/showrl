"""Discover Blender scenes, refresh inspections and emit reproducible planning jobs."""
import argparse
import hashlib
import json
import os
import re
import subprocess
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
HINTS = {
    "sofa": r"\b(?:sofa|couch|settee)\b|沙发",
    "seat": r"\b(?:chair|sofa|couch|settee|stool|bench|seat|seating)\b|[椅凳]|沙发",
    "table": r"\b(?:table|desk|workstation)\b|[桌台]",
}


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def stable_id(parts):
    blob = json.dumps(parts, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def atomic_json(path, data):
    with tempfile.NamedTemporaryFile(dir=path.parent, mode="w", encoding="utf-8",
                                     suffix=".tmp", delete=False) as stream:
        temp = Path(stream.name)
        json.dump(data, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
    try:
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def external_fingerprints(paths):
    report = []
    for ref in paths:
        p = Path(ref)
        try:
            report.append({"path": ref, "sha256": digest(p) if p.is_file() else None})
        except OSError:
            report.append({"path": ref, "sha256": None})
    return report


def check_config(config):
    if config["contract"] != 1:
        raise ValueError("Unsupported production contract")
    ids = [template["id"] for template in config["templates"]]
    if len(ids) != len(set(ids)) or config["variants_per_template"] < 1:
        raise ValueError("Duplicate templates or invalid variant count")
    for template in config["templates"]:
        hints = template["hints"]
        if not set(hints) <= HINTS.keys() or not 0 <= template["min_hint_count"] <= len(set(hints)):
            raise ValueError(f"Invalid capability hints in {template['id']}")


def collect(scene_dir):
    found = {}
    for file in sorted(scene_dir.rglob("*")):
        if file.suffix.lower() != ".blend" or not file.is_file() or file.is_symlink():
            continue
        rel = file.relative_to(scene_dir).as_posix()
        if not file.resolve().is_relative_to(scene_dir):
            continue
        content = digest(file)
        overrides = file.with_suffix(".showrl.json")
        entry = {"file": rel, "path": str(file), "sha256": content}
        if overrides.is_file():
            try:
                hints = read(overrides)
                if hints["contract"] != 1 or hints["scene_sha256"] != content:
                    raise ValueError("override contract or scene hash mismatch")
                entry["overrides"] = hints
            except (ValueError, KeyError, TypeError) as exc:
                entry["error"] = f"invalid override: {exc}"
        found[rel] = entry
    return found


def run_blender(blender, todo, tempdir):
    request, result, log = (tempdir / name for name in ("inspect-request.json", "inspect-result.jsonl", "blender.log"))
    request.write_text(json.dumps(todo, ensure_ascii=False), encoding="utf-8")
    cache = tempdir.parent
    env = os.environ.copy()
    for key in ("TMP", "TEMP", "TMPDIR", "BLENDER_USER_RESOURCES", "BLENDER_USER_CONFIG",
                "BLENDER_USER_CACHE", "XDG_CACHE_HOME", "PIP_CACHE_DIR", "CONDA_PKGS_DIRS",
                "TORCH_HOME", "HF_HOME", "PYTHONPYCACHEPREFIX", "LOCALAPPDATA", "APPDATA"):
        env[key] = str(cache)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    with log.open("wb") as stream:
        proc = subprocess.run([
            str(blender), "--background", "--factory-startup", "--disable-autoexec",
            "--offline-mode", "--python-exit-code", "1", "--python", str(HERE / "inspect_blends.py"),
            "--", str(request), str(result),
        ], cwd=ROOT, env=env, stdout=stream, stderr=subprocess.STDOUT, check=False)
    rows = {}
    if result.is_file():
        for line in result.read_text(encoding="utf-8").splitlines():
            try:
                row = json.loads(line)
                rows[row["key"]] = row
            except (ValueError, KeyError):
                continue
    return rows, proc.returncode


def enqueue(scene, config, config_hash):
    inspection = scene["inspection"]
    matches = {key: sorted(n for n in inspection["names"] if re.search(pattern, n, re.I))[:12]
               for key, pattern in HINTS.items()}
    planned = []
    for template in config["templates"]:
        found = sum(bool(matches[hint]) for hint in set(template["hints"]))
        priority = "normal" if found >= template["min_hint_count"] else "verify_anchors"
        for variant in range(config["variants_per_template"]):
            job_id = stable_id([scene["scene_revision"], config_hash, template["id"], variant])
            planned.append({"job_id": job_id, "scene_file": scene["file"],
                            "scene_revision": scene["scene_revision"], "template": template["id"],
                            "variant_index": variant, "seed": int(job_id[:8], 16) & 0x7fffffff,
                            "stage": "resolve_anchors", "priority": priority,
                            "requires": template["requires"], "config_sha256": config_hash})
    return matches, planned


def execute(args):
    config = read(args.config)
    check_config(config)
    config_hash = digest(args.config)
    args.output.mkdir(parents=True, exist_ok=True)
    args.runtime.mkdir(parents=True, exist_ok=True)
    state_path = args.output / "catalog.json"
    worker_hash = digest(HERE / "inspect_blends.py")
    blender_fingerprint = [str(args.blender), args.blender.stat().st_size, args.blender.stat().st_mtime_ns]
    key_version = stable_id([worker_hash, blender_fingerprint])
    previous = read(state_path) if state_path.is_file() else {}
    old_scenes = {scene["file"]: scene for scene in previous.get("scenes", [])}
    scenes = collect(args.scenes)
    todo = []
    for rel, scene in scenes.items():
        if "error" in scene:
            continue
        old = old_scenes.get(rel, {})
        if (scene["sha256"] == old.get("sha256") and scene["path"] == old.get("path")
                and old.get("inspection_version") == key_version and "inspection" in old
                and external_fingerprints(old["inspection"]["external_paths"])
                == old.get("external_dependencies")):
            scene["inspection"] = old["inspection"]
        else:
            todo.append({"key": rel, "path": scene["path"]})
    rows = {}
    worker_rc = 0
    if todo:
        from uuid import uuid4
        work = args.runtime / ("inventory-" + uuid4().hex[:12])
        work.mkdir()
        rows, worker_rc = run_blender(args.blender, todo, work)
        print(f"Blender log: {work / 'blender.log'}")
    queue = []
    for rel, scene in scenes.items():
        row = rows.get(rel, {})
        if "error" not in scene and "inspection" not in scene:
            if "inspection" in row:
                scene["inspection"] = row["inspection"]
            else:
                scene["error"] = row.get("error", f"Blender did not finish this file (exit {worker_rc})")
        if "error" in scene:
            scene["status"] = "needs_review"
            continue
        scene["inspection_version"] = key_version
        ins = scene["inspection"]
        deps = external_fingerprints(ins["external_paths"])
        scene["external_dependencies"] = deps
        scene["scene_revision"] = stable_id([rel, scene["sha256"], deps, scene.get("overrides")])
        if ins["scene_count"] != 1 or not ins["renderable_count"] or ins["unit_scale_m"] <= 0:
            scene.update(status="needs_review", error="choose an active scene, valid scale and renderable geometry")
            continue
        if any(item["sha256"] is None for item in deps):
            scene.update(status="needs_review", error="missing dependency or unresolved UDIM/sequence")
            continue
        scene["status"] = "ready_for_anchor_search"
        scene["hints"], jobs = enqueue(scene, config, config_hash)
        queue.extend(jobs)
    revision = stable_id([key_version, config_hash,
                          [[s["file"], s["sha256"], s.get("scene_revision"), s["status"]]
                           for s in scenes.values()]])
    # A single authoritative snapshot keeps scene and queue publication atomic.
    atomic_json(state_path, {"contract": 1, "revision": revision,
                             "config_sha256": config_hash, "scenes": list(scenes.values()), "jobs": queue})
    print(f"{len(scenes)} scenes, {len(todo)} inspected, {len(queue)} anchor-search jobs")
    print(state_path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenes", type=Path, default=ROOT / "scene")
    parser.add_argument("--output", type=Path, default=ROOT / "runs" / "catalog")
    parser.add_argument("--runtime", type=Path, default=ROOT / "runtime")
    parser.add_argument("--config", type=Path, default=HERE / "production.json")
    parser.add_argument("--blender", required=True, type=Path)
    args = parser.parse_args()
    for name in ("scenes", "output", "runtime", "config", "blender"):
        setattr(args, name, getattr(args, name).resolve())
    if not args.scenes.is_dir():
        parser.error(f"Scene directory does not exist: {args.scenes}")
    if not args.blender.is_file():
        parser.error(f"Blender executable does not exist: {args.blender}")
    execute(args)


if __name__ == "__main__":
    main()
