"""Public catalogs and identity binding. These interfaces need only the standard library."""
import hashlib
import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CAMERAS = {
    "classic": {"cuts": (0, 96, 144, 192), "styles": ("establishing", "visitor_medium", "return_wide")},
    "cinematic": {"cuts": (0, 40, 108, 153, 198, 264),
                  "styles": ("establishing", "follow", "visitor_close", "seated_reverse_close", "wide_dolly")},
}
MOTIONS = {
    "approach_hold": {"step": False, "actors": ("seated", "seated", "approach_stop")},
    "approach_step": {"step": True, "actors": ("seated", "seated", "approach_stop_step_if_clear")},
}


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def scenes(catalog=ROOT / "runs/catalog/catalog.json"):
    """List exact scene keys, including rejected scenes and runnable variant candidates."""
    index = read(catalog)
    return [dict(file=s["file"], revision=s.get("scene_revision"), status=s["status"],
                 error=s.get("error"), hints=s.get("hints", {}),
                 variants=[j["variant_index"] for j in index["jobs"]
                           if j["scene_file"] == s["file"] and j["template"] == "sofa_arrival"])
            for s in index["scenes"]]


def libraries():
    return dict(cameras=CAMERAS, motions=MOTIONS,
                templates={t["id"]: ("implemented" if t["id"] == "sofa_arrival" else "planning")
                           for t in read(ROOT / "pipeline/production.json")["templates"]})


def profile(camera, motion):
    if camera not in CAMERAS or motion not in MOTIONS:
        raise ValueError(f"Unknown camera or motion: {camera}, {motion}")
    return {**CAMERAS[camera], **MOTIONS[motion]}


def references(bank):
    """Load a manifest, or a previously published sample's training_record.json."""
    source = Path(bank).resolve()
    if source.is_dir():
        source /= "bank.json" if (source / "bank.json").is_file() else "training_record.json"
    data = read(source)
    if data.get("contract") != 1:
        raise ValueError("Expected reference bank contract 1")
    result = {}
    for item in data["references"]:
        key, desc = item["bank_id"].strip(), item["description"].strip()
        path = (source.parent / item["path"]).resolve()
        if not key or key in result or not desc or any(c in desc for c in "<>\n\r"):
            raise ValueError(f"Invalid or duplicate identity: {key}")
        if not path.is_relative_to(source.parent) or path.suffix.lower() not in {".png", ".jpg", ".jpeg", ".webp"}:
            raise ValueError(f"Use a relative image inside the bank: {key}")
        digest = sha(path)
        if item.get("sha256", digest) != digest:
            raise ValueError(f"Changed reference: {key}")
        result[key] = dict(bank_id=key, description=desc, path=str(path), sha256=digest)
    return result


def cast(bank, identities=None, seed=None):
    pool = references(bank)
    if identities is None:
        identities = list(pool)[:3] if seed is None else random.Random(seed).sample(sorted(pool), 3)
    if len(identities) != 3 or any(k not in pool for k in identities):
        raise ValueError("Select three known identities in subject order")
    chosen = [pool[k] for k in identities]
    if len({a["sha256"] for a in chosen}) != 3:
        raise ValueError("Three distinct reference images required")
    return chosen
