"""Compile the six-section prompt from the rendered take, including older bundles."""
import json
import math
from pathlib import Path
from urllib.parse import quote

from .libraries import CAMERAS, read, sha


def compile_caption(actors, shots, tracks, events, registry, fps, setting=None):
    """Compile the sofa-arrival action from measured screen positions, visibility and motion."""
    if [a["subject"] for a in actors] != [1, 2, 3]:
        raise ValueError("Expected Subject 1, 2, 3 in picture order")
    cuts = tuple(s["start_frame"] for s in shots) + (len(tracks),)
    camera = next((k for k, v in CAMERAS.items() if v["cuts"] == cuts), None)
    if not camera or fps != 24:
        raise ValueError("Unsupported arrival timeline")
    visible = {i: set() for i in range(1, 4)}
    counts = {}
    for n, shot in enumerate(shots, 1):
        a, b = cuts[n-1:n+1]
        if shot["shot_id"] != n or shot["end_frame_exclusive"] != b:
            raise ValueError("Invalid shot span")
        for f in range(a, b):
            row = tracks[f]
            if row["frame"] != f or row["shot_id"] != n:
                raise ValueError("Track/shot mismatch")
            for p in row["people"]:
                if row["entities"][str(p["id"])]["visible_pixels"] >= 28:
                    visible[p["subject"]].add(n)
            for key, entity in row["entities"].items():
                if entity["visible_pixels"] >= 400:
                    counts[int(key)] = counts.get(int(key), 0) + 1
    if not all(visible.values()):
        raise ValueError("Unseen subject")
    first = {p["subject"]: p for p in tracks[0]["people"]}
    left, right = sorted((1, 2), key=lambda i: first[i]["screen_xy_camera_z"][1][0])
    blocked = [e for e in events if e["shot_id"] == 1 and e["front"] == first[3]["id"]
               and e["back"] in (first[1]["id"], first[2]["id"])]
    crossing = ""
    if blocked:
        back = max(blocked, key=lambda e: e["peak_fraction"])["back"]
        crossing = f" <Subject 3> briefly passes in front of <Subject {1 if back == first[1]['id'] else 2}>."
    def guest(f):
        return next(p for p in tracks[f]["people"] if p["subject"] == 3)
    dx = guest(cuts[1]-1)["screen_xy_camera_z"][1][0] - first[3]["screen_xy_camera_z"][1][0]
    direction = "" if abs(dx) < 50 else (" from left to right" if dx > 0 else " from right to left")
    step = math.dist(guest(cuts[-2])["world_m"][0], guest(-1)["world_m"][0]) > .20
    action = ("<Subject 3> takes a short step." if step else "<Subject 3> stays in place.")
    furniture = sorted({r["category"] for r in registry if r["category"] in {"table", "chair", "cabinet"}
                        and counts.get(r["id"], 0) >= 5})
    setting = setting or "a furnished interior"
    if any(c in setting for c in "\n\r<>"):
        raise ValueError("Expected a plain English setting")
    props = " Keep the visible " + " and ".join(furniture) + " consistent." if furniture else ""
    definitions, retention = [], []
    for i, actor in enumerate(actors, 1):
        desc = actor["description"].strip().rstrip(".")
        if not desc or any(c in desc for c in "<>\n\r"):
            raise ValueError("Invalid actor description")
        definitions.append(f"<Subject {i}> is the person shown in <Picture {i}>. Preserve this identity and appearance: {desc}.")
        appears = ", ".join(f"[Shot {n}]" for n in sorted(visible[i]))
        retention.append(f"<Subject {i}> (appears in {appears}): fully_preserved - preserve the identity and appearance from <Picture {i}>.")
    definitions.append("<Video 1> is the coarse 3D previs. It specifies framing, camera angles, cuts, actor positions, walking paths, relative depth, and timing.")
    retention.append("<Video 1> (structural guidance only): partially_preserved - preserve framing, shot boundaries, seating, movement, and occlusion. Re-synthesize natural body movement, faces, and acting.")
    story = [f"Fixed wide shot. <Subject {left}> sits on screen left and <Subject {right}> on screen right on the same sofa. <Subject 3> approaches them{direction}.{crossing}"]
    if camera == "cinematic":
        if [s["style"] for s in shots[:4]] != list(CAMERAS[camera]["styles"][:4]):
            raise ValueError("Unrecognized shot styles")
        dolly = {"wide_dolly_in": "moves closer", "wide_dolly_out": "pulls back"}[shots[-1]["style"]]
        story.extend(["The camera tracks <Subject 3> as they slow down and stop.",
                      "Close-up of <Subject 3> facing the seated pair.",
                      "Reverse close-up of <Subject 1> facing the visitor.",
                      f"The camera {dolly} diagonally on the group. {action} Both people on the sofa stay seated."])
        speakers = (3, 4)
    else:
        story[0] += " The visitor slows down and stops."
        story.extend(["Static reverse angle centered on <Subject 3> facing the seated pair.",
                      f"Return to the wide shot. Both people remain seated. {action}"])
        speakers = (2, 3)
    for idx, (n, who, text) in enumerate(zip(speakers, (3, 1), ("Is this a good time?", "Yes, of course.")), 1):
        if n not in visible[who]:
            raise ValueError("Speaker not visible in dialogue shot")
        t = cuts[n-1] / fps + .35
        story[n-1] += f" At 00:{t:06.3f}, <Subject {who}> (S{idx}) says: <d>[English] {text}</d>"
    sequence = " ".join(f"[Shot {i}] {text}" for i, text in enumerate(story, 1))
    return "\n\n".join([
        "subject_definitions:\n" + "\n".join(definitions),
        f"summary:\n[reference generation] A live-action conversation in {setting}. <Subject 1> and <Subject 2> are seated as <Subject 3> approaches. Use <Video 1> as structural guidance.",
        "retention_analysis:\n" + "\n".join(retention),
        f"detailed_description:\nA cinematic live-action scene in {setting}. Preserve the sofa layout.{props} {sequence} Keep costumes, faces, and furniture consistent across cuts. Replace proxy bodies with natural human performances. No subtitles, narration, or additional people.",
        "overall_soundscape:\nSoft interior room tone, approaching footsteps, and clear dialogue.",
        "non_diegetic_music:\nN/A",
    ]) + "\n"


def caption(sample):
    root = Path(sample)
    record = read(root / "training_record.json")
    if record["template"] != "sofa_arrival":
        raise ValueError("Unsupported template")
    with (root / "tracks.jsonl").open(encoding="utf-8") as stream:
        tracks = [json.loads(line) for line in stream]
    timeline = read(root / "timeline.json")
    if len(tracks) != len(timeline["frames"]):
        raise ValueError("Track/timeline length mismatch")
    return compile_caption(record["references"], read(root / "shots.json"), tracks,
                           read(root / "events.json"), read(root / "registry.json"),
                           timeline["fps"], record.get("setting"))


def request(sample, *, model, seed=42, media_root=None):
    """Prepare the previous SGLang Ref2VA wire format. Never upload or submit."""
    root = Path(sample).resolve()
    record = read(root / "training_record.json")
    timeline = read(root / "timeline.json")
    n = len(timeline["frames"])
    if read(root / "qc.json")["decoded_frames"] != n or timeline["size"] != [768, 432]:
        raise ValueError("Unexpected sample dimensions or duration")
    refs = record["references"]
    if len({r["bank_id"] for r in refs}) != 3 or len({r["sha256"] for r in refs}) != 3:
        raise ValueError("Expected three distinct reference identities and images")
    conditions = []
    for item in [{"path": record["previs"]}, *refs]:
        path = (root / item["path"]).resolve()
        if not path.is_relative_to(root) or not path.is_file() or not path.stat().st_size:
            raise ValueError(f"Invalid media path: {path}")
        if conditions and sha(path) != item["sha256"]:
            raise ValueError("Reference hash mismatch")
        uri = path.as_uri()
        if media_root is not None:
            if not media_root.startswith("/"):
                raise ValueError("Expected an absolute server directory")
            uri = "file://" + quote(media_root.rstrip("/") + "/" + path.relative_to(root).as_posix())
        conditions.append(dict(type="image" if conditions else "video", uri=uri, role="reference"))
    seconds = n / timeline["fps"]
    return dict(model=model, prompt=caption(root), seconds=int(seconds), task="ref2va",
                conditions=conditions, target=dict(short_edge=768, aspect_ratio="16:9", duration_seconds=seconds),
                num_outputs_per_prompt=1, num_inference_steps=50, flow_shift=12.0, audio_flow_shift=3.0, seed=seed)
