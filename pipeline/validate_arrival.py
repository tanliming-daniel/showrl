"""Replay the packed supervision and validate a published sample."""
import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(root,name):
    return json.loads((root/name).read_text(encoding="utf-8"))


def lines(root,name):
    return [json.loads(line) for line in (root/name).read_text(encoding="utf-8").splitlines()]


def validate(root):
    record=read(root,"training_record.json")
    timeline=read(root,"timeline.json")
    frames=timeline["frames"]
    w,h=timeline["size"]
    cuts=read(root,"shots.json")
    registry={r["id"]:r for r in read(root,"registry.json")}
    tracks=lines(root,"tracks.jsonl")
    occ=lines(root,"occlusion.jsonl")
    cameras=lines(root,"camera.jsonl")
    require(len(frames)==len(tracks)==len(occ)==len(cameras),"Annotation counts differ")
    require(cuts[0]["start_frame"]==0 and cuts[-1]["end_frame_exclusive"]==len(frames)
            and all(a["end_frame_exclusive"]==b["start_frame"] for a,b in zip(cuts,cuts[1:])),"Cut intervals are not contiguous")
    require(record["prompt"]==(root/"prompt.txt").read_text(encoding="utf-8"),"Prompt text differs")
    subjects=set()
    for a in record["references"]:
        i=a["subject"]
        subjects.add(i)
        require(f"<Subject {i}> is the person shown in <Picture {i}>" in record["prompt"],"Unbound subject")
        require(hashlib.sha256((root/a["path"]).read_bytes()).hexdigest()==a["sha256"],"Reference hash mismatch")
    require(len(subjects)==3,"Expected three distinct cast slots")
    with np.load(root/"projected.npz") as source:
        ids, packed=source["ids"],source["bits"]
    require(packed.shape==(len(frames),len(ids),(w*h+7)//8),"Unexpected projected mask dimensions")
    overlap=0
    for n,(f,t,o,c) in enumerate(zip(frames,tracks,occ,cameras)):
        shot=next(s for s in cuts if s["start_frame"]<=n<s["end_frame_exclusive"])
        require(all(row["frame"]==n and row["shot_id"]==shot["shot_id"] for row in (f,t,o,c)),"Frame or shot mismatch")
        id_path=root/"visible_id"/f"{n:06}.png"
        image=cv2.imdecode(np.fromfile(id_path,np.uint8),cv2.IMREAD_UNCHANGED)
        require(image is not None and image.dtype==np.uint16 and image.shape==(h,w),"Invalid ID map")
        require(set(np.unique(image)) <= (set(registry)|{0}),"Unregistered ID in image")
        for label,bits in zip(ids,packed[n]):
            mask=np.unpackbits(bits,count=w*h).reshape(h,w).astype(bool)
            visible=image==label
            item=t["entities"][str(label)]
            require(not np.any(visible & ~mask),"Visible subset check")
            require(item["projected_pixels"]==mask.sum() and item["visible_pixels"]==visible.sum(),"Pixel count mismatch")
            hidden_codes,counts=np.unique(image[mask & ~visible],return_counts=True)
            expect=dict(zip(map(str,hidden_codes),map(int,counts)))
            require(expect==item["hidden_by"],"Occluder attribution mismatch")
            if registry[label]["category"]=="person":
                overlap+=sum(count for key,count in expect.items() if key!="0" and registry[int(key)]["category"]=="person")
        for p in t["people"]:
            world=np.asarray(p["world_m"])
            camera=(np.c_[world,np.ones(len(world))] @ np.asarray(c["world_to_camera"]).T)[:,:3]
            screen=camera @ np.asarray(c["K"]).T
            keep=camera[:,2]>.08
            screen[keep,:2]/=screen[keep,2:3]
            require(np.allclose(screen[keep],np.asarray(p["screen_xy_camera_z"])[keep]),"Independent projection check")
    require(all((root/name).is_file() for name in ["previs.mp4","review.mp4","qc.json"]),"Missing encoded output")
    print(root.name, f"{len(frames)} frames, {len(cuts)} shots, {len(registry)} ids, {overlap} actor-actor hidden pixels across frames")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("samples",type=Path,nargs="+")
    for sample in parser.parse_args().samples:
        validate(sample)
