"""Run the generic sofa-arrival template and publish a validated training sample."""
import argparse
import contextlib
import hashlib
import json
import os
import shutil
import subprocess
import sys
import uuid
from pathlib import Path

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    __package__ = "pipeline"

from showrl.libraries import cast, profile
from showrl.captions import compile_caption
import cv2
import numpy as np

from .cinematography import follow_root, movie_actors, plan_movie
from .previs_cast import CUTS,FPS,positions,visitor_cameras,world_at
from .raster import camera_basis,project,render,shade
from .solve_arrival import Grid,plan_arrival
from .supervision import (dump,events,native,overlay,palette,
                         save_16,save_rgb,topdown,visibility)

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
WIDTH,HEIGHT=768,432
FLOAT_Z_INVALID=0
FOCUS_CATEGORIES={"sofa","table","chair","cabinet"}
FIELDS=["root_ground","pelvis","chest","head","left_foot","right_foot"]


def digest(path):
    with path.open("rb") as s:
        return hashlib.file_digest(s,"sha256").hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def dataset_root_env(work):
    env=os.environ.copy()
    for key in ("TEMP","TMP","TMPDIR","BLENDER_USER_RESOURCES","BLENDER_USER_CONFIG","BLENDER_USER_CACHE",
                "XDG_CACHE_HOME","PIP_CACHE_DIR","CONDA_PKGS_DIRS","NUMBA_CACHE_DIR","HF_HOME","TORCH_HOME",
                "APPDATA","LOCALAPPDATA"):
        env[key]=str(work)
    env["PYTHONDONTWRITEBYTECODE"]="1"
    return env


def stage_geometry(args, scene, workspace):
    exporter_digest=digest(HERE/"export_geometry.py")[:12]
    blend=args.blender.stat()
    blender_id=hashlib.sha256(str((args.blender.resolve(),blend.st_size,blend.st_mtime_ns)).encode()).hexdigest()[:10]
    folder=workspace/f"geom-{scene['scene_revision'][:16]}-{exporter_digest}-{blender_id}"
    if (folder/"geometry.npz").is_file() and (folder/"geometry.json").is_file():
        return folder
    temp=workspace/f".geom-{uuid.uuid4().hex[:10]}"
    temp.mkdir()
    try:
        source=args.scenes/scene["file"]
        if digest(source)!=scene["sha256"]:
            raise ValueError("Source file changed since discovery. Refresh the scene catalog.")
        subprocess.run([str(args.blender),"-b","--factory-startup","--disable-autoexec","--offline-mode",
                        "--python-exit-code","1",str(source),"--python",str(HERE/"export_geometry.py"),
                        "--",str(temp),scene["scene_revision"]],env=dataset_root_env(workspace),stdout=sys.stderr,check=True)
        if not (temp/"geometry.npz").is_file():
            raise ValueError("No geometry file emitted")
        temp.rename(folder)
    finally:
        if temp.exists():
            shutil.rmtree(temp)
    return folder


def actors_and_focus(meta, sofa):
    registry=meta["registry"]
    labels=np.arange(len(registry)+1,len(registry)+4,dtype=np.uint16)
    sofa_center=np.mean([np.add(p["lo"],p["hi"])*.5 for p in meta["parts"] if p["id"]==sofa],axis=0)
    candidates=[]
    for entity in registry:
        if entity["category"] not in FOCUS_CATEGORIES or entity["id"]==sofa:
            continue
        members=[p for p in meta["parts"] if p["id"]==entity["id"]]
        if not members:
            continue
        lo=np.min([p["lo"] for p in members],axis=0)
        hi=np.max([p["hi"] for p in members],axis=0)
        dims=hi-lo
        if min(dims[:2])<.25 or dims[2]<.10:
            continue
        dist=np.linalg.norm(((lo+hi)*.5-sofa_center)[:2])
        if dist<5:
            candidates.append((dist,entity["id"]))
    furniture=[sofa]+[uid for _,uid in sorted(candidates)[:7]]
    return labels,furniture,list(map(int,labels))+furniture


def choose_plan(meta, xyz, faces, ids, rgb, seed):
    plans=plan_arrival(meta,xyz,faces,ids,WIDTH,HEIGHT,seed=seed)
    static_shade=shade(xyz,faces,rgb)
    viable=[]
    wide_cache={}
    for order, proposal in enumerate(plans[:48]):
        estimate,sofa,seats,forward,side,route,grid,wide=proposal
        actor_ids,furniture,focus=actors_and_focus(meta,sofa["id"])
        medium_options=visitor_cameras(grid,seats,route,wide,WIDTH,HEIGHT)
        if not medium_options:
            continue
        motion=positions(route,grid.z)
        key=tuple(np.r_[wide["position"],wide["target"],wide["focal_px"]])+tuple(focus)
        if key not in wide_cache:
            wide_cache[key]=render(xyz,faces,ids,static_shade,wide,WIDTH,HEIGHT,focus)
        bg=wide_cache[key]
        if len(wide_cache)>8:
            wide_cache.pop(next(iter(wide_cache)))
        occlusion=0.
        good=True
        for frame in [0,24,42,60,76,95,155]:
            mesh,points=world_at(seats,forward,route,grid.z,frame,actor_ids,motion)
            d,labels,_,own=render(*mesh,wide,WIDTH,HEIGHT,focus,bg)
            present=[np.count_nonzero(labels==i) for i in actor_ids]
            if min(present[:2])<180 or (frame in (95,155) and present[2]<300) or (labels==sofa["id"]).sum()<600:
                good=False
                break
            if frame in (95,155) and min(present[j]/max(1,np.isfinite(own[j]).sum()) for j in range(2))<.64:
                good=False
                break
            for j,p in enumerate(own[:2]):
                projection=np.isfinite(p)
                if projection.any():
                    occlusion=max(occlusion,float(np.count_nonzero(projection & (labels==actor_ids[2]))/projection.sum()))
        if not good:
            continue
        medium=None
        for cam in medium_options[:22]:
            bg_b=render(xyz,faces,ids,static_shade,cam,WIDTH,HEIGHT,focus)
            if np.count_nonzero(bg_b[1]==0)>WIDTH*HEIGHT*.018:
                continue
            mesh,points=world_at(seats,forward,route,grid.z,122,actor_ids,motion)
            _,labels,_,_=render(*mesh,cam,WIDTH,HEIGHT,focus,bg_b)
            head=project(points[2,3:4],cam,WIDTH,HEIGHT)[0]
            x,y=np.rint(head[:2]).astype(int)
            if (0<=x<WIDTH and 0<=y<HEIGHT and labels[y,x]==actor_ids[2]
                    and (labels==actor_ids[2]).sum()>2300):
                medium=(cam,bg_b)
                break
        if medium is None:
            continue
        value=estimate+2.7*min(.55,occlusion)-.8*max(0,occlusion-.78)
        viable.append((value,proposal,medium,motion,actor_ids,furniture,focus,bg))
        print(f"Candidate {order}: score {value:.2f}, observed guest occlusion {occlusion:.3f}",flush=True)
        if occlusion>=.12 or len(viable)>=4:
            break
    if not viable:
        raise ValueError("Geometric candidates did not pass visibility and coverage preflight")
    return max(viable,key=lambda item:item[0])



def load_layout(path, scene, job, geometry, xyz, faces, ids, rgb):
    record=read(path/"training_record.json")
    take=read(path/"take.json")
    if record["scene_revision"]!=scene["scene_revision"] or take["job"]["job_id"]!=job["job_id"]:
        raise ValueError("Layout belongs to a different scene revision or variant")
    seats=take["seats"]
    for seat in seats:
        seat["seat_xyz"]=np.asarray(seat["seat_xyz"])
        seat["foot_xy"]=np.asarray(seat["foot_xy"])
    route=np.asarray(take["route_xy_m"])
    forward=np.asarray(take["forward_xy"])
    side=np.array([-forward[1],forward[0]])
    sofa=next(e for e in geometry["registry"] if e["id"]==take["sofa_id"])
    origin=np.mean([s["seat_xyz"][:2] for s in seats],axis=0)
    grid=Grid(xyz[faces],ids,origin,take["floor_z_m"],sofa["id"])
    actor_ids,furniture,focus=actors_and_focus(geometry,sofa["id"])
    seen={}
    with (path/"camera.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            entry=json.loads(line)
            seen.setdefault(entry["camera_id"],entry)
    cameras=[]
    for camera_id in "AB":
        row=seen[camera_id]
        cameras.append({"position":np.asarray(row["position_m"]),"target":np.asarray(row["target_m"]),
                        "lens_mm":row["lens_mm"],"focal_px":row["K"][0][0]})
    wide,medium=cameras
    rgb=shade(xyz,faces,rgb)
    bg_a=render(xyz,faces,ids,rgb,wide,WIDTH,HEIGHT,focus)
    bg_b=render(xyz,faces,ids,rgb,medium,WIDTH,HEIGHT,focus)
    proposal=(0.,sofa,seats,forward,side,route,grid,wide)
    return 0.,proposal,(medium,bg_b),positions(route,grid.z),actor_ids,furniture,focus,bg_a


class Encoder:
    def __init__(self,ffmpeg,path,w,h,codec):
        self.path=path
        self.ffmpeg=ffmpeg
        self.w=w
        self.h=h
        self.codec=codec
        self.proc=None

    def __enter__(self):
        extra=["-crf","20","-preset","fast"] if self.codec=="libx264" else ["-b:v","4500k"]
        self.proc=subprocess.Popen([str(self.ffmpeg),"-hide_banner","-loglevel","error","-y",
            "-f","rawvideo","-pix_fmt","rgb24","-s",f"{self.w}x{self.h}","-r",str(FPS),"-i","-","-an",
            "-c:v",self.codec,*extra,"-pix_fmt","yuv420p","-movflags","+faststart",str(self.path)],
            stdin=subprocess.PIPE)
        return self

    def frame(self,rgb):
        self.proc.stdin.write(np.ascontiguousarray(rgb).tobytes())

    def __exit__(self,error_type,error,tb):
        self.proc.stdin.close()
        if self.proc.wait()!=0 and error_type is None:
            raise RuntimeError(f"Encoding failed: {self.path}")


def video_count(path):
    cap=cv2.VideoCapture(str(path))
    count=0
    while cap.read()[0]:
        count+=1
    cap.release()
    return count


def sheets(directory, examples, nav, actors):
    tiles=[]
    for frame,rgb,mask,annotated in examples:
        tile=np.vstack([cv2.resize(a,(320,180),interpolation=cv2.INTER_AREA) for a in [rgb,mask,annotated]])
        cv2.rectangle(tile,(0,0),(320,26),(24,31,39),-1)
        cv2.putText(tile,f"{frame/24:.2f}s   FRAME {frame}",(9,18),cv2.FONT_HERSHEY_SIMPLEX,.51,(247,247,247),1,cv2.LINE_AA)
        tiles.append(tile)
    save_rgb(directory/"contact-sheet.jpg",np.hstack(tiles))
    save_rgb(directory/"walking-path.png",nav)
    refs=[]
    for a in actors:
        raw=cv2.imdecode(np.fromfile(directory/a["path"],np.uint8),cv2.IMREAD_COLOR)
        assert raw is not None
        ref=cv2.resize(cv2.cvtColor(raw,cv2.COLOR_BGR2RGB),(424,240))
        cv2.rectangle(ref,(0,0),(424,29),(24,31,39),-1)
        cv2.putText(ref,f"Subject {a['subject']} / Picture {a['subject']}",(11,20),cv2.FONT_HERSHEY_SIMPLEX,.57,(248,248,248),1)
        refs.append(ref)
    save_rgb(directory/"reference-bank.jpg",np.hstack(refs))


def write_bundle(work, args, scene, geometry, choice, job, film=None):
    _,proposal,medium,motion,actor_ids,furniture,focus,bg_a=choice
    score,sofa,seats,forward,side,route,grid,wide=proposal
    mid,bg_b=medium
    roots,speed,travel=motion
    if film is None:
        total=CUTS[-1]
        cut_spans=[dict(shot_id=i+1,camera_id=c,start_frame=a,end_frame_exclusive=b)
                   for i,(c,a,b) in enumerate(zip("ABA",CUTS[:-1],CUTS[1:]))]
        camera_track=[wide]*CUTS[1]+[mid]*(CUTS[2]-CUTS[1])+[wide]*(total-CUTS[2])
        static={"A":bg_a,"B":bg_b}
    else:
        motion,cut_spans,camera_track,static_geometry=film
        roots,speed,_=motion
        total=len(camera_track)
        static={}
    summary_frames={s["start_frame"]+(s["end_frame_exclusive"]-s["start_frame"])//2
                    for s in cut_spans}
    map_cameras=[camera_track[s["start_frame"]+(s["end_frame_exclusive"]-s["start_frame"])//2]
                 for s in cut_spans] if film else [wide,mid]
    frame_shots=[s for s in cut_spans for _ in range(s["start_frame"],s["end_frame_exclusive"])]
    registry=geometry["registry"].copy()
    (work/"visible_id").mkdir()
    (work/"depth_mm").mkdir()
    (work/"references").mkdir()
    actors=[]
    for i,source in enumerate(args.actors,1):
        ref=Path(source["path"])
        output=f"references/Picture-{i}{ref.suffix.lower()}"
        shutil.copyfile(ref,work/output)
        if digest(work/output)!=source["sha256"]:
            raise ValueError("Reference changed since casting")
        a={**source,"subject":i,"asset_uid":f"{job['job_id'][:16]}/actor-{i}","path":output}
        actors.append(a)
        registry.append(dict(id=int(actor_ids[i-1]),asset_uid=a["asset_uid"],name=f"Subject {i}",category="person",members=[]))
    dump(work/"registry.json",registry)
    colors=palette(len(registry))
    used={int(uid):f"S{k+1}" for k,uid in enumerate(actor_ids)}
    used[int(sofa["id"])]="Sofa"
    for ident in furniture[1:]:
        used.setdefault(ident,registry[ident-1]["category"].title()+f" {ident}")
    dump(work/"instance-colors.json",{str(i): colors[i].tolist() for i in range(len(colors))})
    tracks,occlusions,timing,cameras,isolated,examples=[],[],[],[],[],[]
    observed={i:set() for i in range(1,4)}
    with contextlib.ExitStack() as stack:
        previs=stack.enter_context(Encoder(args.ffmpeg,work/"previs.mp4",WIDTH,HEIGHT,args.codec))
        review=stack.enter_context(Encoder(args.ffmpeg,work/"review.mp4",1152,648,args.codec))
        for frame in range(total):
            shot=frame_shots[frame]
            shot_id=shot["shot_id"]
            camera_id=shot["camera_id"]
            cam=camera_track[frame]
            if film is None:
                bg=static[camera_id]
                model,points=world_at(seats,forward,route,grid.z,frame,actor_ids,motion)
                headings=[None,None,None]
            else:
                bg=static.get(camera_id)
                if bg is None:
                    bg=render(*static_geometry,cam,WIDTH,HEIGHT,focus)
                    if shot["camera_displacement_m"]<1e-6:
                        static[camera_id]=bg
                model,points,headings=movie_actors(seats,forward,motion,actor_ids,frame)
            depth,ids,rgb,own=render(*model,cam,WIDTH,HEIGHT,focus,bg)
            stem=f"{frame:06}"
            save_16(work/"visible_id"/(stem+".png"),ids)
            mm=np.zeros_like(ids)
            hits=np.isfinite(depth)
            mm[hits]=np.clip(np.rint(depth[hits]*1000),1,65535).astype(np.uint16)
            save_16(work/"depth_mm"/(stem+".png"),mm)
            isolated.append(np.packbits(np.isfinite(own).reshape(len(focus),-1),axis=1))
            visible,edges=visibility(ids,own,focus)
            overlap=[e for e in edges if e["front"] in actor_ids or e["back"] in actor_ids]
            joints=[]
            for i,uid in enumerate(actor_ids):
                pp=project(points[i],cam,WIDTH,HEIGHT)
                flags=[]
                for x,y,z in pp:
                    xx,yy=int(x),int(y)
                    if z<=.08 or x<0 or y<0 or x>=WIDTH or y>=HEIGHT:
                        flags.append("outside")
                    elif ids[yy,xx]==uid:
                        flags.append("visible")
                    else:
                        flags.append("occluded")
                flags[-2:]=["not_rendered","not_rendered"]
                item=visible[str(uid)]
                norm=np.array(item["visible_box_xyxy"])/[WIDTH,HEIGHT,WIDTH,HEIGHT] if item["visible_box_xyxy"] else None
                if item["visible_pixels"]>=28:
                    observed[i+1].add(shot_id)
                joints.append(dict(id=int(uid),subject=i+1,actor_uid=actors[i]["asset_uid"],keypoints=FIELDS,
                    world_m=points[i],screen_xy_camera_z=pp,visibility=flags,visible_box_norm=norm,
                    root_velocity_mps=speed[frame] if i==2 else [0,0,0],
                    facing_xy=headings[i],pose=("seated" if i<2 else "walking" if np.linalg.norm(speed[frame])>.045 else "standing"),
                    support_id=sofa["id"] if i<2 else None))
            row=dict(frame=frame,take_frame=frame,time_s=frame/FPS,shot_id=shot_id,pts=frame,time_base=[1,FPS])
            timing.append(row)
            occlusions.append(dict(**row,edges=edges))
            tracks.append(dict(**row,people=joints,entities=visible))
            r=camera_basis(cam["position"],cam["target"])
            rt=np.eye(4)
            rt[:3,:3]=r
            rt[:3,3]=-r @ cam["position"]
            f=cam["focal_px"]
            cameras.append(dict(**row,camera_id=camera_id,world_to_camera=rt,
                                K=[[f,0,WIDTH/2],[0,f,HEIGHT/2],[0,0,1]],
                                position_m=cam["position"],target_m=cam["target"],lens_mm=cam["lens_mm"]))
            color_mask,annotation=overlay(rgb,ids,colors,visible,overlap,used,frame)
            if frame in summary_frames:
                examples.append((frame,rgb.copy(),color_mask.copy(),annotation.copy()))
            previs.frame(rgb)
            pane=cv2.resize(topdown(grid,seats,roots,map_cameras,frame),(576,324),interpolation=cv2.INTER_AREA)
            panels=[cv2.resize(a,(576,324),interpolation=cv2.INTER_AREA) for a in (rgb,color_mask,annotation)]
            for tile,title in zip(panels[:2],("PREVIS","INSTANCE MASK")):
                cv2.rectangle(tile,(0,0),(187,25),(24,31,39),-1)
                cv2.putText(tile,f"{title} | SHOT {shot_id}",(9,17),cv2.FONT_HERSHEY_SIMPLEX,.48,(255,255,255),1,cv2.LINE_AA)
            review.frame(np.vstack([np.hstack(panels[:2]),np.hstack([panels[2],pane])]))
            if frame%48==0:
                print(f"{scene['file']}: rendered frame {frame}/{total}",flush=True)
    for name,lines in (("tracks.jsonl",tracks),("occlusion.jsonl",occlusions),("camera.jsonl",cameras)):
        with (work/name).open("w",encoding="utf-8") as s:
            for line in lines:
                s.write(json.dumps(line,default=native,allow_nan=False,ensure_ascii=False)+"\n")
    dump(work/"timeline.json",dict(fps=FPS,size=[WIDTH,HEIGHT],frames=timing))
    np.savez_compressed(work/"projected.npz",ids=focus,width=WIDTH,height=HEIGHT,bits=np.stack(isolated))
    dump(work/"shots.json",cut_spans)
    evt=events(occlusions)
    dump(work/"events.json",evt)
    crossing=[e for e in evt if e["shot_id"]==1 and e["front"]==actor_ids[2] and e["back"] in actor_ids[:2]]
    setting=(scene.get("overrides") or {}).get("caption_setting")
    prompt=compile_caption(actors,cut_spans,tracks,evt,registry,FPS,setting)
    (work/"prompt.txt").write_text(prompt,encoding="utf-8")
    cross_shot=[]
    for uid in furniture:
        slots={}
        for s in cut_spans:
            values=[(t["entities"][str(uid)]["visible_pixels"],t["frame"]) for t in tracks if t["shot_id"]==s["shot_id"]]
            candidates=[]
            for count,frame in sorted(values,reverse=True):
                if count>=400 and s["start_frame"]+4<=frame<s["end_frame_exclusive"]-4 and all(abs(frame-n)>=9 for n in candidates):
                    candidates.append(frame)
                if len(candidates)==3:
                    break
            if candidates:
                slots[str(s["shot_id"])]=sorted(candidates)
        if len(slots)>=2:
            cross_shot.append(dict(id=int(uid),asset_uid=registry[uid-1]["asset_uid"],frames_by_shot=slots))
    dump(work/"cross_shot_assets.json",cross_shot)
    dump(work/"take.json",dict(job=job,seats=seats,floor_z_m=grid.z,route_xy_m=route,forward_xy=forward,
                             sofa_id=sofa["id"],actors=actors))
    dump(work/"training_record.json",dict(contract=1,sample_id=args.sample_id,job_id=job["job_id"],
        camera=args.camera,motion=args.motion,setting=setting,scene_revision=scene["scene_revision"],template=job["template"],
        prompt=prompt,previs="previs.mp4",references=actors,supervision=dict(
        visible_id="visible_id",depth_mm="depth_mm",projected_masks="projected.npz",registry="registry.json",
        tracks="tracks.jsonl",occlusion="occlusion.jsonl",events="events.json",camera="camera.jsonl",
        shots="shots.json",timeline="timeline.json",cross_shot_assets="cross_shot_assets.json")))
    sheets(work,examples,topdown(grid,seats,roots,map_cameras,min(63,total-1)),actors)
    checks=dict(decoded_frames=video_count(work/"previs.mp4"),review_frames=video_count(work/"review.mp4"),
                source_scene_sha256=scene["sha256"],walk_distance_m=float(np.linalg.norm(np.diff(roots,axis=0),axis=1).sum()),
                min_walking_clearance_m=float(min(grid.clear(p) for p in roots)),
                cinema_shots=cut_spans if film else None,
                actor_occlusion_events=crossing,cross_shot_assets=cross_shot,
                transparent_exclusions=geometry["transparent_exclusions"],
                codec=args.codec,actor_proxy="head-cylinder",
                reused_layout=str(args.reuse_layout) if args.reuse_layout else None)
    if checks["decoded_frames"]!=total or checks["review_frames"]!=total or not all(observed.values()):
        raise ValueError(f"Decoded frame or casting validation failed: {checks}")
    if checks["min_walking_clearance_m"] < .28 or not cross_shot:
        raise ValueError(f"Clearance or cross-shot constraint failed: {checks}")
    dump(work/"qc.json",checks)
    return checks


def execute(args):
    args.camera="cinematic" if args.cinematic else "classic"
    args.motion=args.motion or ("approach_step" if args.cinematic else "approach_hold")
    style=profile(args.camera,args.motion)
    args.actors=cast(args.reference_bank,args.cast,args.cast_seed)
    catalog=read(args.catalog)
    scene=next((s for s in catalog["scenes"] if s["file"]==args.scene),None)
    if scene is None or scene["status"]!="ready_for_anchor_search":
        raise ValueError("Select an inspected scene by its exact catalog file name.")
    job=next((j for j in catalog["jobs"] if j["scene_file"]==args.scene and j["template"]=="sofa_arrival"
              and j["variant_index"]==args.variant),None)
    if job is None:
        raise ValueError("No sofa_arrival job matches that scene and variant")
    workspace=args.runtime.resolve()
    workspace.mkdir(parents=True,exist_ok=True)
    source=args.scenes/scene["file"]
    if digest(source)!=scene["sha256"]:
        raise ValueError("Scene changed. Refresh the catalog.")
    override=source.with_suffix(".showrl.json")
    if (read(override) if override.exists() else None)!=scene.get("overrides"):
        raise ValueError("Scene override changed. Refresh the catalog.")
    folder=stage_geometry(args,scene,workspace)
    meta=read(folder/"geometry.json")
    # The same catalog job can be rendered again after changing implementation or reference assets.
    versions={p.name:digest(p) for p in [Path(__file__),HERE/"raster.py",HERE/"solve_arrival.py",
               HERE/"export_geometry.py",HERE/"supervision.py",HERE/"previs_cast.py",HERE/"cinematography.py",
               ROOT/"showrl/libraries.py",ROOT/"showrl/captions.py"]}
    ref_hashes=[{k:v for k,v in item.items() if k!="path"} for item in args.actors]
    layout_files=[digest(args.reuse_layout/name) for name in ("take.json","camera.jsonl")] if args.reuse_layout else []
    code=hashlib.sha256(json.dumps([versions,ref_hashes,args.codec,layout_files,args.camera,args.motion],sort_keys=True).encode()).hexdigest()[:10]
    args.sample_id=f"{job['job_id']}-{code}"
    destination=args.runs/f"{Path(args.scene).stem}-{job['job_id'][:8]}-{code}"
    if (destination/"qc.json").is_file():
        print("Reusing",destination)
        return destination
    args.runs.mkdir(parents=True,exist_ok=True)
    temp=args.runs/f".work-{uuid.uuid4().hex[:10]}"
    temp.mkdir()
    try:
        with np.load(folder/"geometry.npz") as q:
            xyz,faces,ids,rgb=(q[k] for k in ("xyz","faces","ids","colors"))
        solution=(load_layout(args.reuse_layout,scene,job,meta,xyz,faces,ids,rgb) if args.reuse_layout
                  else choose_plan(meta,xyz,faces,ids,rgb,job["seed"]))
        film=None
        if args.cinematic:
            _,(_,_,seats,forward,_,route,grid,wide),_,_,actor_ids,_,_,_=solution
            film=plan_movie((xyz,faces,ids,rgb),seats,forward,route,grid,wide,actor_ids,WIDTH,HEIGHT,step=style["step"])
        elif style["step"]:
            _,(_,_,seats,_,_,route,grid,_),_,_,_,_,_,_=solution
            motion=follow_root(route,grid,seats,total=CUTS[-1],walk_stop=CUTS[1],
                               step_frames=(CUTS[-2]+6,CUTS[-1]-6))
            solution=(*solution[:3],motion,*solution[4:])
        write_bundle(temp,args,scene,meta,solution,job,film=film)
        temp.rename(destination)
        print("Published",destination,flush=True)
        return destination
    except Exception as exc:
        dump(temp/"failure.json",dict(job_id=job["job_id"],error=str(exc)))
        raise


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--scene",required=True)
    p.add_argument("--variant",type=int,default=0)
    p.add_argument("--cinematic",action="store_true",help="Add tracking, close-ups and a closing dolly shot")
    p.add_argument("--reuse-layout",type=Path,help="Replay the route and cameras from a published sample")
    p.add_argument("--blender",type=Path,required=True)
    p.add_argument("--ffmpeg",type=Path,required=True)
    p.add_argument("--codec",default="libx264")
    p.add_argument("--reference-bank",type=Path,required=True)
    p.add_argument("--motion",choices=["approach_hold","approach_step"])
    group=p.add_mutually_exclusive_group()
    group.add_argument("--cast",nargs=3)
    group.add_argument("--cast-seed",type=int)
    p.add_argument("--catalog",type=Path,default=ROOT/"runs/catalog/catalog.json")
    p.add_argument("--scenes",type=Path,default=ROOT/"scene")
    p.add_argument("--runs",type=Path,default=ROOT/"runs/arrival")
    p.add_argument("--runtime",type=Path,default=ROOT/"runtime")
    args=p.parse_args()
    cv2.setNumThreads(1)
    execute(args)


if __name__=="__main__":
    main()
