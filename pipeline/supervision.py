"""Frame annotations and prompt compilation from rendered scene facts."""
import json
import math
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np


def native(value):
    if isinstance(value,np.ndarray):
        return value.tolist()
    if isinstance(value,np.generic):
        return value.item()
    raise TypeError(f"Cannot encode {type(value)}")


def dump(path,data):
    path.write_text(json.dumps(data,default=native,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")


def box(mask):
    x,y,w,h=cv2.boundingRect(mask.astype(np.uint8))
    return [x,y,x+w,y+h] if w else None


def visibility(ids, own, selected):
    result,edges={},[]
    for label,dp in zip(selected,own):
        visible=ids==label
        projection=np.isfinite(dp)
        if np.any(visible & ~projection):
            raise ValueError(f"Visible pixels outside isolated instance projection for {label}")
        area=int(projection.sum())
        v=int(visible.sum())
        other=projection & ~visible
        counts=np.bincount(ids[other].ravel())
        if v+counts.sum()!=area:
            raise ValueError("Occlusion pixel conservation failed")
        result[str(label)]={"state":("outside" if not area else "hidden" if not v else "partial" if v<area else "visible"),
            "visible_pixels":v,"projected_pixels":area,"visible_fraction":v/area if area else None,
            "visible_box_xyxy":box(visible),"projected_box_xyxy":box(projection),
            "hidden_by":{str(i):int(c) for i,c in enumerate(counts) if c}}
        if area:
            for i in np.flatnonzero(counts):
                if i and counts[i]>=20 and counts[i]/area>=.03:
                    edges.append({"front":int(i),"back":int(label),"pixels":int(counts[i]),"fraction":float(counts[i]/area)})
    return result,edges


def events(frames):
    entries=defaultdict(list)
    for row in frames:
        for e in row["edges"]:
            key=row["shot_id"],e["front"],e["back"]
            spans=entries[key]
            if not spans or spans[-1]["end_frame_exclusive"]!=row["frame"]:
                spans.append(dict(shot_id=key[0],front=key[1],back=key[2],
                                  start_frame=row["frame"],end_frame_exclusive=row["frame"],peak_fraction=0))
            item=spans[-1]
            item["end_frame_exclusive"]=row["frame"]+1
            item["peak_fraction"]=max(item["peak_fraction"],e["fraction"])
    return sorted((e for spans in entries.values() for e in spans
                   if e["end_frame_exclusive"]-e["start_frame"]>=3),key=lambda e:(e["start_frame"],e["front"],e["back"]))


def palette(count):
    rng=np.random.default_rng(451)
    arr=rng.integers(55,225,(count+1,3),dtype=np.uint8)
    arr[0]=[22,27,38]
    arr[-3:]=[[234,92,97],[64,158,244],[53,214,156]]
    return arr


def overlay(rgb, ids, colors, tracks, edges, labels, frame):
    masked=colors[ids]
    out=(rgb.astype(np.float32)*.58+masked*.42).astype(np.uint8)
    out=np.ascontiguousarray(out)
    centers={}
    for key, value in tracks.items():
        b=value["visible_box_xyxy"]
        ident=int(key)
        if b and ident in labels:
            x,y,a,z=b
            text=labels[ident]
            color=tuple(map(int,colors[ident]))
            cv2.rectangle(out,(x,y),(a-1,z-1),color,2)
            cv2.putText(out,text,(x,max(20,y-5)),cv2.FONT_HERSHEY_SIMPLEX,.51,color,2,cv2.LINE_AA)
            centers[ident]=((a+x)//2,(z+y)//2)
    for e in sorted(edges,key=lambda x:x["pixels"],reverse=True)[:5]:
        if e["front"] in centers and e["back"] in centers:
            cv2.arrowedLine(out,centers[e["front"]],centers[e["back"]],(255,235,131),2,cv2.LINE_AA,tipLength=.20)
    shown=", ".join(f"{labels[e['front']]} > {labels[e['back']]}" for e in edges
                    if e["front"] in labels and e["back"] in labels)[:110]
    cv2.rectangle(out,(0,0),(out.shape[1],28),(24,31,39),-1)
    cv2.putText(out,f"{frame/24:.2f}s   {shown}",(9,20),cv2.FONT_HERSHEY_SIMPLEX,.46,(250,250,250),1,cv2.LINE_AA)
    return masked,out


def topdown(grid, seats, roots, cameras, upto):
    base=np.zeros((*grid.ground.shape,3),np.uint8)
    base[:]=[31,36,44]
    base[grid.ground==1]=[76,89,92]
    base[grid.actor_block==1]=[47,52,66]
    base[grid.actor_clear>=.29]=[118,126,116]
    size=432
    base=cv2.resize(base,(size,size),interpolation=cv2.INTER_NEAREST)
    def pt(xy):
        y,x=grid.ij(xy)
        return tuple(round(v*size/grid.ground.shape[0]) for v in (x,y))
    full=np.asarray([pt(p) for p in roots],np.int32)
    cv2.polylines(base,[full],False,(224,222,135),2,cv2.LINE_AA)
    for i,s in enumerate(seats):
        pos=pt(s["seat_xyz"])
        cv2.circle(base,pos,8,((236,111,97),(87,169,238))[i],-1)
        cv2.putText(base,f"S{i+1}",(pos[0]+10,pos[1]),cv2.FONT_HERSHEY_SIMPLEX,.54,(248,248,248),1)
    guest=pt(roots[upto])
    cv2.circle(base,guest,8,(76,215,139),-1)
    cv2.putText(base,"S3",(guest[0]+10,guest[1]),cv2.FONT_HERSHEY_SIMPLEX,.54,(248,248,248),1)
    for i,cam in enumerate(cameras):
        p,q=pt(cam["position"]),pt(cam["target"])
        cv2.arrowedLine(base,p,q,(218,170,244),1,cv2.LINE_AA,tipLength=.07)
        cv2.circle(base,p,5,(218,170,244),-1)
        cv2.putText(base,chr(ord("A")+i),(p[0]+7,p[1]+3),cv2.FONT_HERSHEY_SIMPLEX,.46,(255,255,255),1)
    cv2.rectangle(base,(0,0),(size,31),(24,31,39),-1)
    cv2.putText(base,"FLOOR PLAN   |   ARRIVAL ROUTE",(10,21),cv2.FONT_HERSHEY_SIMPLEX,.53,(245,245,245),1,cv2.LINE_AA)
    return base


def save_rgb(path,image):
    ok,encoded=cv2.imencode(path.suffix,cv2.cvtColor(image,cv2.COLOR_RGB2BGR))
    if not ok:
        raise IOError(path)
    encoded.tofile(path)


def save_16(path,image):
    ok,encoded=cv2.imencode(".png",image,[cv2.IMWRITE_PNG_COMPRESSION,2])
    if not ok:
        raise IOError(path)
    encoded.tofile(path)
