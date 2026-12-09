"""Camera paths and motion for the expanded sofa-arrival sequence."""
import itertools

import numpy as np

from .previs_cast import FPS, actor
from .raster import NEAR, project, render, shade
from .solve_arrival import RADIUS, interpolate, unit

from showrl.libraries import CAMERAS
CUTS=CAMERAS["cinematic"]["cuts"]
WALK_STOP=104
STEP_FRAMES=(212,248)


def ramp(x):
    a=np.clip(x,0.,1.)
    return a*a*(3.-2.*a)


def camera(position,target,lens,width):
    return {"position":np.asarray(position,dtype=float),"target":np.asarray(target,dtype=float),
            "lens_mm":lens,"focal_px":width*lens/36}


def left(v):
    return np.array([-v[1],v[0]])


def sign_side(axis,pos,origin):
    return float(left(axis) @ (pos-origin))


def follow_root(route,grid,seats,step=True,total=CUTS[-1],walk_stop=WALK_STOP,step_frames=STEP_FRAMES):
    roots=np.empty((total,3))
    roots[:,2]=grid.z
    roots[:walk_stop+1,:2]=interpolate(route,walk_stop+1)
    start=route[-1].copy()
    roots[walk_stop+1:,:2]=start
    center=np.mean([s["seat_xyz"][:2] for s in seats],axis=0)
    direction=unit(center-start)
    offset=np.zeros(2)
    # Prefer a step along the seating axis, with a lateral fallback.
    for size,vector in itertools.product([.58,.46,.34],[left(direction),-left(direction),-.74*direction,.60*direction]):
        stop=start+size*vector
        if (grid.segment(start,stop) and min(np.linalg.norm(stop-s["foot_xy"]) for s in seats)>=.53):
            offset=stop-start
            break
    begin,end=step_frames
    if step and np.linalg.norm(offset)>.20:
        roots[begin:end+1,:2]=interpolate(np.stack([start,start+offset]),end-begin+1)
        roots[end+1:,:2]=start+offset
    speed=np.gradient(roots,axis=0)*FPS
    headings=[]
    for i,(pos,vel) in enumerate(zip(roots,speed)):
        towards=unit(center-pos[:2])
        if i>=walk_stop:
            recipient=seats[0 if i<184 else 1]["seat_xyz"][:2]
            towards=unit(recipient-pos[:2])
        pace=ramp((np.linalg.norm(vel[:2])-.025)/.36)
        if i>=step_frames[0]:
            pace*=.48
        heading=unit((1-pace)*towards+pace*unit(vel[:2]))
        headings.append(heading)
    headings=np.asarray(headings)
    for i in range(1,len(headings)):
        headings[i]=unit(.32*headings[i]+.68*headings[i-1])
    return roots,speed,headings


def movie_actors(seats,forward,motion,labels,frame):
    roots,speed,heading=motion
    guest=roots[frame]
    people=[]
    actor_headings=[]
    for j,s in enumerate(seats):
        gaze=unit(guest[:2]-s["seat_xyz"][:2])
        engage=ramp((frame-(19+18*j))/58)
        # The listener looks toward the other sitter during the reverse and then back to the visitor.
        attention=.56*ramp((frame-149)/18)*(1-ramp((frame-185)/22)) if j==1 else 0.
        partner=unit(seats[1-j]["seat_xyz"][:2]-s["seat_xyz"][:2])
        view=unit((1-engage)*forward+engage*((1-attention)*gaze+attention*partner))
        root=np.r_[s["foot_xy"],guest[2]]
        people.append(actor(labels[j],j,root,forward,seated=s["seat_xyz"],look=view))
        actor_headings.append(view)
    people.append(actor(labels[2],2,guest,heading[frame]))
    actor_headings.append(heading[frame])
    vertices,faces,ids,colors,points=[],[],[],[],[]
    offset=0
    for v,f,l,c,p in people:
        vertices.append(v)
        faces.append(f+offset)
        ids.append(l)
        colors.append(c)
        points.append(p)
        offset+=len(v)
    mesh=tuple(np.concatenate(x) for x in (vertices,faces,ids,colors))
    return mesh,np.stack(points),np.stack(actor_headings)


class Search:
    def __init__(self,xyz,faces,ids,rgb,grid,seats,forward,motion,actor_ids,width,height):
        self.scene=(xyz,faces,ids,shade(xyz,faces,rgb))
        self.grid=grid
        self.seats=seats
        self.forward=forward
        self.motion=motion
        self.ids=actor_ids
        self.width=width
        self.height=height
        self.models={}

    def model(self,frame):
        if frame not in self.models:
            self.models[frame]=movie_actors(self.seats,self.forward,self.motion,self.ids,frame)
        return self.models[frame]

    def camera_path_valid(self,path):
        last=None
        for c in path:
            pos=c["position"][:2]
            if self.grid.clear(pos,camera=True)<.21:
                return False
            if last is not None:
                steps=max(2,int(np.linalg.norm(last-pos)/.025)+1)
                if min(self.grid.clear(v,camera=True) for v in np.linspace(last,pos,steps))<.21:
                    return False
            last=pos
        return True

    def focus_projected(self,c,frame,subject):
        # Score the head center of the actual lightweight actor.
        p=self.model(frame)[1][subject,3]
        x,y,z=project(p[None,:],c,self.width,self.height)[0]
        if z<.40 or not .08*self.width<x<.92*self.width or not .08*self.height<y<.82*self.height:
            return None
        return x/self.width,y/self.height,c["focal_px"]*.238/z/self.height

    def visibility(self,c,frame,subject=None):
        # Render a small real-depth preview so walls, furniture and framing contribute.
        cc=dict(c,focal_px=c["focal_px"]/4)
        wr,hr=self.width//4,self.height//4
        owned=[int(x) for x in self.ids]
        bg=render(*self.scene,cc,wr,hr,owned)
        mesh,points,_=self.model(frame)
        _,labels,_,own=render(*mesh,cc,wr,hr,owned,bg)
        result=[]
        for i,uid in enumerate(owned):
            inside=np.isfinite(own[i])
            vis=labels==uid
            count=np.count_nonzero(vis)
            fraction=count/max(1,np.count_nonzero(inside))
            hpt=project(points[i,3:4],cc,wr,hr)[0]
            x,y=np.floor(hpt[:2]).astype(int)
            head=hpt[2]>NEAR and 0<=x<wr and 0<=y<hr and labels[y,x]==uid
            result.append((count,fraction,head))
        return result,float(np.mean(bg[1]==0))

    def follow(self,start,end):
        roots=self.motion[0][:,:2]
        samples=np.linspace(start,end-1,5).astype(int)
        tangent=unit(roots[end-1]-roots[start])
        across=left(tangent)
        options=[]
        for along,side,lens,height,gain in itertools.product(
            [-2.15,-1.5,-.9,.1,.8,1.45,2.05],[-2.15,2.15,-1.5,1.5,-.95,.95],
            [34,28,25,21],[1.30,1.56], [1.,.72]):
            if abs(along)+abs(side)<1.5:
                continue
            anchor=roots[start]+along*tangent+side*across
            cams=[]
            for f in range(start,end):
                p=anchor+(roots[f]-roots[start])*gain
                gaze=roots[f]+.15*tangent
                cams.append(camera(np.r_[p,self.grid.z+height],np.r_[gaze,self.grid.z+1.13],lens,self.width))
            key=[self.focus_projected(cams[f-start],f,2) for f in samples]
            if any(k is None or not .088<k[2]<.31 for k in key):
                continue
            if not self.camera_path_valid(cams):
                continue
            displacement=np.linalg.norm(cams[-1]["position"]-cams[0]["position"])
            if displacement<.30:
                continue
            cost=abs(np.mean([k[2] for k in key])-.145)-.16*displacement+.055*abs(along)
            options.append((cost,cams))
        for _,cams in sorted(options,key=lambda x:x[0])[:48]:
            reports=[self.visibility(cams[k-start],k,2) for k in samples]
            if all(m[2][0]>=130 and m[2][2] and holes<.10 for m,holes in reports):
                return cams
        raise ValueError("No collision-free tracking camera with a clear visitor found")

    def close_options(self,subject,frame,axis,mid,axis_sign):
        _,pts,heads=self.model(frame)
        person=pts[subject,3]
        gaze=heads[subject]
        side=left(gaze)
        options=[]
        for d,t,lens,drop in itertools.product(
                [.88,1.18,1.52,1.95,2.4,2.9],[.21,-.21,.47,-.47,.75,-.75,1.02,-1.02,1.3,-1.3],
                [50,58,65,74],[.07,.13]):
            xy=person[:2]+d*gaze+t*side
            if axis_sign*sign_side(axis,xy,mid)<.12 or self.grid.clear(xy,camera=True)<.22:
                continue
            cam=camera(np.r_[xy,person[2]+(.01 if subject==2 else .17)],
                       person-np.array([0,0,drop]),lens,self.width)
            size=self.focus_projected(cam,frame,subject)
            if size is None or not .23<=size[2]<=.58:
                continue
            value=abs(size[2]-.37)+.035*abs(t/max(d,.01))-.034*min(self.grid.clear(xy,camera=True),.8)
            options.append((value,cam))
        # Cache is intentionally scoped to an exact camera-frame pair.
        results=[]
        for cost,cam in sorted(options,key=lambda a:a[0])[:65]:
            state,holes=self.visibility(cam,frame,subject)
            main=state[subject]
            if holes<.04 and main[0]>290 and main[1]>.91 and main[2]:
                results.append((cost,cam))
            if len(results)>=4:
                break
        return results

    def two_close(self):
        roots=self.motion[0]
        center=self.seats[0]["seat_xyz"][:2]
        axis=unit(roots[126,:2]-center)
        pairs=[]
        for side_sign in (1,-1):
            x=self.close_options(2,126,axis,center,side_sign)
            if not x:
                continue
            y=self.close_options(0,175,axis,center,side_sign)
            for a,b in itertools.product(x,y):
                if np.linalg.norm(a[1]["position"]-b[1]["position"])>.55:
                    pairs.append((a[0]+b[0],a[1],b[1],side_sign))
        if not pairs:
            raise ValueError("No paired close-up cameras on one side of the conversation axis")
        _,a,b,sign=min(pairs,key=lambda x:x[0])
        return a,b,sign

    def closing(self,base,start,end):
        root=self.motion[0]
        mid=np.mean([s["seat_xyz"][:2] for s in self.seats],axis=0)
        target=.78*mid+.22*root[end-1,:2]
        broad=unit(base["position"][:2]-mid)
        track=left(broad)
        samples=np.linspace(start,end-1,4).astype(int)
        options=[]
        for radial,slide,offset,lens in itertools.product(
            [.48,.65,-.38,-.55,-.78],[.68,-.68,.45,-.45],[-.30,.30,-.7,.7,0],
            [base["lens_mm"],24,27,21]):
            a=base["position"][:2]+offset*track
            move=radial*broad+slide*track
            cams=[]
            for i in range(start,end):
                p=a+ramp((i-start)/(end-start-1))*move
                cams.append(camera(np.r_[p,self.grid.z+1.47],np.r_[target,self.grid.z+1.02],lens,self.width))
            if not self.camera_path_valid(cams):
                continue
            if any(self.focus_projected(cams[f-start],f,j) is None for f in samples for j in range(3)):
                continue
            options.append((abs(lens-26)*.009-.16*np.linalg.norm(move),cams,move))
        for _,cams,move in sorted(options,key=lambda x:x[0])[:45]:
            results=[self.visibility(cams[f-start],f) for f in samples]
            if all(holes<.10 and all(n>35 and r>.57 and head for n,r,head in people) for people,holes in results):
                desc="wide_dolly_out" if move @ broad>0 else "wide_dolly_in"
                return cams,desc
        raise ValueError("No moving wide shot preserves all three visible faces")


def plan_movie(geometry,seats,forward,route,grid,wide,actor_ids,width,height,step=True):
    motion=follow_root(route,grid,seats,step=step)
    search=Search(*geometry,grid,seats,forward,motion,actor_ids,width,height)
    moving=search.follow(CUTS[1],CUTS[2])
    close,reverse,side=search.two_close()
    ending,label=search.closing(wide,CUTS[4],CUTS[-1])
    tracks=[[wide]*CUTS[1],moving,[close]*(CUTS[3]-CUTS[2]),
            [reverse]*(CUTS[4]-CUTS[3]),ending]
    descriptions=[("A","establishing",None),("B","follow",3),("C","visitor_close",3),
                  ("D","seated_reverse_close",1),("E",label,None)]
    spans=[]
    for i,((cam,style,subject),path,a,b) in enumerate(zip(descriptions,tracks,CUTS[:-1],CUTS[1:]),1):
        span=dict(shot_id=i,camera_id=cam,style=style,focus_subject=subject,start_frame=a,end_frame_exclusive=b)
        span["camera_displacement_m"]=float(np.linalg.norm(path[0]["position"]-path[-1]["position"]))
        if cam in ("C","D"):
            span["dialogue_axis_side"]=side
        spans.append(span)
    print("Shot plan:",[(s["camera_id"],s["style"],round(s["camera_displacement_m"],2)) for s in spans],flush=True)
    return motion,spans,sum(tracks,[]),search.scene
