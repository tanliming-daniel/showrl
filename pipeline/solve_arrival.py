"""Metric floor sampling, collision dilation and sofa-arrival route planning."""
import heapq
import itertools
import math
import re

import cv2
import numpy as np
from numba import njit

from .raster import project

STEP=.06
RADIUS=.29


def unit(v):
    return v/max(1e-9,np.linalg.norm(v))


@njit
def paint(poly,n,out,lo,step):
    h,w=out.shape
    for k in range(1,n-1):
        ax,ay=(poly[0,:2]-lo)/step
        bx,by=(poly[k,:2]-lo)/step
        cx,cy=(poly[k+1,:2]-lo)/step
        det=(by-cy)*(ax-cx)+(cx-bx)*(ay-cy)
        if abs(det)<1e-6:
            # Vertical walls have little or no area in the XY projection.
            for ex,ey in ((bx,by),(cx,cy)):
                steps=int(max(abs(ex-ax),abs(ey-ay)))+1
                for j in range(steps+1):
                    x=int(math.floor(ax+(ex-ax)*j/steps+.5))
                    y=int(math.floor(ay+(ey-ay)*j/steps+.5))
                    if 0<=x<w and 0<=y<h:
                        out[y,x]=1
            continue
        for y in range(max(0,math.ceil(min(ay,by,cy)-.55)),min(h,math.floor(max(ay,by,cy)+.55)+1)):
            for x in range(max(0,math.ceil(min(ax,bx,cx)-.55)),min(w,math.floor(max(ax,bx,cx)+.55)+1)):
                a=((by-cy)*(x-cx)+(cx-bx)*(y-cy))/det
                b=((cy-ay)*(x-cx)+(ax-cx)*(y-cy))/det
                if min(a,b,1-a-b)>=-1e-6:
                    out[y,x]=1


@njit
def clip_z(src,n,dst,z,sign):
    size=0
    for i in range(n):
        a,b=src[i],src[(i+1)%n]
        a_in=sign*(a[2]-z)>=0
        b_in=sign*(b[2]-z)>=0
        if a_in:
            dst[size]=a
            size+=1
        if a_in!=b_in:
            dst[size]=a+(b-a)*((z-a[2])/(b[2]-a[2]))
            size+=1
    return size


@njit
def occupancy(tris,lo,step,w,h,z0,z1):
    grid=np.zeros((h,w),np.uint8)
    p=np.empty((7,3),np.float64)
    q=np.empty((7,3),np.float64)
    for tri in tris:
        if min(tri[:,2])>z1 or max(tri[:,2])<z0:
            continue
        n=clip_z(tri,3,p,z0,1)
        n=clip_z(p,n,q,z1,-1)
        paint(q,n,grid,lo,step)
    return grid


@njit
def surface_z(tris, xy):
    maximum=-np.inf
    x,y=xy
    for tri in tris:
        a,b,c=tri
        det=(b[1]-c[1])*(a[0]-c[0])+(c[0]-b[0])*(a[1]-c[1])
        if abs(det)<1e-10:
            continue
        u=((b[1]-c[1])*(x-c[0])+(c[0]-b[0])*(y-c[1]))/det
        v=((c[1]-a[1])*(x-c[0])+(a[0]-c[0])*(y-c[1]))/det
        if min(u,v,1-u-v)>=-1e-6:
            maximum=max(maximum,u*a[2]+v*b[2]+(1-u-v)*c[2])
    return maximum


class Grid:
    def __init__(self, tris, labels, origin, floor, sofa):
        self.lo=np.asarray(origin,dtype=float)-6
        self.z=floor
        n=round(12/STEP)+1
        floor_grid = occupancy(tris,self.lo,STEP,n,n,floor-.034,floor+.034)
        self.ground = cv2.morphologyEx(floor_grid,cv2.MORPH_CLOSE,np.ones((3,3),np.uint8))
        self.actor_block = occupancy(tris,self.lo,STEP,n,n,floor+.07,floor+1.85)
        self.foot_block = occupancy(tris[labels!=sofa],self.lo,STEP,n,n,floor+.09,floor+.60)
        self.cam_block = occupancy(tris,self.lo,STEP,n,n,floor+.94,floor+1.94)
        self.actor_clear = self.clearance(self.actor_block)
        self.cam_clear = self.clearance(self.cam_block)

    def clearance(self, blocked):
        valid=(1-blocked)*self.ground
        valid[[0,-1],:]=0
        valid[:,[0,-1]]=0
        return cv2.distanceTransform(valid,cv2.DIST_L2,cv2.DIST_MASK_PRECISE)*STEP

    def ij(self,p):
        x,y=np.rint((np.asarray(p)[:2]-self.lo)/STEP).astype(int)
        return int(y),int(x)

    def xy(self,node):
        return self.lo+STEP*np.array(node[::-1])

    def lookup(self, arr,p):
        j,i=self.ij(p)
        if 0<=j<arr.shape[0] and 0<=i<arr.shape[1]:
            return arr[j,i]
        return 0

    def clear(self, p, camera=False):
        return self.lookup(self.cam_clear if camera else self.actor_clear,p)

    def segment(self,a,b,radius=RADIUS):
        return all(self.clear(p)>=radius for p in np.linspace(a,b,max(2,int(np.linalg.norm(b-a)/(.40*STEP))+1)))

    def solve(self,start,stop):
        if self.segment(start, stop):
            return np.array([start,stop])
        s,t=self.ij(start),self.ij(stop)
        field=self.actor_clear
        visited={}
        cost={s:0.}
        todo=[(0.,0.,s)]
        while todo:
            _,distance,node=heapq.heappop(todo)
            if distance>cost[node]:
                continue
            if node==t:
                chain=[node]
                while chain[-1]!=s:
                    chain.append(visited[chain[-1]])
                points=[start]+[self.xy(k) for k in chain[-2:0:-1]]+[stop]
                path=[start]
                j=0
                while j<len(points)-1:
                    nxt=next((k for k in range(len(points)-1,j,-1) if self.segment(points[j],points[k])),None)
                    if nxt is None:
                        return None
                    path.append(points[nxt])
                    j=nxt
                return np.asarray(path)
            for dj,di in itertools.product((-1,0,1),repeat=2):
                if dj==di==0:
                    continue
                j,i=node
                m=(j+dj,i+di)
                if not (0<m[0]<field.shape[0]-1 and 0<m[1]<field.shape[1]-1):
                    continue
                if min(field[m],field[j+dj,i],field[j,i+di])<RADIUS:
                    continue
                weight=math.hypot(dj,di)*(1+0.08/max(.1,field[m]))
                nd=distance+weight
                if nd<cost.get(m,np.inf):
                    cost[m]=nd
                    visited[m]=node
                    heapq.heappush(todo,(nd+math.hypot(m[0]-t[0],m[1]-t[1]),nd,m))
        return None


def seat_pool(meta,tris):
    """Named cushions give candidates. Support is measured against actual triangles."""
    grouped={}
    for part in meta["parts"]:
        grouped.setdefault(part["id"],[]).append(part)
    found=[]
    for asset in meta["registry"]:
        if asset["category"]!="sofa":
            continue
        parts=grouped[asset["id"]]
        backs=[p for p in parts if re.search(r"\bback\b|backrest",p["name"],re.I)]
        backs=[p for p in backs if np.prod(np.subtract(p["hi"],p["lo"]))>.02]
        if not backs:
            continue
        seeds=[]
        for p in parts:
            dims=np.subtract(p["hi"],p["lo"])
            name=p["name"].lower()
            if p["seat_hint"] and not re.search(r"stitch|welt|deck|rail|support|base|frame|back",name) and min(dims[:2])>=.36 and dims[2]>=.05:
                xy=np.mean([p["lo"],p["hi"]],axis=0)[:2]
                seeds.append((xy,p))
        if len(seeds)==1:
            # Split a single sufficiently long bench cushion along the actual seat axis.
            xy,p=seeds[0]
            verts=tris[p["triangle_start"]:p["triangle_start"]+p["triangle_count"],:,:2].reshape(-1,2)
            _,vec=np.linalg.eigh(np.cov(verts.T))
            tangent=vec[:,-1]
            length=np.ptp(verts @ tangent)
            if length>=1.25:
                seeds=[(xy+tangent*length*q,p) for q in [-.24,.24]]
        for a,b in itertools.combinations(seeds,2):
            x,p=a
            y,q=b
            length=np.linalg.norm(x-y)
            if not .53<length<1.45:
                continue
            mid=(x+y)/2
            tangent=unit(y-x)
            forward=np.array([-tangent[1],tangent[0]])
            back_mid=np.mean([np.mean([b["lo"],b["hi"]],axis=0)[:2] for b in backs],axis=0)
            if (mid-back_mid) @ forward < 0:
                forward *= -1
            if abs((mid-back_mid) @ forward)<.10:
                continue
            seats=[]
            for xy,part in [(x,p),(y,q)]:
                bounds=part["triangle_start"],part["triangle_start"]+part["triangle_count"]
                local=tris[slice(*bounds)]
                center=xy+forward*.06
                probes=[surface_z(local,center+forward*dx+tangent*dy)
                        for dx,dy in [(0,0),(.08,.11),(.08,-.11),(-.08,.11),(-.08,-.11)]]
                if not all(np.isfinite(probes)) or np.ptp(probes)>.09:
                    break
                seats.append({"seat_xyz":np.r_[center,probes[0]],"surface":part["name"],
                              "support_probe_z_m":probes})
            if len(seats)==2:
                found.append((asset,seats,forward,tangent))
    return found


def find_floor(tris, candidate, forward, tangent):
    """Choose the nearest broad horizontal support below the seat."""
    z_limit=min(s["seat_xyz"][2] for s in candidate)
    mid=np.mean([s["seat_xyz"][:2] for s in candidate],axis=0)
    flat=(np.ptp(tris[:,:,2],axis=1)<.025)&(tris[:,0,2]<z_limit-.28)&(tris[:,0,2]>z_limit-.65)
    floors=tris[flat]
    if not len(floors):
        return None
    values=[surface_z(floors,mid+forward*dy+tangent*dx) for dy in [.60,1.0,1.4] for dx in [-.8,0,.8]]
    hits=[round(z/.025)*.025 for z in values if np.isfinite(z)]
    if not hits:
        return None
    floor=max(set(hits),key=hits.count)
    return floor if hits.count(floor)>=4 else None


def interpolate(path,count):
    d=np.r_[0,np.cumsum(np.linalg.norm(np.diff(path,axis=0),axis=1))]
    u=np.linspace(0,1,count)
    s=(3*u*u-2*u*u*u)*d[-1]
    return np.stack([np.interp(s,d,path[:,i]) for i in range(2)],axis=-1)


def align_seats(seats, grid, forward):
    for s in seats:
        s["foot_xy"]=s["seat_xyz"][:2]+forward*.47
        h=s["seat_xyz"][2]-grid.z
        if not .33<=h<=.58:
            return False
        if not all(grid.lookup(grid.ground,s["foot_xy"]+d) and not grid.lookup(grid.foot_block,s["foot_xy"]+d)
                   for d in (np.zeros(2),np.array([.07,0]),np.array([-.07,0]),np.array([0,.07]),np.array([0,-.07]))):
            return False
    return True


def camera_options(grid, mid, face, sideways, seat_points, path, width,height):
    samples=np.r_[seat_points, np.c_[path[np.linspace(0,len(path)-1,9).astype(int)],
                                   np.full(9, grid.z+1.73)]]
    front_count=len(seat_points)
    target=np.r_[.70*mid+.30*path.mean(axis=0),grid.z+.94]
    for dist,across,lens in itertools.product([2.30,2.75,3.35,4.10,4.9,5.7],
                        [-2.4,2.4,-1.95,1.95,-1.25,1.25,-.60,.60,0.], [40,34,28,24,21,18]):
        xy=mid+face*dist+sideways*across
        if grid.clear(xy,camera=True)<.24:
            continue
        camera={"position":np.r_[xy,grid.z+1.46],"target":target,"focal_px":width*lens/36.,"lens_mm":lens}
        q=project(samples,camera,width,height)
        a,b=q[:front_count],q[front_count:]
        if q[:,2].min()<.50 or a[:,0].min()<.08*width or a[:,0].max()>.92*width or a[:,1].min()<.09*height:
            continue
        if min(b[-1,0],width-b[-1,0])<.10*width or b[:,1].min()<.06*height or b[-1,1]>.70*height:
            continue
        if np.count_nonzero((b[:,0]>0)&(b[:,0]<width))<6:
            continue
        yield camera


def route_candidates(mid, forward, side, grid):
    for sign in [1,-1]:
        for stop_forward,stop_side in itertools.product([.92,1.25,1.55,1.90,2.25],[.85,1.15,.58,1.45,1.85,0.0]):
            stop=mid+forward*stop_forward+side*stop_side*sign
            if grid.clear(stop)<RADIUS:
                continue
            for delta in [2.7,2.1,1.65,1.42]:
                for vx,vy in [(0,1),(.54,.84),(.85,.52),(1.,0),(-.50,.86),(0,-1),(.7,-.7),(-.82,.57),(.95,-.3),(-1.,0)]:
                    start=stop+delta*(forward*vx+side*vy*sign)
                    if grid.clear(start)<RADIUS:
                        continue
                    yield start,stop


def plan_arrival(meta, xyz, faces, labels, width,height,seed=0):
    tris=xyz[faces]
    planned=[]
    rng=np.random.default_rng(seed)
    for asset,seats,front,side in seat_pool(meta,tris):
        floor=find_floor(tris,seats,front,side)
        if floor is None:
            continue
        mid=np.mean([s["seat_xyz"][:2] for s in seats],axis=0)
        grid=Grid(tris,labels,mid,floor,asset["id"])
        if not align_seats(seats,grid,front):
            continue
        people=np.array([s["seat_xyz"]+[0,0,.87] for s in seats])
        seen=0
        routes=list(route_candidates(mid,front,side,grid))
        order=rng.permutation(len(routes))
        for index in order:
            start,stop=routes[index]
            if min(np.linalg.norm(stop-s["foot_xy"]) for s in seats)<.64:
                continue
            # The first pass processes straight feasible paths. Bends use a small A* fallback.
            clear=grid.segment(start,stop)
            if not clear and seen>12:
                continue
            if not clear:
                seen+=1
            route=grid.solve(start,stop)
            if route is None:
                continue
            length=np.linalg.norm(np.diff(route,axis=0),axis=1).sum()
            if not 1.35<=length<=3.5:
                continue
            walk=interpolate(route,97)
            if min(np.linalg.norm(walk-s["foot_xy"],axis=1).min() for s in seats)<.49:
                continue
            for cam in camera_options(grid,mid,front,side,people,walk,width,height):
                # Favor a legible action and a short crossing of a seated person's silhouette.
                q=project(np.r_[people,np.c_[walk[::8],np.full(13,floor+1.05)]],cam,width,height)
                screen=q[2:,0]
                dx=np.abs(screen[:,None]-q[:2,0])
                near=(dx<width*.068)&(q[2:,2,None]<q[:2,2])
                end_radius = cam['focal_px']*.30/max(.5,q[-1,2])
                end_clear=min(dx[-1])>max(.095*width,1.45*end_radius)
                if not end_clear:
                    continue
                estimated=(near.sum(axis=0).max())
                impact=min(estimated,4)/4
                scale=(cam["focal_px"]/q[:2,2]).mean()/height
                center=np.mean(q[:2,0])/width
                score=1.6*impact + .9*min(abs(screen[-1]-screen[0])/width,.60) - abs(scale-.24) - .8*abs(center-.45)
                if max(abs(screen[0]-width/2), abs(screen[-1]-width/2))>width*.57:
                    score-=.24
                score-=.06*len(route)
                planned.append((score,asset,seats,front,side,route,grid,cam))
    if not planned:
        raise ValueError("No supported two-seat sofa, walkable arrival path and compatible establishing camera found")
    best=[]
    seen=set()
    for item in sorted(planned,key=lambda r:r[0],reverse=True):
        key=tuple(np.r_[item[5][0],item[5][-1],item[7]["position"][:2]].round(1))
        if key not in seen:
            seen.add(key)
            best.append(item)
        if len(best)==56:
            break
    return best
