"""Single-sample opaque rasterizer for identical RGB, instance and depth pixels."""
import math

import numpy as np
from numba import njit

NEAR = .08


@njit
def triangle(screen, z, color, label, depth, ids, rgb, own, layer):
    h, w = depth.shape
    ax, ay = screen[0]
    bx, by = screen[1]
    cx, cy = screen[2]
    lo_x = max(0, int(math.ceil(min(ax,bx,cx)-.5)))
    hi_x = min(w-1, int(math.floor(max(ax,bx,cx)-.5)))
    lo_y = max(0, int(math.ceil(min(ay,by,cy)-.5)))
    hi_y = min(h-1, int(math.floor(max(ay,by,cy)-.5)))
    det = (by-cy)*(ax-cx)+(cx-bx)*(ay-cy)
    if abs(det)<1e-9:
        return
    for y in range(lo_y,hi_y+1):
        py = y+.5
        for x in range(lo_x,hi_x+1):
            px = x+.5
            a = ((by-cy)*(px-cx)+(cx-bx)*(py-cy))/det
            b = ((cy-ay)*(px-cx)+(ax-cx)*(py-cy))/det
            c = 1-a-b
            if min(a,b,c) < -1e-8:
                continue
            distance = 1.0/(a/z[0]+b/z[1]+c/z[2])
            if layer >= 0 and distance < own[layer,y,x]:
                own[layer,y,x] = distance
            if distance < depth[y,x] or (distance == depth[y,x] and label < ids[y,x]):
                depth[y,x] = distance
                ids[y,x] = label
                rgb[y,x,0] = color[0]
                rgb[y,x,1] = color[1]
                rgb[y,x,2] = color[2]


@njit
def rasterize(view, faces, labels, colors, focal, center_x, center_y, depth, ids, rgb, own, lookup):
    src = np.empty((3,3), np.float64)
    polygon = np.empty((4,3), np.float64)
    screen = np.empty((3,2), np.float64)
    z = np.empty(3,np.float64)
    for n in range(len(faces)):
        face = faces[n]
        count = 0
        for j in range(3):
            src[j] = view[face[j]]
            count += src[j,2] >= NEAR
        if count == 0:
            continue
        split = 0
        if count == 3:
            polygon[:3] = src
            split = 3
        else:
            for j in range(3):
                a,b = src[j],src[(j+1)%3]
                if a[2]>=NEAR:
                    polygon[split] = a
                    split += 1
                if (a[2]>=NEAR) != (b[2]>=NEAR):
                    t = (NEAR-a[2])/(b[2]-a[2])
                    polygon[split] = a+t*(b-a)
                    split += 1
        for j in range(1,split-1):
            for dst, source in enumerate((0,j,j+1)):
                q = polygon[source]
                z[dst] = q[2]
                screen[dst,0] = focal*q[0]/q[2]+center_x
                screen[dst,1] = focal*q[1]/q[2]+center_y
            triangle(screen,z,colors[n],labels[n],depth,ids,rgb,own,lookup[labels[n]])


def shade(xyz, faces, rgb):
    tri = xyz[faces]
    normal = np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0])
    normal /= np.maximum(1e-8,np.linalg.norm(normal,axis=1)[:,None])
    light = np.array([-.42,-.31,.85])
    gain = .66 + .34*np.abs(normal @ light)
    return (255*np.clip(rgb*gain[:,None],0,1)).astype(np.uint8)


def camera_basis(pos, goal):
    forward = goal-pos
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, [0,0,1])
    right /= np.linalg.norm(right)
    down = np.cross(forward, right)
    return np.array([right, down, forward])


def render(xyz, faces, labels, colors, plan, width, height, own_ids, background=None):
    pos, goal, focal = [plan[k] for k in ("position","target","focal_px")]
    basis = camera_basis(pos,goal)
    if background is None:
        depth = np.full((height,width),np.inf,np.float32)
        ids = np.zeros((height,width),np.uint16)
        rgb = np.full((height,width,3),[82,88,99],np.uint8)
        own = np.full((len(own_ids),height,width),np.inf,np.float32)
    else:
        depth,ids,rgb,own = (x.copy() for x in background)
    lookup = np.full(65536,-1,np.int32)
    lookup[own_ids] = np.arange(len(own_ids))
    rasterize((xyz-pos) @ basis.T, faces, labels, colors, focal,width/2,height/2,depth,ids,rgb,own,lookup)
    return depth,ids,rgb,own


def project(points, camera, width, height):
    q = (np.asarray(points)-camera["position"]) @ camera_basis(camera["position"],camera["target"]).T
    q[:,:2] = q[:,:2]/np.maximum(q[:,2:],NEAR)*camera["focal_px"]+np.array([width/2,height/2])
    return q
