"""StageRecon-style previs actors and alternate cameras for sofa arrival."""
import itertools

import numpy as np

from .raster import project, shade
from .solve_arrival import interpolate, unit

FPS=24
from showrl.libraries import CAMERAS
CUTS=CAMERAS["classic"]["cuts"]
ACTOR_COLORS=np.array([[.83,.32,.28],[.30,.62,.85],[.29,.70,.50]])
PROXY_HEIGHT_M=1.70
BODY_RADIUS_M=.18
HEAD_RADIUS_M=min(.07*PROXY_HEIGHT_M,.8*BODY_RADIUS_M)


def strips(rows, cols, wrap):
    faces=[]
    for i in range(rows-1):
        for j in range(cols if wrap else cols-1):
            a=i*cols+j
            b=i*cols+(j+1)%cols
            faces.extend([[a,b,a+cols],[b,b+cols,a+cols]])
    return np.asarray(faces,np.int32)


def make_templates():
    angles=np.arange(24)*2*np.pi/24
    ring=np.c_[np.cos(angles),np.sin(angles)]
    cylinder=np.r_[np.c_[ring,np.zeros(24)],np.c_[ring,np.ones(24)],[[0,0,0],[0,0,1]]]
    caps=[]
    for j in range(24):
        k=(j+1)%24
        caps.extend([[48,k,j],[49,j+24,k+24]])
    body_faces=np.r_[strips(2,24,True),caps]
    lat, lon=np.meshgrid(np.linspace(-np.pi/2,np.pi/2,13),angles,indexing="ij")
    sphere=np.stack((np.cos(lat)*np.cos(lon),np.cos(lat)*np.sin(lon),np.sin(lat)),axis=-1).reshape(-1,3)
    band_lat,band_lon=np.meshgrid(np.linspace(-.10,.26,5),np.linspace(-.725,.725,25),indexing="ij")
    band=np.stack((np.cos(band_lat)*np.cos(band_lon),np.cos(band_lat)*np.sin(band_lon),np.sin(band_lat)),axis=-1).reshape(-1,3)
    return cylinder,body_faces,sphere,strips(13,24,True),1.012*band,strips(5,25,False)


CYLINDER,CYL_FACES,SPHERE,SPH_FACES,BAND,BAND_FACES=make_templates()


def actor(label,index,root,forward,seated=None,look=None):
    up=np.array([0.,0.,1.])
    # Local +X faces forward, like StageRecon's head-cylinder proxy.
    axis=np.r_[unit(look) if look is not None else forward,0.]
    basis=np.stack((axis,np.cross(up,axis),up),axis=1)
    bottom=root if seated is None else seated
    pelvis=bottom+up*(.89 if seated is None else .085)
    head=bottom+up*(PROXY_HEIGHT_M-HEAD_RADIUS_M if seated is None else .675)
    body_height=head[2]-HEAD_RADIUS_M-bottom[2]
    body=CYLINDER*np.array([BODY_RADIUS_M,BODY_RADIUS_M,body_height])+bottom
    sphere=HEAD_RADIUS_M*SPHERE+head
    band=(HEAD_RADIUS_M*BAND) @ basis.T+head
    vertices=np.concatenate((body,sphere,band))
    faces=np.concatenate((CYL_FACES,SPH_FACES+len(body),BAND_FACES+len(body)+len(sphere)))
    color=np.r_[np.tile(ACTOR_COLORS[index],(len(CYL_FACES)+len(SPH_FACES),1)),
                np.tile([.90,.88,.72],(len(BAND_FACES),1))]
    labels=np.full(len(faces),label,np.uint16)
    foot_axis=np.array([forward[1],-forward[0],0.])
    # Feet stay as floor-plan anchors for downstream readers. The mesh has no feet.
    feet=[root+foot_axis*side*.10 for side in (-1,1)]
    chest=pelvis+up*.27
    points=np.array([root,pelvis,chest,head,*feet])
    return vertices,faces,labels,shade(vertices,faces,color),points


def positions(route,floor):
    way=interpolate(route,CUTS[1]+1)
    roots=np.c_[np.r_[way,np.repeat(way[-1:],CUTS[-1]-len(way),axis=0)],np.full(CUTS[-1],floor)]
    velocity=np.gradient(roots,axis=0)*FPS
    travelled=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(roots,axis=0),axis=1))]
    return roots,velocity,travelled


def world_at(seats, forward, route, floor, i, labels, motion):
    roots,vel,_=motion
    guest=roots[i]
    people=[]
    for j,s in enumerate(seats):
        turn=np.clip((i-32-j*7)/48,0,1)*.78
        head_dir=unit((1-turn)*forward+turn*unit(guest[:2]-s["seat_xyz"][:2]))
        foot_root=np.r_[s["foot_xy"],floor]
        people.append(actor(labels[j],j,foot_root,forward,seated=s["seat_xyz"],look=head_dir))
    delta=vel[i,:2]
    speed=np.linalg.norm(delta)
    gaze=unit(np.mean([s["seat_xyz"][:2] for s in seats],axis=0)-guest[:2])
    direction=unit(delta) if speed>.04 else gaze
    blend=np.clip((i-(CUTS[1]-19))/19,0,1)
    forward_guest=unit((1-blend)*direction+blend*gaze)
    people.append(actor(labels[2],2,guest,forward_guest))
    verts,faces,ids,colors,points=[],[],[],[],[]
    size=0
    for v,f,l,c,p in people:
        verts.append(v)
        faces.append(f+size)
        ids.append(l)
        colors.append(c)
        points.append(p)
        size+=len(v)
    return tuple(np.concatenate(x) for x in (verts,faces,ids,colors)),np.stack(points)


def cam_side(a,b,c):
    d=b-a
    q=c-a
    return d[0]*q[1]-d[1]*q[0]


def visitor_cameras(grid, seats, route, establishing, width,height):
    end=route[-1]
    mid=np.mean([s["seat_xyz"][:2] for s in seats],axis=0)
    axis=unit(end-mid)
    side=np.array([axis[1],-axis[0]])
    axis_side=cam_side(mid,end,establishing["position"][:2])
    choices=[]
    for d,t,lens in itertools.product([1.10,1.55,2.10,2.65,3.25,3.7],[.52,-.52,.90,-.90,1.4,-1.4,1.9,-1.9,2.4,-2.4],[60,50,44,38,32,28]):
        pos=end-axis*d+side*t
        if cam_side(mid,end,pos)*axis_side < .02 or grid.clear(pos,camera=True)<.24:
            continue
        cam={"position":np.r_[pos,grid.z+1.46],"target":np.r_[end+side*.12,grid.z+1.22],
             "focal_px":width*lens/36.,"lens_mm":lens}
        chest,head=project([[*end,grid.z+1.00],[*end,grid.z+1.68]],cam,width,height)
        size=(chest[1]-head[1])/height
        if .20<=size<=.48 and head[1]>.10*height:
            choices.append((abs(size-.33)+.04*abs(t),cam))
    return [cam for _,cam in sorted(choices,key=lambda item:item[0])]
