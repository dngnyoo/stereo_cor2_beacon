"""Continuous evidence and streamed local motion on the full observed lattice."""
import numpy as np
from scipy.ndimage import convolve1d
from numba import njit


def membership(x, valid, scale, mode):
    if scale <= 0:
        raise ValueError("scale must be positive")
    y=np.where(valid,x,0)/scale
    if mode=="linear":
        z=np.minimum(y/2,1)
    elif mode=="rational":
        z=y/(1+y)
    elif mode=="exponential":
        z=-np.expm1(-np.log(2)*y)
    else:
        raise ValueError(mode)
    return np.where(valid,z,np.nan)


def box(x,width):
    kernel=np.ones(width)
    radial=convolve1d(x,kernel,axis=2,mode="constant")
    return convolve1d(radial,kernel,axis=1,mode="wrap")


def transition(a,b,valid_a,valid_b,steps,width=5,retain_all=False):
    """Stream all admissible shifts; keep best source choices and best inbound Jaccard."""
    pa,nr=a.shape
    best=np.full(a.shape,-1.,np.float32)
    incoming=best.copy()
    dr=np.full(a.shape,-1,np.int16)
    dp=np.zeros(a.shape,np.int8)
    neighbors=np.zeros(a.shape,np.int8)
    counts=0
    all_links=[]
    src=np.where(valid_a,a,0)
    dst=np.where(valid_b,b,0)
    for angular in (0,-1,1):
        rolled=np.roll(dst,-angular,axis=0)
        good_b=np.roll(valid_b,-angular,axis=0)
        for radial in range(min(steps,nr-1)+1):
            stop=nr-radial
            target=np.zeros_like(src)
            target[:,:stop]=rolled[:,radial:]
            ok=np.zeros_like(valid_a)
            ok[:,:stop]=valid_a[:,:stop]&good_b[:,radial:]
            pair=ok&(src>0)&(target>0)
            if not pair.any():
                continue
            counts+=int(pair.sum())
            small=np.minimum(src,target)
            big=np.maximum(src,target)
            # Retain original memberships; scale-free fuzzy overlap is computed
            # only on mutually observable neighborhood cells.
            totals=box(np.stack((np.where(ok,small,0),np.where(ok,big,0),pair.astype(np.float32))),width)
            minima,maxima,n=totals
            # At least two independent positive endpoint pairs are required.
            measured=pair&(maxima>0)&(n>=1.5)
            value=np.divide(minima,maxima,out=np.zeros_like(minima),where=maxima>0).clip(0,1)
            take=measured&(value>best)
            best[take]=value[take]
            dp[take]=angular
            dr[take]=radial
            neighbors[take]=np.rint(n[take]).astype(np.int8)
            slice_target=np.where(measured[:,:stop],value[:,:stop],-1)
            np.maximum(incoming[:,radial:],np.roll(slice_target,angular,axis=0),out=incoming[:,radial:])
            if retain_all:
                x,y=np.nonzero(measured)
                all_links.append((x,y,(x+angular)%pa,y+radial,value[x,y]))
    active=dr>=0
    count=np.zeros(a.shape,np.float32)
    weighted=count.copy()
    total=box(np.stack((active.astype(np.float32),np.where(active,src,0))),width)
    moves=np.unique(np.column_stack((dp[active],dr[active])),axis=0)
    for angular,radial in moves:
        same=active&(dp==angular)&(dr==radial)
        vote=box(np.stack((same.astype(np.float32),np.where(same,src,0))),width)
        count[same]=vote[0,same]
        weighted[same]=np.divide(vote[1,same],total[1,same],out=np.zeros(same.sum(),np.float32),where=total[1,same]>0)
    fraction=np.divide(count,total[0],out=np.zeros_like(count),where=total[0]>0).clip(0,1)
    return (best,incoming,dp,dr,neighbors,np.rint(count).astype(np.int8),
            fraction,weighted.clip(0,1),counts,all_links)


@njit(cache=True)
def root(parent,i):
    while parent[i]!=i:
        parent[i]=parent[parent[i]]
        i=parent[i]
    return i


@njit(cache=True)
def join(parent,size,i,j):
    i,j=root(parent,i),root(parent,j)
    if i==j:
        return
    if size[i]<size[j]:
        i,j=j,i
    parent[j]=i
    size[i]+=size[j]


@njit(cache=True)
def lattice_labels(index, mu, p, dp, dr, motion, segments, steps, threshold, method, extra):
    """Thresholded components using implicit spatial and streamed temporal edges."""
    nt,na,nr=index.shape
    n=index.max()+1
    parent=np.arange(n,dtype=np.int32)
    size=np.ones(n,dtype=np.int32)
    edges=0
    for t in range(nt):
        for a in range(na):
            for r in range(nr):
                i=index[t,a,r]
                if i<0:
                    continue
                x=mu[t,a,r]
                for h,d in ((0,1),(1,-1),(1,0),(1,1)):
                    b=(a+h)%na
                    s=r+d
                    if 0<=s<nr:
                        j=index[t,b,s]
                        if j>=0:
                            w=min(x,mu[t,b,s])
                            if method!=0:
                                y,z=p[t,a,r],p[t,b,s]
                                sim=min(y,z)/max(y,z)
                                w=sim if method in (1,3) else min(w,sim)
                            if w>0 and w>=threshold:
                                join(parent,size,i,j)
                                edges+=1
                if t+1>=nt or segments[t]<0 or segments[t+1]!=segments[t]:
                    continue
                if method==0:
                    for h in (-1,0,1):
                        b=(a+h)%na
                        for d in range(min(1,steps[t+1])+1):
                            s=r+d
                            if s<nr and index[t+1,b,s]>=0:
                                w=min(x,mu[t+1,b,s])
                                if w>0 and w>=threshold:
                                    join(parent,size,i,index[t+1,b,s])
                                    edges+=1
                elif dr[t,a,r]>=0:
                    b=(a+dp[t,a,r])%na
                    s=r+dr[t,a,r]
                    j=index[t+1,b,s]
                    if j>=0:
                        w=motion[t,a,r]
                        if method==2:
                            w=min(w,x,mu[t+1,b,s])
                        if w>0 and w>=threshold:
                            join(parent,size,i,j)
                            edges+=1
    for row in extra:
        t,a,r,b,s,w=row
        t,a,r,b,s=int(t),int(a),int(r),int(b),int(s)
        i,j=index[t,a,r],index[t+1,b,s]
        if i>=0 and j>=0:
            if method==2:
                w=min(w,mu[t,a,r],mu[t+1,b,s])
            if w>0 and w>=threshold:
                join(parent,size,i,j)
                edges+=1
    for i in range(n):
        parent[i]=root(parent,i)
    return parent,edges
