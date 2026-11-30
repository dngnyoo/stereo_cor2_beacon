"""Reconstruct exact thresholded D14 paths from archived top-1 transitions."""
import numpy as np
from numba import njit


@njit(cache=True)
def find_path(p,mu,valid,forward,weights,revptr,reverse,start,goal,method,threshold):
    nt,na,nr=p.shape
    size=p.size
    plane=na*nr
    parent=np.full(size,-1,np.int32)
    strength=np.zeros(size,np.float32)
    kind=np.zeros(size,np.int8)
    queue=np.empty(size,np.int32)
    tail=len(start)
    queue[:tail]=start
    for i in start:
        parent[i]=i
    front=0
    while front<tail:
        i=queue[front]
        front+=1
        if goal[i]:
            return i,parent,strength,kind
        t=i//plane
        pa=(i//nr)%na
        r=i%nr
        for dp in (-1,0,1):
            a=(pa+dp)%na
            for dr in (-1,0,1):
                b=r+dr
                if (dp==0 and dr==0) or b<0 or b>=nr or not valid[t,a,b]:
                    continue
                j=t*plane+a*nr+b
                if parent[j]>=0:
                    continue
                u,v=p[t,pa,r],p[t,a,b]
                w=min(u,v)/max(u,v)
                if method==2:
                    w=min(w,mu[t,pa,r],mu[t,a,b])
                if w>=threshold:
                    queue[tail]=j
                    tail+=1
                    parent[j]=i
                    strength[j]=w
        j=forward[i]
        if j>=0 and parent[j]<0:
            queue[tail]=j
            tail+=1
            parent[j]=i
            strength[j]=weights[i]
            kind[j]=1
        for ix in range(revptr[i],revptr[i+1]):
            j=reverse[ix]
            if parent[j]<0:
                queue[tail]=j
                tail+=1
                parent[j]=i
                strength[j]=weights[j]
                kind[j]=1
    return -1,parent,strength,kind


def recover(p,mu,active,dp,dr,jaccard,seg,source,target,mode):
    nt,pa,nr=p.shape
    forward=np.full(p.size,-1,np.int32)
    w=np.zeros(p.size,np.float32)
    for t in range(1,nt):
        if seg[t]<0 or seg[t]!=seg[t-1]:
            continue
        a,r=np.nonzero(dr[t]>=0)
        b=(a+dp[t,a,r])%pa
        rb=r+dr[t,a,r]
        weight=jaccard[t,a,r]
        if mode==2:
            weight=np.minimum(weight,np.minimum(mu[t-1,a,r],mu[t,b,rb]))
        good=(weight>=.5)&active[t-1,a,r]&active[t,b,rb]
        i=(t-1)*pa*nr+a[good]*nr+r[good]
        j=t*pa*nr+b[good]*nr+rb[good]
        forward[i]=j
        w[i]=weight[good]
    old=np.flatnonzero(forward>=0)
    sort=np.argsort(forward[old],kind="stable")
    reverse=old[sort].astype(np.int32)
    counts=np.bincount(forward[old],minlength=p.size)
    ptr=np.r_[0,np.cumsum(counts)]
    tail,parent,strength,kind=find_path(p,mu,active,forward,w,ptr,reverse,
                                 np.flatnonzero(source).astype(np.int32),target.ravel(),mode,.5)
    if tail<0:
        return []
    rows=[]
    while tail!=parent[tail]:
        rows.append((tail,int(kind[tail]),float(strength[tail])))
        tail=int(parent[tail])
    rows.append((tail,-1,np.nan))
    return [(np.unravel_index(i,p.shape),k,w) for i,k,w in reversed(rows)]
