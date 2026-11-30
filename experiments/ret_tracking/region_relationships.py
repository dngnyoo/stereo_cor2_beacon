"""Whole-region descriptors without filling occupied angular or radial gaps."""
from itertools import combinations

import numpy as np


def overlap(a,b):
    both=np.count_nonzero(a&b)
    union=np.count_nonzero(a|b)
    smallest=min(a.sum(),b.sum())
    return (both/union if union else np.nan,both/smallest if smallest else np.nan)


def circular_gap(a,b):
    """Shortest empty PA arc between two occupied sets, or empty for overlap."""
    x,y=np.flatnonzero(a),np.flatnonzero(b)
    if not len(x) or not len(y):
        return None
    n=len(a)
    d=(y[None,:]-x[:,None])%n
    q=min(int(d.min()),int((n-d).min()))
    if q==0:
        return np.empty(0,int)
    i,j=np.argwhere(d==q)[0] if (d==q).any() else np.argwhere(n-d==q)[0]
    start=x[i] if d[i,j]==q else y[j]
    return (start+np.arange(1,q))%n


def radial_quantiles(values,indices,r):
    cumulative=np.cumsum(values,dtype=float)
    return r[indices[np.searchsorted(cumulative,cumulative[-1]*np.array([.1,.5,.9]))]]


def valley(p,valid,mask,scale):
    value=p[valid&mask]
    return dict(gap_n=len(value),gap_min=value.min() if len(value) else np.nan,
                gap_median=np.median(value) if len(value) else np.nan,
                gap_ratio=np.median(value)/scale if len(value) and scale>0 else np.nan)


def frame_descriptors(a,b,p,valid,r):
    xa,xb=a.any(axis=1),b.any(axis=1)
    j,o=overlap(xa,xb)
    aa,bb=np.where(a,p,0).sum(axis=1),np.where(b,p,0).sum(axis=1)
    den=np.maximum(aa,bb).sum()
    small=min(aa.sum(),bb.sum())
    inter=np.minimum(aa,bb).sum()
    gap=circular_gap(xa,xb)
    row=dict(angular_jaccard=j,angular_overlap=o,weighted_jaccard=inter/den if den>0 else np.nan,
             weighted_overlap=inter/small if small>0 else np.nan,
             angular_gap_bins=len(gap) if gap is not None and not (xa&xb).any() else np.nan,
             angular_distance_bins=len(gap)+1 if gap is not None and not (xa&xb).any() else 0 if (xa&xb).any() else np.nan)
    angular=np.zeros_like(a)
    combined=np.zeros_like(a)
    if gap is not None and len(gap):
        ra=np.flatnonzero(a.any(axis=0)); rb=np.flatnonzero(b.any(axis=0))
        angular[gap,max(ra[0],rb[0]):min(ra[-1],rb[-1])+1]=True
        combined[gap,min(ra[0],rb[0]):max(ra[-1],rb[-1])+1]=True
    scale=min(np.median(p[a]) if a.any() else 0,np.median(p[b]) if b.any() else 0)
    row.update({"angular_"+k:v for k,v in valley(p,valid,angular,scale).items()})
    row.update({"combined_"+k:v for k,v in valley(p,valid,combined,scale).items()})
    radial=[]
    for pa in np.flatnonzero(xa&xb):
        ia,ib=np.flatnonzero(a[pa]),np.flatnonzero(b[pa])
        qa,qb=radial_quantiles(p[pa,ia],ia,r),radial_quantiles(p[pa,ib],ib,r)
        direction=1 if ia[0]>ib[-1] else -1 if ib[0]>ia[-1] else 0
        gap_mask=np.zeros_like(a[pa])
        if direction:
            left,right=(ia,ib) if direction<0 else (ib,ia)
            gap_mask[left[-1]+1:right[0]]=True
        jj,_=overlap(a[pa],b[pa])
        radial.append(dict(pa=pa,a_min=r[ia[0]],a_max=r[ia[-1]],b_min=r[ib[0]],b_max=r[ib[-1]],
            a_p10=qa[0],a_p50=qa[1],a_p90=qa[2],b_p10=qb[0],b_p50=qb[1],b_p90=qb[2],
            radial_order=direction,median_radial_offset=qa[1]-qb[1],radial_jaccard=jj,
            a_fov=ia[-1]==np.flatnonzero(valid[pa])[-1],b_fov=ib[-1]==np.flatnonzero(valid[pa])[-1],
            **valley(p[pa],valid[pa],gap_mask,min(np.median(p[pa,ia]),np.median(p[pa,ib])))))
    return row,radial


def hypotheses(high,low,frames,minimum_voxels=2):
    """Sibling splits and competing low-level components; labels are observations."""
    labels={int(k):np.flatnonzero(high==k) for k in np.unique(high)}
    parent={}
    for k,idx in labels.items():
        if len(idx)<minimum_voxels:
            continue
        p=np.unique(low[idx])
        if len(p)!=1:
            raise ValueError("Hierarchy is not nested")
        parent[k]=int(p[0])
    for a,b in combinations(parent,2):
        fa,fb=frames[labels[a]],frames[labels[b]]
        if parent[a]==parent[b] or not (fa.max()+1<fb.min() or fb.max()+1<fa.min()):
            yield a,b,parent[a],parent[b]


def endpoint_counts(links,coords):
    return dict(edges=len(links),unique_left=len(np.unique(links[:,0])),unique_right=len(np.unique(links[:,1])),
                distinct_pa=len(np.unique(coords[links[:,:2],1])),
                transitions=len(np.unique(links[links[:,3]==1,2])))


def group_conflicts(merge,split):
    """Audit connected merge proposals for incompatible pairs; never publish unions."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    nodes=sorted({i for edge in merge for i in edge})
    if not nodes:
        return []
    loc={k:i for i,k in enumerate(nodes)}
    xy=np.array([[loc[a],loc[b]] for a,b in merge]).T
    adj=coo_matrix((np.ones(xy.shape[1]),xy),shape=(len(nodes),len(nodes)))
    n,ids=connected_components(adj.tocsr(),directed=False)
    contrary=set(tuple(sorted(e)) for e in split)
    return [(members, [e for e in combinations(members,2) if e in contrary])
            for k in range(n) for members in [[i for i,j in zip(nodes,ids) if j==k]]]


def merge_tree(n,forest,weights):
    """Transform Kruskal merges into a tree for exact pair bottleneck queries."""
    ptr=np.full(2*n,-1,int)
    affinity=np.zeros(2*n,float)
    top=np.arange(n)
    for j,(edge,a,b,_,_) in enumerate(forest,n):
        ptr[top[a]]=ptr[top[b]]=j
        top[a]=j
        affinity[j]=weights[edge]
    return ptr,affinity


def bottleneck(tree,i,j):
    ptr,affinity=tree
    if i==j:
        return 1.
    # Leaf IDs precede internal merges. Ascend the earlier merge each time.
    while i!=j and i>=0 and j>=0:
        if i<j:
            i=ptr[i]
        else:
            j=ptr[j]
    return affinity[i] if i>=0 and i==j else 0.
