"""Sparse max-min connectivity and competitive memberships."""
import heapq

import numpy as np


def maximum_forest(count, edges, weights):
    """Kruskal merge order, with strictly positive measured affinities only."""
    parent = np.arange(count)
    size = np.ones(count, int)

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    ids = np.flatnonzero(np.isfinite(weights) & (weights > 0))
    ids = ids[np.argsort(-weights[ids], kind="stable")]
    rows = []
    for k in ids:
        a,b = map(root, edges[k,:2])
        if a == b:
            continue
        if size[a] < size[b]:
            a,b = b,a
        rows.append((int(k),a,b,int(size[a]),int(size[b])))
        parent[b]=a
        size[a]+=size[b]
    return np.asarray(rows,dtype=np.int32).reshape(-1,5)


def adjacency(count, edges, weights):
    neighbors = [[] for _ in range(count)]
    for (i,j),w in zip(edges[:,:2], weights):
        if np.isfinite(w) and w>0:
            neighbors[i].append((j,w))
            neighbors[j].append((i,w))
    return neighbors


def widest(neighbors, seeds):
    best=np.zeros(len(neighbors),np.float32)
    queue=[]
    for i in seeds:
        best[i]=1
        heapq.heappush(queue,(-1.,int(i)))
    while queue:
        cost,i=heapq.heappop(queue)
        if -cost<best[i]:
            continue
        for j,w in neighbors[i]:
            proposal=min(-cost,float(w))
            if proposal>best[j]:
                best[j]=proposal
                heapq.heappush(queue,(-proposal,int(j)))
    return best


def competitive(neighbors, seed_groups):
    top=np.zeros(len(neighbors),np.float32)
    second=top.copy()
    winner=np.zeros(len(neighbors),np.int32)
    for k,vertices in enumerate(seed_groups,1):
        values=widest(neighbors,vertices)
        better=values>top
        second=np.where(better,top,np.maximum(second,values))
        top=np.where(better,values,top)
        winner[better]=k
    return winner,top,second


def support_weights(graph, p, timing, segment, temporal, jaccard, consensus, intersection, radial_pass):
    """Separate categories; missing values stay NaN, zero means measured no support."""
    edges=graph.links
    n=len(edges)
    sp=np.flatnonzero(edges[:,3]==0)
    ti=np.flatnonzero(edges[:,3]==1)
    rd=np.flatnonzero(edges[:,3]==2)
    assert np.array_equal(edges[ti],temporal)
    values=p[tuple(graph.coords.T)]
    a,b=edges[sp,:2].T
    s1=np.minimum(values[a],values[b])/np.maximum(values[a],values[b])
    incoming=np.full(len(values),np.nan,np.float32)
    potential=np.full(len(values),False)
    potential[temporal[np.isfinite(consensus),1]]=True
    finite=np.isfinite(consensus)
    scores=np.zeros(len(values),np.float32)
    np.maximum.at(scores,temporal[finite,1],consensus[finite])
    incoming[potential]=scores[potential]
    s2=np.minimum(incoming[a],incoming[b])

    u,v=graph.coords[edges[rd,:2].T]
    nt,na,nr=graph.index.shape
    # Count repeat coexistence at the same or neighboring PAs, allowing radial
    # changes via incoming admissible links between identity endpoints.
    src=edges[rd,0]
    dst=edges[rd,1]
    radial_at={}
    for j,(t,pa,r) in enumerate(u):
        radial_at.setdefault((int(t),int(pa)),[]).append((int(r),int(v[j,2])))
    r_pa=np.empty(len(rd),np.float32)
    r_time=np.empty(len(rd),np.float32)
    r_motion=np.minimum(incoming[src],incoming[dst])
    for i,(t,pa,r) in enumerate(u):
        r_end=v[i,2]
        adjacent=[(pa-1)%na,(pa+1)%na]
        adjacent=[k for k in adjacent if (graph.index[t,k]>=0).any()]
        hits=sum(any(abs(x-r)<=1 and abs(y-r_end)<=1 for x,y in radial_at.get((int(t),k),()))
                 for k in adjacent)
        r_pa[i]=hits/len(adjacent) if adjacent else np.nan
        available=[int(t)-1]
        if timing=="retrospective":
            available.append(int(t)+1)
        available=[j for j in available if 0<=j<nt and segment[j]==segment[t] and (graph.index[j,pa]>=0).any()]
        hits=0
        for j in available:
            # Affinity measures coexistence of two similarly separated branches.
            hits+=any(abs((y-x)-(r_end-r))<=2 for x,y in radial_at.get((j,int(pa)),()))
        r_time[i]=hits/len(available) if available else np.nan
    # R1 measures normalized PA/time support; R2 additionally requires the
    # D12 coherent identity flag and measured motion at both endpoints.
    r1=np.fmin(r_pa,r_time)
    r2=np.where(radial_pass,np.minimum(r1,r_motion),0.)
    temporal_weights={
        "Jraw":jaccard, "J2":np.where(np.isfinite(jaccard),np.where(intersection>=2,jaccard,0),np.nan),
        "C":consensus, "Min":np.minimum(jaccard,consensus),
    }
    parameters={
        "F1raw_S0_R0":("Jraw","S0","R0"), "F1_S0_R0":("J2","S0","R0"),
        "F2_S0_R0":("C","S0","R0"), "F3_S0_R0":("Min","S0","R0"),
        "F1_S1_R0":("J2","S1","R0"), "F1_S2_R0":("J2","S2","R0"),
        "F1_S1_R1":("J2","S1","R1"), "F1_S1_R2":("J2","S1","R2"),
        "F3_S1_R2":("Min","S1","R2"),
    }
    maps={}
    for name,(time,space,radial) in parameters.items():
        w=np.full(n,np.nan,np.float32)
        w[ti]=temporal_weights[time]
        w[sp]=1 if space=="S0" else s1 if space=="S1" else s2
        w[rd]=0 if radial=="R0" else r1 if radial=="R1" else r2
        maps[name]=w
    return maps,dict(radial_pa=r_pa,radial_repeat=r_time,radial_motion=r_motion,
                     spatial_motion=s2,spatial_ratio=s1)
