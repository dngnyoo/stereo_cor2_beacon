"""Sparse direct connectivity on the PA–radius–time lattice."""
from dataclasses import dataclass

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components


@dataclass
class Graph:
    index: np.ndarray
    coords: np.ndarray
    links: np.ndarray  # rows: source node, target node, available frame, kind
    temporal_candidates: int
    q_tested: int
    q_agree: int


def graph(mask, evidence, segments, steps, mode, pa_motion, identity_links=(), q_steps=None):
    coords = np.column_stack(np.nonzero(mask)).astype(np.int32)
    index = np.full(mask.shape, -1, np.int32)
    index[mask] = np.arange(len(coords), dtype=np.int32)
    links = []
    tests = agrees = attempted = 0
    nr = mask.shape[-1]

    def connect(i, j, dp, dr, kind):
        nonlocal tests, agrees, attempted
        a, b = index[i], np.roll(index[j], -dp, axis=0)
        if dr >= 0:
            left, right = a[:, :nr-dr], b[:, dr:]
        else:
            left, right = a[:, -dr:], b[:, :nr+dr]
        enabled = (left >= 0) & (right >= 0)
        u, v = left[enabled], right[enabled]
        if kind == 1:
            attempted += len(u)
            if q_steps is not None and q_steps[i] is not None:
                k = coords[u]
                expected = q_steps[i][k[:,1],k[:,2]]
                tested = np.isfinite(expected)
                tests += int(tested.sum())
                agrees += int(np.count_nonzero(tested & (abs(expected-dr) <= .5)))
        if len(u):
            links.append(np.column_stack((u, v, np.full(len(u),j,np.int32), np.full(len(u),kind,np.int32))))

    spatial = ((0,1), (1,0)) if mode == "6" else ((0,1),(1,-1),(1,0),(1,1))
    for t in range(len(mask)):
        for dp, dr in spatial:
            connect(t,t,dp,dr,0)
        if t == 0 or segments[t]<0 or segments[t]!=segments[t-1]:
            continue
        if mode == "6":
            offsets = ((0,0),)
        elif mode == "26":
            offsets = ((dp,dr) for dp in (-1,0,1) for dr in (-1,0,1))
        else:
            angles = (-1,0,1) if pa_motion else (0,)
            offsets = ((dp,dr) for dp in angles for dr in range(min(nr-1,int(steps[t]))+1))
        for dp,dr in offsets:
            connect(t-1,t,dp,dr,1)
    identity = []
    for t,pa,a,b in identity_links:
        aa,bb = index[t,pa,[a,b]]
        if aa >= 0 and bb >= 0:
            identity.append((aa,bb,t,2))
    if identity:
        links.append(np.array(identity,dtype=np.int32))
    return Graph(index,coords,np.concatenate(links) if links else np.empty((0,4),np.int32),attempted,tests,agrees)


def radial_pair_links(paths, support, segment):
    """Same-PA R1 centers concurrent for two frames, with distinct radial runs."""
    by_pa = {}
    for _,pa,f,b in paths:
        by_pa.setdefault(pa,[]).append((f,b))
    out = set()
    for pa, tracks in by_pa.items():
        for i,(f,b) in enumerate(tracks):
            for g,c in tracks[i+1:]:
                start, stop = max(f[0],g[0]), min(f[-1],g[-1])
                for t in range(start+1,stop+1):
                    if segment[t]!=segment[t-1]:
                        continue
                    a,z = sorted((b[t-f[0]],c[t-g[0]]))
                    prev = b[t-1-f[0]] != c[t-1-g[0]]
                    if prev and a<z and not support[t,pa,a:z+1].all():
                        out.add((t,pa,int(a),int(z)))
    return sorted(out)


def strengths(g, evidence):
    values = evidence[tuple(g.coords.T)]
    a,b = g.links[:,:2].T
    return np.minimum(values[a],values[b])/np.maximum(values[a],values[b])


def connected(g, links):
    a,b = links[:,:2].T
    n = len(g.coords)
    adj = coo_matrix((np.ones(len(a),bool),(a,b)),shape=(n,n)).tocsr()
    count, labels = connected_components(adj,directed=False)
    return count, labels+1


def causal(g, links):
    """Publish one label per voxel as of its frame, with immutable past labels."""
    n = len(g.coords)
    parent = np.arange(n,dtype=np.int32)
    published = np.zeros(n,np.int32)
    times = g.coords[:,0]
    joins = []
    order = np.argsort(links[:,2],kind="stable")
    sorted_links = links[order]
    right = np.searchsorted(sorted_links[:,2],np.arange(g.index.shape[0]+1))
    vertices = np.searchsorted(times,np.arange(g.index.shape[0]+1))

    def root(node):
        while parent[node]!=node:
            parent[node]=parent[parent[node]]
            node=parent[node]
        return int(node)

    for t in range(g.index.shape[0]):
        for i,j,_,kind in sorted_links[right[t]:right[t+1]]:
            a,b=sorted((root(i),root(j)))
            if a!=b:
                parent[b]=a
                if times[b]<t:
                    joins.append((t,a+1,b+1,int(kind)))
        p,q=vertices[t:t+2]
        for i in range(p,q):
            published[i]=root(i)+1
    return published,joins


def scatter(g, labels):
    field = np.zeros(g.index.shape,np.int32)
    field[g.index >= 0] = labels
    return field


def extend_extent(core, basin):
    """Extend only within a positive contiguous basin run with one core ID."""
    field=core.copy()
    conflicts=[]
    for t,pa in np.argwhere(basin.any(axis=2)):
        ids=np.flatnonzero(basin[t,pa])
        for run in np.split(ids,np.flatnonzero(np.diff(ids)>1)+1):
            active=np.unique(core[t,pa,run])
            active=active[active>0]
            if len(active)==1:
                field[t,pa,run]=active[0]
            elif len(active)>1:
                conflicts.append((int(t),int(pa),int(run[0]),int(run[-1]),active.tolist(),
                                  int(np.count_nonzero(core[t,pa,run]==0))))
    return field,conflicts
def bridges_and_articulation(count, links):
    """Iterative low-link traversal of the undirected graph."""
    neighbors = [[] for _ in range(count)]
    for i, j in links:
        neighbors[i].append(j)
        neighbors[j].append(i)
    entered = [-1]*count
    low, parent, children = [0]*count, [-1]*count, [0]*count
    tick, bridges, points = 0, set(), set()
    for root in range(count):
        if entered[root] >= 0:
            continue
        entered[root] = low[root] = tick
        tick += 1
        stack = [(root, iter(neighbors[root]))]
        while stack:
            i, it = stack[-1]
            j = next(it, None)
            if j is None:
                stack.pop()
                src = parent[i]
                if src < 0:
                    if children[i] > 1:
                        points.add(i)
                else:
                    low[src] = min(low[src], low[i])
                    if low[i] > entered[src]:
                        bridges.add(tuple(sorted((src,i))))
                    if parent[src] >= 0 and low[i] >= entered[src]:
                        points.add(src)
            elif entered[j] < 0:
                parent[j] = i
                children[i] += 1
                entered[j] = low[j] = tick
                tick += 1
                stack.append((j, iter(neighbors[j])))
            elif j != parent[i]:
                low[i] = min(low[i], entered[j])
    return bridges, points
