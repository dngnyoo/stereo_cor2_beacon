"""Local, validity-aware selection of sparse RET temporal edges."""
import numpy as np


def shift_stats(a, b, valid_a, valid_b, evidence_a, evidence_b, src, dst, width):
    """Compare equal offsets in the two frames, with circular PA."""
    result = np.zeros((len(src), 7), np.float64)
    npa, nr = a.shape
    for u in range(-(width//2), width//2+1):
        pa, pb = (src[:,0]+u)%npa, (dst[:,0]+u)%npa
        for v in range(-(width//2), width//2+1):
            x, y = src[:,1]+v, dst[:,1]+v
            inside = (x>=0)&(x<nr)&(y>=0)&(y<nr)
            x, y = x.clip(0,nr-1), y.clip(0,nr-1)
            good = inside & valid_a[pa,x] & valid_b[pb,y]
            left, right = a[pa,x]&good, b[pb,y]&good
            p = np.where(good,evidence_a[pa,x],0)
            q = np.where(good,evidence_b[pb,y],0)
            result += np.column_stack((good,left,right,left&right,p*q,p*p,q*q))
    return result


def ratio(n, d):
    return np.divide(n,d,out=np.full(np.shape(n),np.nan),where=d>0)


def preference(links, scores, n, k, side):
    """Ranks by descending score and deterministic endpoint order."""
    if not len(links):
        return np.zeros(0,bool)
    order = np.lexsort((links[:,1-side],-np.nan_to_num(scores,nan=-np.inf),links[:,side]))
    group = links[order,side]
    starts = np.maximum.accumulate(np.where(np.r_[True,np.diff(group)!=0][:len(group)],np.arange(len(group)),0))
    rank = np.empty(len(links),int)
    rank[order] = np.arange(len(group))-starts
    return (rank<k)&np.isfinite(scores)


def local_expected(g, temporal, paths, q):
    src,dst = g.coords[temporal[:,0]],g.coords[temporal[:,1]]
    change = dst[:,2]-src[:,2]
    est_r1 = np.full(len(src),np.nan)
    est_q = np.full(len(src),np.nan)
    by_frame = {}
    for _,pa,f,b in paths:
        for i in range(1,len(f)):
            by_frame.setdefault((f[i],pa),[]).append((b[i-1],b[i]-b[i-1]))
    for i in np.unique(dst[:,0]):
        selection = np.flatnonzero(dst[:,0]==i)
        one = src[selection]
        if q is not None and q[i-1] is not None:
            est_q[selection] = q[i-1][one[:,1],one[:,2]]
        for pa in np.unique(one[:,1]):
            take = selection[one[:,1]==pa]
            choices = by_frame.get((i,pa),())
            if not choices:
                continue
            centers,movement = np.asarray(sorted(choices)).T
            separation = abs(src[take,2,None]-centers)
            nearest = separation.argmin(axis=1)
            good = separation.min(axis=1)<=1
            est_r1[take[good]] = movement[nearest[good]]
    return change,est_r1,est_q


def measure(g, temporal, support, valid, p, width):
    result = np.zeros((len(temporal),7))
    for i in np.unique(temporal[:,2]):
        ids = np.flatnonzero(temporal[:,2]==i)
        a,b = g.coords[temporal[ids,:2].T]
        result[ids] = shift_stats(support[i-1],support[i],valid[i-1],valid[i],p[i-1],p[i],
                                  a[:,1:],b[:,1:],width)
    valid_count,left,right,inter,dot,aa,bb = result.T
    return dict(valid=valid_count,source_support=left,dest_support=right,intersection=inter,
                union=left+right-inter,jaccard=ratio(inter,left+right-inter),
                source_coverage=ratio(inter,left),dest_coverage=ratio(inter,right),
                cosine=ratio(dot,np.sqrt(aa*bb)))


def consensus(g, links, preferred, width=5):
    """Count independent preferred translations in the source neighborhood."""
    a,b = g.coords[links[:,:2].T]
    npa,nr = g.index.shape[1:]
    move = b[:,1]-a[:,1]
    dp = (move+1)%npa-1
    dr = b[:,2]-a[:,2]
    known_dp = np.full(len(g.coords),999)
    known_dr = np.full(len(g.coords),999)
    known_dp[links[preferred,0]]=dp[preferred]
    known_dr[links[preferred,0]]=dr[preferred]
    available=np.zeros(len(links),int)
    agree=np.zeros(len(links),int)
    error=np.zeros(len(links),int)
    angular=np.zeros(len(links),int)
    for u in range(-(width//2),width//2+1):
        column=np.zeros(len(links),bool)
        for v in range(-(width//2),width//2+1):
            r=a[:,2]+v
            ids=g.index[a[:,0],(a[:,1]+u)%npa,r.clip(0,nr-1)]
            existed=(r>=0)&(r<nr)&(ids>=0)
            # Include without preference in the available denominator.
            available+=existed
            known=existed&(known_dr[ids]!=999)
            match=known&(known_dp[ids]==dp)&(known_dr[ids]==dr)
            agree+=match
            error+=known*abs(known_dr[ids]-dr)
            column |= match
        angular+=column
    return agree,ratio(agree,available),available,error,angular


def boundary_support(g, spatial, links, accepted):
    """Group local votes by the within-frame spatial components they contact."""
    from experiments.ret_tracking.region_connectivity import connected
    _,tile=connected(g,spatial)
    yes=np.zeros(len(links),bool)
    count_only=np.zeros(len(links),bool)
    rows=[]
    a,b=links[:,:2].T
    dtype=np.dtype([("frame", "i4"),("left","i4"),("right","i4")])
    keys=np.array(list(zip(links[:,2],tile[a],tile[b])),dtype=dtype)
    order=np.argsort(keys,kind="stable")
    starts=np.flatnonzero(keys[order][1:]!=keys[order][:-1])+1
    for ids in np.split(order,starts):
        if not len(ids) or not accepted[ids].any():
            continue
        selected=ids[accepted[ids]]
        ua,ub=np.unique(a[selected]),np.unique(b[selected])
        count_a,count_b=len(np.unique(a[ids])),len(np.unique(b[ids]))
        frac_a,frac_b=len(ua)/count_a,len(ub)/count_b
        pa_a=np.unique(g.coords[ua,1])
        pa_b=np.unique(g.coords[ub,1])
        passes=min(len(ua),len(ub))>=3
        coherent=passes and min(frac_a,frac_b)>=.25 and min(len(pa_a),len(pa_b))>=2
        yes[selected]=coherent
        count_only[selected]=passes
        rows.append(dict(frame=int(links[ids[0],2]),source_tile=int(tile[a[ids[0]]]),dest_tile=int(tile[b[ids[0]]]),
                         unique_source=len(ua),unique_destination=len(ub),candidate_source=count_a,candidate_destination=count_b,
                         source_fraction=frac_a,dest_fraction=frac_b,source_pa=len(pa_a),destination_pa=len(pa_b),
                         supporting_transitions=1,raw_edges=len(selected),counts_pass=passes,coverage_pass=coherent))
    return yes,count_only,rows


def identity_support(g, identity, coherent):
    """Require two branches in a neighboring PA with local predecessor support."""
    a,b=g.coords[identity[:,:2].T]
    continuations=set(coherent[:,1])
    points={(int(t),int(pa),int(x),int(y)): (u in continuations and v in continuations)
            for (t,pa,x),y,(u,v,_,_) in zip(a,b[:,2],identity)}
    npa=g.index.shape[1]
    return np.array([any(points.get((t,(pa+k)%npa,x+dx,y+dy),False)
                         for k in (-1,1) for dx in (-1,0,1) for dy in (-1,0,1))
                     for (t,pa,x),y in zip(a,b[:,2])],dtype=bool)


def choices(g,p,valid,support,paths,q):
    temporal = g.links[g.links[:,3]==1]
    spatial = g.links[g.links[:,3]==0]
    dr,r1,qest = local_expected(g,temporal,paths,q)
    stats={}
    for w in (3,5,7):
        stats[w]=measure(g,temporal,support,valid,p,w)
    selected={}
    for name, estimate in (("R1",r1),("Q",qest)):
        scores=np.where(abs(dr-estimate)<=1,-abs(dr-estimate),np.nan)
        for k in (1,3):
            selected[f"L1_{name}{k}"]=preference(temporal,scores,len(g.coords),k,0)
    main=stats[5]
    score=np.where(main["intersection"]>=2,main["jaccard"],np.nan)
    f1,f3,b1,b3=(preference(temporal,score,len(g.coords),k,side) for side,k in ((0,1),(0,3),(1,1),(1,3)))
    selected.update(L1_local1=f1,L1_local3=f3,L2_mutual1=f1&b1,L2_mutual3=f3&b3)
    # Offset-based reciprocal evidence from nearby (not identical) predecessors.
    agree, frac, available, error, angular=consensus(g,temporal,f1)
    selected["L2_neighbor"]=f3&(b3|((agree>=3)&(angular>=2)))
    for width,st in stats.items():
        binary = np.where((st["intersection"]>=2)&(st["jaccard"]>=.25),st["jaccard"],np.nan)
        selected[f"L3A_{width}"]=preference(temporal,binary,len(g.coords),3,0)
    appearance = np.where((main["intersection"]>=2)&(main["cosine"]>=.8),main["cosine"],np.nan)
    selected["L3B_5"]=preference(temporal,appearance,len(g.coords),3,0)
    selected["L3C_3"]=f3&(agree>=3)&(frac>=1/3)
    selected["L3C_5"]=f3&(agree>=5)&(frac>=.5)
    selected["L3_joint"]=selected["L3A_5"]&selected["L3B_5"]&selected["L3C_3"]
    cover,counts,connections=boundary_support(g,spatial,temporal,selected["L3_joint"])
    selected["L4_count"]=counts
    selected["L4_coverage"]=cover
    return temporal,selected,stats,dict(dr=dr,r1=r1,q=qest,agree=agree,fraction=frac,available=available,
                                        disagreement_sum=error,pa_support=angular),connections


def evaluate(p,valid,support,paths,segment,steps,timing,q=None,detail=None):
    """Run common candidate graph with incremental graph edge selections."""
    from experiments.ret_tracking.region_connectivity import (
        causal, connected, extend_extent, graph, radial_pair_links, scatter)
    identity = radial_pair_links(paths,support["A"],segment)
    g=graph(support["A"],p,segment,steps,"out",True,identity,q)
    temporal,selected,stats,motion,boundaries=choices(g,p,valid,support["A"],paths,q)
    spatial=g.links[g.links[:,3]==0]
    radial=g.links[g.links[:,3]==2]
    selected["L0_C1"]=selected["L0_C2"]=np.ones(len(temporal),bool)
    for name in ("L3_original_identity","L3_coherent_identity"):
        selected[name]=selected["L3_joint"]
    coherent=identity_support(g,radial,temporal[selected["L3A_5"]])
    results,summaries,merges,conflicts={},[],[],[]
    for name, accepted in selected.items():
        use_radial=(radial if name in ("L0_C2","L3_original_identity") else
                    radial[coherent] if name=="L3_coherent_identity" else radial[:0])
        edges=np.concatenate((spatial,temporal[accepted],use_radial))
        count,ids=connected(g,edges)
        events=[]
        if timing=="causal":
            ids,events=causal(g,edges)
        labels=scatter(g,ids).astype(np.uint16 if ids.max(initial=0)<65536 else np.int32)
        results[name]=(labels,)
        source_degree=np.bincount(temporal[accepted,0],minlength=len(g.coords))
        dest_degree=np.bincount(temporal[accepted,1],minlength=len(g.coords))
        moves=motion["dr"][accepted]
        expect=motion["q"][accepted]
        archived=motion["r1"][accepted]
        summaries.append(dict(timing=timing,variant=name,regions=count,published_ids=len(np.unique(ids)),
            voxels=len(ids),edges=len(edges),identity_edges=len(use_radial),temporal_candidates=len(temporal),
            temporal_edges=int(accepted.sum()),rejected=int((~accepted).sum()),
            maximum_destination=int(source_degree.max(initial=0)),maximum_source=int(dest_degree.max(initial=0)),
            q_tested=int(np.isfinite(expect).sum()),q_rounding_agreement=int((abs(expect-moves)<=.5).sum()),
            r1_tested=int(np.isfinite(archived).sum()),r1_exact=int((archived==moves).sum()),
            merge_conflicts=len(events)))
        merges.extend(dict(variant=name,frame=t,survivor=i,absorbed=j,edge_kind=k) for t,i,j,k in events)
        if name in ("L0_C2","L3_coherent_identity","L4_coverage"):
            broad,clashes=extend_extent(labels,support["B"])
            results[name+"_hybrid"]=(broad,)
            summaries.append(dict(summaries[-1],variant=name+"_hybrid",voxels=int((broad>0).sum()),extent_conflicts=len(clashes)))
            conflicts.extend(dict(variant=name,frame=t,pa=pa,first_bin=a,last_bin=b,ids=str(ids),withheld_voxels=n)
                             for t,pa,a,b,ids,n in clashes)
    if detail:
        detail(g,temporal,radial,selected,stats,motion,boundaries,coherent)
    return results,summaries,merges,conflicts,(g,temporal,selected)
