"""Velocity-resolved affinity measurements on the existing temporal edges."""
import numpy as np

from experiments.ret_tracking.st1_velocity_aligned_engine import R_SUN_KM


def required(radius_source,radius_target,elapsed,rsun_px):
    elapsed=np.asarray(elapsed)
    if np.any(elapsed<=0) or rsun_px<=0:
        raise ValueError("A positive elapsed time and spatial calibration are required")
    return (np.asarray(radius_target)-radius_source)*(R_SUN_KM/rsun_px)/elapsed


def overlap(a,b):
    union=np.maximum(a,b).sum(axis=1,dtype=float)
    inter=np.minimum(a,b).sum(axis=1,dtype=float)
    ok=np.isfinite(a).all(axis=1)&np.isfinite(b).all(axis=1)&(a.max(axis=1)>0)&(b.max(axis=1)>0)
    return np.divide(inter,union,out=np.full(len(a),np.nan),where=ok&(union>0))


def sample(q,req,half,vel):
    """Nearest-grid samples and fractional overlap with radial quantization bins."""
    safe=np.isfinite(q).all(axis=1)
    peak=np.where(safe,q.max(axis=1),np.nan)
    support=safe&(peak>0)
    nearest_index=np.searchsorted((vel[:-1]+vel[1:])/2,req)
    nearest_ok=(req>=vel[0])&(req<=vel[-1])&support
    nearest=np.where(nearest_ok,q[np.arange(len(q)),nearest_index],np.nan)
    grid_edges=np.r_[vel[0],(vel[:-1]+vel[1:])/2,vel[-1]]
    lo=np.maximum((req-half)[:,None],grid_edges[:-1])
    hi=np.minimum((req+half)[:,None],grid_edges[1:])
    width=np.maximum(hi-lo,0)
    exposure=width.sum(axis=1)
    integrated=np.divide((width*q).sum(axis=1),exposure,out=np.full(len(q),np.nan),where=support&(exposure>0))
    count=(q>=peak[:,None]*.5).sum(axis=1)
    return dict(nearest_abs=nearest,nearest=np.divide(nearest,peak,out=np.full(len(q),np.nan),where=support),
                band_abs=integrated,band=np.divide(integrated,peak,out=np.full(len(q),np.nan),where=support),
                dominant=np.where(support,vel[np.argmax(q,axis=1)],np.nan),
                halfmax_channels=np.where(support,count,np.nan), band_grid_overlap_kms=np.where(support,exposure,np.nan))


def metrics(coords, temporal, radius, times, q, rsun_px):
    a,b=coords[temporal[:,:2].T]
    dr=np.median(np.diff(radius))
    req=required(radius[a[:,2]],radius[b[:,2]],times[b[:,0]]-times[a[:,0]],rsun_px)
    half=required(0,dr/2,times[b[:,0]]-times[a[:,0]],rsun_px)
    names=("nearest_abs","nearest","band_abs","band","dominant","halfmax_channels","band_grid_overlap_kms")
    out={f"{side}_{k}":np.full(len(a),np.nan,np.float32) for side in ("src","dst") for k in names}
    out.update(profile_abs=np.full(len(a),np.nan,np.float32),profile_shape=np.full(len(a),np.nan,np.float32))
    vel=np.arange(20,2001,20,dtype=float)
    for frame in np.unique(b[:,0]):
        ids=np.flatnonzero(b[:,0]==frame)
        for offset in range(0,len(ids),4096):
            take=ids[offset:offset+4096]
            profiles={}
            for name,cols,t in (("src",a,frame-1),("dst",b,frame)):
                if t not in q:
                    continue
                x=cols[take]
                profile=q[t][x[:,1],x[:,2]]
                profiles[name]=profile
                for key,v in sample(profile,req[take],half[take],vel).items():
                    out[f"{name}_{key}"][take]=v
            if len(profiles)==2:
                x,y=profiles["src"],profiles["dst"]
                out["profile_abs"][take]=overlap(x,y)
                xx=np.divide(x,x.max(axis=1)[:,None],out=np.zeros_like(x),where=x.max(axis=1)[:,None]>0)
                yy=np.divide(y,y.max(axis=1)[:,None],out=np.zeros_like(y),where=y.max(axis=1)[:,None]>0)
                out["profile_shape"][take]=overlap(xx,yy)
    out.update(required=req,half_bin_kms=half,src_q_frame=np.isin(a[:,0],list(q)),dst_q_frame=np.isin(b[:,0],list(q)))
    for side in ("src","dst"):
        diff=req-out[f"{side}_dominant"]
        out[f"{side}_signed_difference"]=diff
        out[f"{side}_absolute_difference"]=abs(diff)
        out[f"{side}_difference_channels"]=diff/20
    for mode in ("nearest","band"):
        out[f"joint_{mode}"]=np.minimum(out[f"src_{mode}"],out[f"dst_{mode}"])
    return out


def ranked(temporal,jaccard,velocity=None,eligible=None):
    """One best positive-Jaccard edge per source, optionally using q to break ties."""
    good=np.isfinite(jaccard)&(jaccard>0)
    if eligible is not None:
        good &= eligible
    ids=np.flatnonzero(good)
    order=(np.lexsort((temporal[ids,1],-jaccard[ids],temporal[ids,0])) if velocity is None
           else np.lexsort((temporal[ids,1],-velocity[ids],-jaccard[ids],temporal[ids,0])))
    idx=ids[order]
    out=np.zeros(len(temporal),bool)
    if len(idx):
        out[idx[np.r_[True,np.diff(temporal[idx,0])!=0]]]=True
    return out


def policies(jaccard,temporal,vals):
    variants={"V0_full":jaccard}
    for key in ("src_band","dst_band","joint_band","joint_nearest","profile_abs","profile_shape"):
        q=vals[key]
        available=np.isfinite(q)
        variants[f"V0_matched_{key}"]=np.where(available,jaccard,np.nan)
        variants[f"V5A_{key}"]=q
        variants[f"V5B_{key}"]=np.minimum(jaccard,q)
    q=vals["joint_band"]
    available=np.isfinite(q)
    baseline=ranked(temporal,jaccard,eligible=available)
    preferred=ranked(temporal,jaccard,velocity=q,eligible=available)
    variants["V0_rank_matched"]=np.where(baseline,jaccard,np.nan)
    variants["V5C_J_primary"]=np.where(preferred,jaccard,np.nan)
    variants["V5B_joint_band_J_fallback"]=np.where(available,np.minimum(jaccard,q),jaccard)
    return variants
