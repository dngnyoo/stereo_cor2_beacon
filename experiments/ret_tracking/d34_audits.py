"""Archived D33 conflict reconstruction and exact P04 score decomposition."""
import argparse
import gzip
import json

import numpy as np

from experiments.ret_tracking.d33_inputs import load,d29,OUT as D33_ROOT
from experiments.ret_tracking.run_d31 import frame_at,write
from experiments.ret_tracking.d29_review import ref

ROOT=D33_ROOT.parent/"ret_d34_ridge_competition"
D33=D33_ROOT/"v01"


def patch_decomposition(d,i,model,keep,ids):
    """Use the sampler's linear averages to expose each effective residual term."""
    e=d.evidence[i]
    q=model["w"]
    full=np.zeros(len(q),np.int32)
    full[keep]=ids
    # Publish exactly the original allocator's aggregated-track scores.
    owner,patches,rem=d29.patch(d,i,model,full)
    if not patches:
        return []
    sampled=np.vstack((np.ones(len(d.pa)),model["bg"],model["un"],
                       q[full>0].sum(0),q[keep & (full==0)].sum(0),q[~keep].sum(0),q))
    scorer=ref.d19.score
    rr,cc,_,_,n,mat,*_=scorer(e,sampled[:-1],sampled[-1],d.cache[i],np.arange(1,len(sampled)))
    result=[]
    for j,p in enumerate(patches):
        original,bg,un,confirmed,unconfirmed,rejected=mat[:6,j]
        residual=bg+un+unconfirmed+rejected
        np.testing.assert_allclose(residual,p["residual"],rtol=1e-12,atol=1e-12)
        np.testing.assert_allclose(original,confirmed+residual,rtol=1e-12,atol=1e-12)
        winner="scientific" if p["owner"] else p["status"]
        result.append(dict(row=int(rr[j]),col=int(cc[j]),x=int(cc[j])*4+1.5,y=int(rr[j])*4+1.5,
            valid_fraction=float(n[j]/16),original=float(original),background=float(bg),unexplained=float(un),
            confirmed_q=float(confirmed),unconfirmed_q=float(unconfirmed),rejected_q=float(rejected),
            other_gaussian_q=float(unconfirmed+rejected),gaussian_q=[float(v) for v in mat[6:,j]],
            effective_residual=float(residual),winning_category=winner,**p))
    return result


def audit(root):
    base=root/"d33_baseline_audit"
    base.mkdir(parents=True)
    data,rad,rsun,models,_=load("20101212","B2-100")
    rows=[]
    for i,pair in enumerate(data.pairs):
        if 33<=pair<=44:
            x,k,_,f=frame_at(data,i,models[i])
            assert len(f.params)==len(x["m"][k])
    with gzip.open(D33/"20101212/B2-100/decisions.jsonl.gz","rt") as f:
        for x in map(json.loads,f):
            if not 33<=x["pair"]<=44:
                continue
            i=x["frame"]
            prev=x["modes"]["P4-1"]
            mod,k,_,cur=frame_at(data,i,models[i])
            for a in prev["trials"]:
                state=next(s for s in prev["states"] if s["track"]==a["track"])
                j=a["component"]
                cpa,width,_=cur.params[j]
                rows.append(dict(pair=x["pair"],utc=x["utc"],track=a["track"],component=j,
                   anchor_frame=state["anchor"][0],anchor_utc=state["anchor_utc"],anchor_cpa=state["cpa"],
                   anchor_sigma=state["sigma"],current_cpa=cpa,current_sigma=width,mass=mod["m"][k][j],
                   predicted=state["predicted_px"],old=a["old"],old_support=a["old_support"],
                   proposed=a["proposed"],proposed_support=a["new_support"],reason=a["reason"],accepted=a["accepted"]))
    write(base/"p4_1_pair033_044.csv",rows)
    i=int(np.flatnonzero(data.pairs==37)[0])
    x,k,_,_=frame_at(data,i,models[i])
    patches=patch_decomposition(data,i,x,k,np.array([3,0,0],np.int32))
    assert len(patches)==157
    assert sum(r["status"]=="residual" for r in patches)==154
    assert sum(r["status"]=="zero_evidence" for r in patches)==3
    assert not any(r["owner"] for r in patches)
    write(base/"Pair037_D32_T3_patch_residuals.csv",patches)


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--run-id",default="v01")
    a=p.parse_args()
    audit(ROOT/a.run_id)


if __name__=="__main__":
    main()
