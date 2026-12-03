"""D37 audits for ownership, witness support, and scientifically distinct stages."""
import argparse
import gzip
import json

import numpy as np
import pandas as pd

from experiments.ret_tracking.d33_inputs import load,d29,records
from experiments.ret_tracking.d33_model import Model,frames_witness,support
from experiments.ret_tracking.run_d31 import frame_at
from experiments.ret_tracking.run_d37 import ARCHIVE,INPUTS,OUT,WEDGES

DEPENDENCIES=(
 ("d30_ridge","corridor","Normalized profile integration and valid count; kernel and radial ±2 bins reused"),
 ("d31_global","prepared","S2 profile divides by angular-conditioned mass; angular conditioned mass ≥.10 of full Q"),
 ("d31_global","scan","S2≥.025 per witness; max witness per UTC; support count then score/history length; matched outward vs static/inward"),
 ("d31_global","discovery","Exact witness-set duplicate key; same count/score deterministic ordering"),
 ("d32_initial","splice","Frozen B2 evidence inputs; no D37 S2 changes to RET/B2"),
 ("d33_model","frames_witness/support","S2 floor .025 and raw absolute five-bin support diagnostics"),
 ("d33_model","fixed_grid/refinement","All historical witnesses meet S2/angular floor; maximize mean S2 within prior CPA±1σ"),
 ("d33_model","matched_null","Matched diagnostic distinct from authoritative global scan null"),
 ("d34_compete","Competition.update","Frozen S2 eligibility before absolute C2 ranking; all-witness S2 refinement"),
 ("d34_compete","resolve","C2 absolute ranking; S2 rank diagnostic; tie tolerance 1e-12 and multi-track abstention"),
 ("d34_compete","Competition.update","Three UTCs plus current member and witness reservation; S2 influences representatives indirectly"),
 ("run_d31","pending_patch","Pending group display from hypotheses, no scientific membership grant"),
)


def summarize(root,day,group):
    loc=root/day/group
    frames=pd.read_csv(loc/"frames.csv")
    cur=pd.read_csv(loc/"candidate_raw_vs_s2.csv")
    births=pd.read_csv(loc/"birth_discovery_comparison.csv")
    o=pd.read_csv(loc/"track_lifecycle.csv")
    w=pd.read_csv(loc/"refinement_witness_evidence.csv")
    target=frames[frames.target&frames.valid]
    target.groupby("mode").agg(frames=("pair","size"),birth=("birth","sum"),continuation=("continuation","sum"),
        expiry=("expiry","sum"),science=("science","sum"),pending=("pending","sum"),delayed=("delayed","sum"),
        main_science=("main_science","sum"),upper_left_science=("upper_left_science","sum"),
        update_median_ms=("seconds",lambda a:a.median()*1000),
        update_p95_ms=("seconds",lambda a:a.quantile(.95)*1000),
        update_max_ms=("seconds",lambda a:a.max()*1000)).to_csv(loc/"tracking_summary.csv")
    cur["old_s2_pass"]=(cur.s2>=.025)&(cur.angular_fraction>=.1)
    cur["selected"]=cur.reason.isin(["fixed","refined"])
    cur[cur.eligible&~cur.old_s2_pass].to_csv(loc/"newly_eligible_candidates.csv",index=False)
    cur[cur.selected].to_csv(loc/"continuation_gate_ablation.csv",index=False)
    cur[cur.rank_absolute.notna() & (cur.rank_absolute!=cur.rank_s2)].to_csv(loc/"competition_changes.csv",index=False)
    w["delta_raw"]=w.new_raw-w.old_raw
    w["delta_radius"]=w.new_radius-w.old_radius
    refined=w.groupby(["mode","pair","track","accepted"],as_index=False).agg(
        witnesses=("old_raw","size"),total_old=("old_raw","sum"),total_new=("new_raw","sum"),
        mean_old=("old_raw","mean"),mean_new=("new_raw","mean"),weakest_old=("old_raw","min"),
        weakest_new=("new_raw","min"),improved=("delta_raw",lambda a:(a>1e-12).sum()),
        degraded=("delta_raw",lambda a:(a<-1e-12).sum()),
        max_radius_delta=("delta_radius",lambda a:abs(a).max()),
        largest_witness_gain=("delta_raw","max"))
    refined.to_csv(loc/"refinement_comparison.csv",index=False)
    for name,(lo,hi) in WEDGES.items():
        o[(o.cpa>=lo)&(o.cpa<=hi)].merge(frames[["mode","pair",name+"_science"]],
                       on=["mode","pair"],how="left").to_csv(loc/f"{name}_continuity.csv",index=False)
    o[o.track>0].to_csv(loc/"catalog_preview_observations.csv",index=False)
    o[o.track>0].groupby(["mode","track"],as_index=False).agg(
        first_association=("utc","min"),last_association=("utc","max"),count=("pair","size"),
        patch_frames=("patch_count",lambda v:(v>0).sum()),p04=("patch_count","sum"),
        initial_velocity=("velocity","first"),final_velocity=("velocity","last"),
        min_velocity=("velocity","min"),max_velocity=("velocity","max")).to_csv(loc/"catalog_preview_tracks.csv",index=False)
    motion=[]
    d,rad,rsun,_,_=load(day,"B2-100")
    fits=[r["model"] for r in records(ARCHIVE/day/"fitting/models.jsonl.gz") if r["mode"]==INPUTS[group]]
    cache={}
    def wit(i):
        if i not in cache:
            _,_,_,f=frame_at(d,i,fits[i])
            cache[i]=frames_witness(f,d.pa)
            if len(cache)>16:
                cache.pop(next(iter(cache)))
        return cache[i]
    weak=[]
    with gzip.open(loc/"decisions.jsonl.gz","rt") as stream:
        for a in map(json.loads,stream):
            i=a["frame"]
            for t in a["trials"]:
                if t.get("accepted") is None:
                    continue
                before=t["old"]
                after=t["accepted"]
                current=t["new_support"] if t["reason"]=="refined" else t["old_support"]
                motion.append(dict(mode=a["mode"],pair=a["pair"],track=t["track"],slot=t["component"],
                    anchor=next(s["anchor"] for s in a["states"] if s["track"]==t["track"]),
                    old_pa=before["pa"],pa=after["pa"],old_velocity=before["velocity"],velocity=after["velocity"],
                    n=len(current),old_predicted_radius=t["old_support"][-1]["predicted_radius"],
                    current_predicted_radius=current[-1]["predicted_radius"],decision=t["reason"]))
            if a["mode"]=="T3":
                selected=[h for h in a["hypotheses"] if h["decision"]=="confirm"]
                # Also sample the highest-ranked raw hypothesis when reservation blocks birth.
                top=a["hypotheses"][:1]
                for h in selected+[h for h in top if h not in selected]:
                    members=[wit(fr)[slot] for fr,slot in h["members"]]
                    model=Model.from_ridge(h,int(d.times[i]))
                    scored=support(model,members,d.pa,rad,rsun)
                    for v in scored:
                        weak.append(dict(pair=a["pair"],decision=h["decision"],n=h["n"],
                            witness_pair=int(d.pairs[v["frame"]]),slot=v["component"],
                            s2=v["score"],raw=v["raw"],eligible_s2=v["qualified"],supported_raw=v["raw"]>1e-12))
    pd.DataFrame(motion).to_csv(loc/"physical_motion_diagnostics.csv",index=False)
    pd.DataFrame(weak).to_csv(loc/"weak_tail_support_audit.csv",index=False)
    frame=frames.groupby("mode",as_index=False).agg(target=("target","sum"),all_frames=("pair","size"))
    assert (frame.target==(33 if day=="20101212" else 43)).all()
    assert set(births["mode"])==set(frame["mode"])


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--run-id",default="v01")
    args=parser.parse_args()
    root=OUT/args.run_id
    pd.DataFrame(DEPENDENCIES,columns=["source","function","dependency"]).to_csv(root/"s2_dependency_audit.csv",index=False)
    for day in d29.DAYS:
        for g in INPUTS if day=="20101212" else ("G0","G1"):
            summarize(root,day,g)
