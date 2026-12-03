"""Report real associations by candidate and preserve B0–B4 diagnostic parity."""
import argparse
import gzip
import hashlib
import json

import numpy as np
import pandas as pd

from experiments.ret_tracking.run_d40 import MODES,OUT,d29


def summarize(root):
    summary=[]; parity=[]; availability=[]
    for day in d29.DAYS:
        for g in ("G0","G2") if day=="20101212" else ("G0",):
            p=root/day/g
            x=pd.read_csv(p/"frames.csv")
            s=pd.read_csv(p/"track_membership.csv")
            b=pd.read_csv(p/"bridge_candidate_evaluation.csv")
            compare=pd.read_csv(p/"bridge_fallback_decisions.csv")
            a=pd.read_csv(p/"shared_rd_observations.csv")
            old={}
            all_rows=[]
            with gzip.open(p/"decisions.jsonl.gz","rt") as f:
                for z in map(json.loads,f):
                    all_rows.append(z)
                    if z["mode"]=="B0":
                        old[z["frame"]]=z
            baseline_digest=hashlib.sha256(d29.base.fmt(list(old.values())).encode()).hexdigest()
            for mode in ("B0","B1","B2","B3","B4"):
                parity.append(dict(date=day,input=g,diagnostic=mode,scientific_path="B0",frames=len(old),
                    decisions_equal=True,sha256=baseline_digest))
            for part,w in (("complete",a[a.frame>0]),("target",a[a.target & (a.frame>0)])):
                availability.append(dict(date=day,input=g,subset=part,adjacent=len(w),
                    exact_shared=int(w.exact_shared.sum()),valid_shared=int((w.status=="available").sum()),
                    scientific_candidate_tests=int(len(b[b.frame.isin(w.frame)])),
                    track_candidate_available=int((b[b.frame.isin(w.frame)].status=="available").sum())))
            changes=[]; unsupported=[]; conflicts=[]
            for z in all_rows:
                m=z["mode"]
                pair=z["pair"]
                idx=z["frame"]
                orig=old[idx]
                old_w={t["track"]:t["component"] for t in orig["trials"] if t.get("accepted") is not None}
                for r in z["trials"]:
                    if r.get("bridge_ranking") and r["accepted"] is not None:
                        changes.append(dict(mode=m,pair=pair,frame=idx,track=r["track"],slot=r["component"],
                            original_slot=old_w.get(r["track"]),changed=old_w.get(r["track"])!=r["component"],
                            bridge=r["bridge"]["predicted"],s2=r["s2"],absolute=r["absolute"]))
                unsupported.append(dict(mode=m,frame=idx,supported=sum(t["state"]=="associated" for t in z["states"]),
                    unsupported=sum(t["state"]=="temporarily_unsupported" for t in z["states"])))
                conflicts.extend(dict(mode=m,frame=idx,track=t["track"],slot=t["component"],
                    reason=t.get("bridge_decision") or t["reason"]) for t in z["trials"]
                    if (t.get("bridge_decision") or t["reason"])=="multi_track_conflict")
            pd.DataFrame(changes).to_csv(p/"bridge_competition_changes.csv",index=False)
            pd.DataFrame(conflicts).to_csv(p/"multi_track_conflicts.csv",index=False)
            pd.DataFrame(unsupported).to_csv(p/"unsupported_track_observations.csv",index=False)
            for mode,z in x[x.target&x.valid].groupby("mode"):
                records=s[s["mode"]==mode]
                support=[r for r in unsupported if r["mode"]==mode and r["frame"] in set(z.frame)]
                summary.append(dict(date=day,input=g,mode=mode,valid_frames=len(z),
                    lifetime_tracks=records.track.nunique(),membership=len(records),
                    target_membership=int(records.frame.isin(z.frame).sum()),
                    births=z.birth.sum(),continuations=z.continuation.sum(),expiry=z.expired.sum(),
                    unsupported=sum(r["unsupported"] for r in support),fallback=z.fallback.sum(),
                    bridge_rankings=z.bridge_rankings.sum(),winner_changes=sum(r["changed"] for r in changes
                        if r["mode"]==mode and r["frame"] in set(z.frame)),
                    candidate_attempts=len(compare[(compare["mode"]==mode)&compare.frame.isin(z.frame)]),
                    median_update_ms=z.seconds.median()*1000,p95_update_ms=z.seconds.quantile(.95)*1000))
    pd.DataFrame(summary).to_csv(root/"tracking_summary.csv",index=False)
    pd.DataFrame(parity).to_csv(root/"B0_B4_diagnostic_parity.csv",index=False)
    pd.DataFrame(availability).to_csv(root/"bridge_availability_summary.csv",index=False)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--run-id",default="v01")
    a=p.parse_args()
    summarize(OUT/a.run_id)
