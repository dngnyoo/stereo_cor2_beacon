"""Archived upper-left diagnostic, independent of the D35 fitting objective."""
import argparse
from collections import defaultdict
import gzip
import json

import numpy as np
import pandas as pd

from cme_pipeline.live_tracking_input import load_live_tracking_input
from experiments.ret_tracking.d29_review import ref
from experiments.ret_tracking.d30_ridge import RESET,WINDOW,kms_to_px_per_sec
from experiments.ret_tracking.d31_global import discovery
from experiments.ret_tracking.d27_volume import Frame
from experiments.ret_tracking.d33_inputs import load,d29,records
from experiments.ret_tracking.d34_audits import ROOT as D34_ROOT,patch_decomposition
from experiments.ret_tracking.d32_initial import STATIC
from experiments.ret_tracking.run_d31 import frame_at,write

OUT=D34_ROOT.parent/"ret_d35_overlap_regularized_gaussian"
D34=D34_ROOT/"v01"
FOCUS=(36,37,42,43)


def area(pa):
    return (pa>=20)&(pa<=80)


def independent(history,reserved,sector,blocked,pa,rad,rsun,restrict=False):
    inputs=[]; slots={}
    for f in history:
        # A CPA restriction is applied only in the H2 diagnostic.
        idx=[j for j,p in enumerate(f.params) if (f.idx,j) not in reserved and
             not (f.idx==history[-1].idx and j in blocked) and (not restrict or 20<=p[0]<=80)]
        slots[f.idx]=idx
        inputs.append(Frame(f.idx,f.utc,f.params[idx],f.q[idx],f.valid))
    fits,_,_=discovery(inputs,pa,rad,d29.prior.V,rsun,width=2,score="S2")
    return [dict(**{k:v for k,v in h.items() if k not in ("members","support")},
        members=[(i,slots[i][j]) for i,j in h["members"]]) for h in fits if 20<=h["angle"]<=80]


def sum0(values):
    return float(np.nansum(values,dtype=np.float64))


def audit(root):
    day="20101212"
    d,rad,rsun,models,_=load(day,"B2-100")
    rd=ref.d19.d18.Inputs(day)
    prep=load_live_tracking_input(rd.det_dir)
    source=d29.base.D22/day/"inputs.npz"
    with np.load(source) as f:
        positive=f["polar"][0].transpose(0,2,1)
        polar_valid=f["polar_valid"].transpose(0,2,1)
        saved_z=f["signed_z"]
    for i,c in enumerate(prep.frame_cache):
        np.testing.assert_array_equal(np.nan_to_num(c["z_global"]),np.nan_to_num(saved_z[i]))
    owner_dir=D34/day/"B2-100"
    t=pd.read_csv(d29.prior.OUT.parent/"ret_d32_initial_evidence_preservation/v01"/day/"rd_timetable.csv")
    saved=records(owner_dir/"decisions.jsonl.gz")
    arrays={}
    for b in range(4):
        path=STATIC/"v01"/day/f"S{b}-P"/"evidence.npz"
        with np.load(path) as a:
            arrays[b]={k:a[k] for k in ("outward","static","signed","evidence","velocity",
                                       "trajectory_n_valid","n_eff","publication_valid")}
    with np.load(owner_dir/"ownership.npz") as f:
        k=list(f["methods"]).index("C2")
        scientific,pending=f["online"][k],f["pending"][k]
    dest=root/day/"missed_cme_audit"
    dest.mkdir(parents=True)
    (dest/"upper_left_target_definition.json").write_text(json.dumps(dict(
        north_up=True,pa_degrees=[20,80],reference_pa=[90,150],radial_px=rad[[0,-1]].tolist(),
        use="broad retrospective wedge; no annotated event contour; not used by tracker",
        focused_pairs=FOCUS),indent=2))
    prep_rows=[]; ret_rows=[]; static_rows=[]; fits=[]; qrows=[]; ridge=[]; witnesses=[]
    counter=[]; confirm=[]; pend=[]; comparisons=[]; raw=[]; life=[]; patches=[]; stage=[]
    sector=area(d.pa)
    yy,xx=np.indices(rd.rd.shape[1:])
    pa=np.degrees(np.arctan2(rd.geometry.sx-xx,yy-rd.geometry.sy))%360
    rr=np.hypot(xx-rd.geometry.sx,yy-rd.geometry.sy)
    history=[]; reserved={}; previous=None
    for i,pair in enumerate(d.pairs):
        x,keep,_,f=frame_at(d,i,models[i])
        row=saved[i]["modes"]["C2"]
        ok=bool(d.accepted[i] and d.valid[i].any())
        if not ok or previous is not None and f.utc-previous>RESET:
            history=[]
        previous=f.utc
        history=[p for p in history if f.utc-p.utc<=WINDOW]
        if ok:
            history.append(f)
        owned=dict(reserved)
        for obj in row["objects"]:
            if obj["state"]=="continue":
                owned[i,obj["component"]]=obj["track"]
        if 30<=pair<=50:
            s=t.iloc[i]
            prep_frame=prep.frame_cache[i]
            first=bool(s["first"])
            archive=arrays[3 if first else 0]
            for label,rng in (("upper_left",(20,80)),("main",(90,150)),("other",(260,320))):
                pol=(d.pa>=rng[0])&(d.pa<=rng[1])
                sky=(pa>=rng[0])&(pa<=rng[1])&(rr>=rad[0])&(rr<=rad[-1])
                sky0=sky&rd.valid[i]
                vals=rd.rd[i][sky0]
                rawrow=dict(pair=int(pair),region=label,valid=int(sky0.sum()),valid_fraction=float(sky0.sum()/sky.sum()),
                    rd_positive=sum0(np.maximum(vals,0)),rd_negative=sum0(np.minimum(vals,0)),rd_peak=float(vals.max(initial=0)),
                    rd_positive_p95=float(np.percentile(np.maximum(vals,0),95)) if len(vals) else None,
                    smooth_positive=sum0(np.maximum(prep_frame["smoothed"][sky0],0)),
                    z_positive=sum0(np.maximum(saved_z[i][sky0],0)),polar_sum=sum0(positive[i,pol]),
                    polar_valid=int(polar_valid[i,pol].sum()))
                prep_rows.append(rawrow)
                rawret=dict(pair=int(pair),region=label,source="S3-P" if first else "S0-P",first=first,
                            history_utc=[p.utc for p in history],
                            **{k:sum0(archive[k][i,pol]) for k in ("outward","static","signed","evidence")})
                rawret.update(trajectory_max=float(np.nanmax(archive["trajectory_n_valid"][i,pol],initial=0)),
                     effective_max=float(np.nanmax(archive["n_eff"][i,pol],initial=0)),
                     final_peak=float(d.evidence[i,pol].max(initial=0)),
                     pa_sum_peak=float(np.nanmax(d.projection[i,pol],initial=0)),
                     retention=rawret["evidence"]/rawret["outward"] if rawret["outward"] else None)
                if d.evidence[i,pol].any():
                    a,r=np.unravel_index(np.argmax(d.evidence[i,pol]),d.evidence[i,pol].shape)
                    rawret.update(peak_radius=float(rad[r]),peak_velocity=None if first else
                                  float(archive["velocity"][i,np.flatnonzero(pol)[a],r]))
                ret_rows.append(rawret)
                for b,y in arrays.items():
                    static_rows.append(dict(pair=int(pair),region=label,method=f"S{b}-P",
                        mass=sum0(y["evidence"][i,pol]),peak=float(np.nanmax(y["evidence"][i,pol],initial=0))))
            for j,(p,mass,q) in enumerate(zip(f.params,x["m"][keep],f.q)):
                j0=dict(pair=int(pair),slot=j,cpa=p[0],sigma=p[1],amplitude=p[2],mass=mass,
                        target_q=sum0(q[sector]),fraction=sum0(q[sector])/mass if mass>0 else 0.,background=x["b"])
                fits.append(j0); qrows.append(j0)
            target=[j for j,p in enumerate(f.params) if 20<=p[0]<=80]
            for meth,r in saved[i]["modes"].items():
                for obj in r["objects"]:
                    if obj["component"] in target:
                        h=obj.get("fit") or {}
                        comparisons.append(dict(pair=int(pair),method=meth,**{k:obj[k] for k in ("track","state","group","support","component")},
                            fit_decision=h.get("decision"),velocity=h.get("velocity"),ridge_pa=h.get("angle")))
            if target and history and len(history)>=2:
                blocked={v["component"] for v in row["objects"] if v["state"]=="ambiguous"}
                for tag in ("H1","H2"):
                    candidates=independent(history,owned,sector,blocked,d.pa,rad,rsun,tag=="H2")
                    for h in candidates:
                        counter.append(dict(pair=int(pair),diagnostic=tag,**h))
            else:
                candidates=[]
            powers=[h for h in row["hypotheses"] if h["members"][-1][1] in target]
            for rank,h in enumerate(powers):
                ridge.append(dict(pair=int(pair),rank=rank,**h))
                for w in h["support"]:
                    idx=w["frame"],w["component"]
                    witnesses.append(dict(pair=int(pair),rank=rank,witness_pair=int(d.pairs[idx[0]]),
                        reserved_track=owned.get(idx,0),predicted_radius=h["radius"]+
                        kms_to_px_per_sec(h["velocity"],rsun)*(w["utc"]-f.utc)/1e9,**w))
            for obj in row["objects"]:
                if obj["component"] not in target:
                    continue
                h=obj.get("fit") or {}
                decision=dict(pair=int(pair),component=obj["component"],pending_group=obj["group"],
                    displayed_support=obj["support"],real_witnesses=h.get("members"),
                    actual_decision=h.get("decision"),state=obj["state"],track=obj["track"],must_have_utc=3)
                confirm.append(decision); pend.append(decision); life.append(decision)
            for a in row["trials"]:
                if a["component"] in target:
                    raw.append(dict(pair=int(pair),track=a["track"],component=a["component"],s2=a["s2"],
                                   absolute=a["absolute"],angular_fraction=a["angular_fraction"],
                                   mass=a["mass"],conditioned_mass=a["conditioned_mass"],reason=a["reason"],
                                   s2_threshold=.025,angular_threshold=.10))
            coords=rd.geometry.patch_pa
            cat=[]
            for p in patch_decomposition(d,i,x,keep,np.asarray(row["ids"],np.int32)):
                if 20<=coords[p["row"],p["col"]]<=80:
                    p["pending"]=int(pending[i,p["row"],p["col"]])
                    patches.append(p);cat.append(p)
            reason=("no_accepted_target_CPA" if not target else
                    "target_gaussian_no_eligible_discovery" if not powers else
                    "all_target_ridges_reserved" if all(h["decision"]=="reserved_confirmed_membership" for h in powers) else
                    "independent_confirmation_or_association_not_established")
            if any(z["track"] for z in row["objects"] if z["component"] in target):
                reason="target_gaussian_associated_patch_attribution_required"
            stage.append(dict(pair=int(pair),utc=f.utc,source=s.end_FITS,rd_interval=s.rd_interval_min,
                rd_gap=s.rd_gap_min,ret_history=s.history,segment=s.segment,first=first,
                valid_target_pixels=prep_rows[-3]["valid"],raw_positive=prep_rows[-3]["rd_positive"],
                z_positive=prep_rows[-3]["z_positive"],outward=ret_rows[-3]["outward"],
                static=ret_rows[-3]["static"],final=ret_rows[-3]["evidence"],pa_peak=ret_rows[-3]["pa_sum_peak"],
                gaussian_count=len(f.params),target_slots=target,target_q=sum0(f.q[:,sector]),
                original_p04=len(cat),scientific_p04=sum(p["owner"]>0 for p in cat),
                pending_p04=sum(p["pending"]>0 for p in cat),residual_p04=sum(p["status"]=="residual" for p in cat),
                earliest_verified_block=reason,representative_reasons=sorted(set(h["decision"] for h in powers))))
            if pair in FOCUS:
                np.savez_compressed(dest/f"Pair{pair:03d}_evidence.npz",pa=d.pa,radius=rad,
                    rd=rd.rd[i],mask=rd.valid[i],z=saved_z[i],positive=positive[i],q=f.q,
                    scientific=scientific[i],pending=pending[i],**{k:archive[k][i] for k in archive})
        for h in row["hypotheses"]:
            if h["decision"]=="confirm":
                current=h["members"][-1][1]
                for idx in h["members"]:
                    owned[tuple(idx)]=row["ids"][current]
        reserved=owned
    for tag,table in (("stage_audit",stage),("preprocessing_audit",prep_rows),("ret_audit",ret_rows),
                       ("static_counterfactual",static_rows),("gaussian_candidates",fits),("q_ownership",qrows),
                       ("ridge_candidates",ridge),("historical_witnesses",witnesses),("available_only_discovery",counter),
                       ("confirmation_audit",confirm),("pending_id_audit",pend),("c0_c2_comparison",comparisons),
                       ("raw_vs_s2",raw),("track_history",life),("patch_ownership",patches)):
        write(dest/f"upper_left_{tag}.csv",table)


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--run-id",default="v01")
    a=p.parse_args()
    audit(OUT/a.run_id)


if __name__=="__main__":
    main()
