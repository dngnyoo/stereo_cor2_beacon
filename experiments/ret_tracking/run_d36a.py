"""Read-only D36 lifecycle replay and isolated ownership diagnostics."""
import argparse
from collections import defaultdict
from dataclasses import replace
import json
import pickle

import numpy as np
import pandas as pd

from experiments.ret_tracking.d29_review import ref
from experiments.ret_tracking.d33_inputs import FOCUS, load, d29, records
from experiments.ret_tracking.d36_controls import refinement
from experiments.ret_tracking.d2_front_kinematics import pa_r_to_xy
from scipy.ndimage import map_coordinates
from experiments.ret_tracking.d36_fit import sequential
from experiments.ret_tracking.run_d31 import frame_at, patch, pending_patch, write
from experiments.ret_tracking.run_d34 import Replay
from experiments.ret_tracking.run_d36 import OUT as D36

DAY = "20101212"
SOURCE = D36/"v01"
OUT = D36.parent/"ret_d36a_lifecycle_ownership_audit"
MODES = ("O0","E1","E2","E3","E5","E7")
REGIONS = {"upper_left": (20,80), "main": (90,150)}


def utc(ns):
    return pd.Timestamp(int(ns),unit="ns",tz="UTC").isoformat() if ns is not None else None


def count(grid, label):
    return int(np.count_nonzero(grid == label)) if label else 0


def lifecycle_rows(mode,i,pair,ns,ans,before,after,science,pending,delayed,params):
    states = {s["track"]:s for s in ans["states"]}
    objects = {o["track"]:o for o in ans["objects"] if o["track"]}
    for tid in sorted(before.keys() | after.keys()):
        state = states.get(tid,{})
        obj = objects.get(tid,{})
        trials = [t for t in ans["trials"] if t["track"]==tid]
        pick = next((t for t in trials if t["accepted"] is not None), None)
        trial = pick or max(trials,key=lambda a:a["s2"],default={})
        slot = obj.get("component")
        anchor = before.get(tid)
        yield dict(mode=mode,frame=i,pair=pair,utc=utc(ns),track=tid,
            lifecycle_before="active" if tid in before else "unborn",
            last_association_utc=utc(anchor),minutes_since=(ns-anchor)/6e10 if anchor is not None else None,
            last_association_after=utc(after.get(tid)),lifecycle_after="expired" if tid in ans["expired"]
            else "confirmed_now" if obj.get("state")=="confirm" else state.get("state"),
            old_pa=state.get("old",{}).get("pa"),old_velocity=state.get("old",{}).get("velocity"),
            predicted_radius=state.get("predicted_px"),k=len(params),eligible=sum(t["eligible"] for t in trials),
            selected_slot=slot,cpa=params[slot,0] if slot is not None else None,
            sigma=params[slot,1] if slot is not None else None,
            trial_slot=trial.get("component"),absolute=trial.get("absolute"),s2=trial.get("s2"),
            angular_fraction=trial.get("angular_fraction"),old_eligible=trial.get("eligible"),
            associated=bool(obj),science=count(science,tid),pending_current_group=count(pending,obj.get("group")),
            delayed=count(delayed,tid),reason=("reset_or_timeout" if tid in ans["expired"] else
                "confirm" if obj.get("state")=="confirm" else trial.get("reason","no_current_trial")))


def execute(root):
    root.mkdir(parents=True)
    loc=SOURCE/DAY
    d,rad,rsun,_,inputs=load(DAY,"B2-100")
    rd=ref.d19.d18.Inputs(DAY)
    z,_,_,_=ref.read(d29.base.D22,DAY)
    timetable=pd.read_csv(d29.prior.OUT.parent/"ret_d32_initial_evidence_preservation/v01"/DAY/"rd_timetable.csv")
    timetable["qc"]=z["qc"]
    timetable["source"]=timetable.end_FITS.map(lambda p: "Beacon" if "/beacon/" in p.lower() else "Science" if "/science/" in p.lower() else "unknown")
    timetable["available"]=d.accepted & d.valid.any(axis=(1,2))
    timetable.to_csv(root/"observation_timeline.csv",index=False)
    (root/"input_sha256.json").write_text(json.dumps({str(p):d29.raw.sha(p) for p in
        [*inputs,loc/"fitting/models.jsonl.gz",loc/"fitting/search.jsonl.gz",
         loc/"tracking/decisions.jsonl.gz",loc/"tracking/ownership.npz"]},indent=2))
    model={(a["mode"],a["frame"]):a["model"] for a in records(loc/"fitting/models.jsonl.gz")}
    archived={(a["mode"],a["frame"]):a for a in records(loc/"tracking/decisions.jsonl.gz")}
    archived_arrays=np.load(loc/"tracking/ownership.npz")
    groups=list(archived_arrays["methods"])
    life=[]; obs=[]; witnesses=[]; patches=[]; profiles=[]; counter=[]; trials=[]; checks=[]
    spatial={}
    footprints={k:(rd.geometry.patch_pa>=a)&(rd.geometry.patch_pa<=b) for k,(a,b) in REGIONS.items()}
    cart_x,cart_y=pa_r_to_xy(d.pa[:,None],rad[None,:],rd.geometry.sx,rd.geometry.sy)
    pair_idx={int(p):i for i,p in enumerate(d.pairs)}
    for mode in MODES:
        idx=groups.index(mode)
        so,pe,de=[archived_arrays[name][idx] for name in ("online","pending","delayed")]
        replay=Replay(d.pa,rad,d29.prior.V,rsun,("C2",),1.)
        engine=replay.engines["C2"]
        births={}
        snapshots=[]
        expected=[]
        cut=pair_idx[39]
        for i,p in enumerate(d.pairs):
            pair=int(p)
            x,k,_,f=frame_at(d,i,model[mode,i])
            ok=bool(timetable.available.iloc[i])
            before={tid:t.history[-1].utc for tid,t in engine.tracks.items()}
            reserved=engine.members.copy() if pair in (36,43) and mode=="E7" else {}
            a=next(replay.step(f,ok,pair in FOCUS[DAY]))[1]
            exact=d29.base.fmt(a)==d29.base.fmt({k:v for k,v in archived[mode,i].items() if k not in ("mode","frame","pair")})
            assert exact,(mode,pair)
            ids=np.array(a["ids"],dtype=np.int32)
            s,pdata,_=patch(d,i,x,k,ids)
            np.testing.assert_array_equal(s,so[i])
            np.testing.assert_array_equal(pending_patch(d,i,x,k,a["objects"],s),pe[i])
            after={tid:t.history[-1].utc for tid,t in engine.tracks.items()}
            life.extend(lifecycle_rows(mode,i,pair,f.utc,a,before,after,s,pe[i],de[i],f.params))
            for o in a["objects"]:
                if o["state"]=="confirm":
                    keys=[tuple(key) for key in o["fit"]["members"]]
                    births[o["track"]]=(pair,utc(f.utc),keys)
                    if mode=="E7" and o["track"] in (10,11):
                        for fr,sl in keys:
                            old=archived[mode,fr]["objects"][sl]
                            witnesses.append(dict(track=o["track"],confirm_pair=pair,witness_pair=int(d.pairs[fr]),
                                witness_utc=utc(d.times[fr]),slot=sl,pending_id=old["group"],
                                reserved_before=reserved.get((fr,sl)),cpa=model[mode,fr]["parameters"][sl][0]))
            snapshots.append((i,a))
            expected.append(d29.base.fmt(a))
            if i==cut and mode in ("O0","E5","E7"):
                checkpoint=pickle.dumps(replay)
            if pair in (38,39,41) and mode in ("O0","E5","E7"):
                main=np.flatnonzero((f.params[:,0]>=90)&(f.params[:,0]<=150))
                grid_name=f"{mode}_Pair{pair:03d}"
                spatial.update({grid_name+"_q":f.q,grid_name+"_observed":d.evidence[i],
                                grid_name+"_p04":d.states[i],grid_name+"_online":s})
                rd_field=map_coordinates(np.where(rd.valid[i],rd.rd[i],np.nan),[cart_y,cart_x],
                                         order=1,mode="constant",cval=np.nan)
                spatial[grid_name+"_signed_rd"]=rd_field
                for region,(lo,hi) in REGIONS.items():
                    ang=(d.pa>=lo)&(d.pa<=hi)
                    for j,r in enumerate(rad):
                        profiles.append(dict(mode=mode,pair=pair,region=region,radius=r,ret=d.evidence[i,ang,j].sum(),
                            rd_positive=np.nansum(np.maximum(rd_field[ang,j],0)),
                            rd_negative=np.nansum(np.minimum(rd_field[ang,j],0)),
                            detected_p04=int(((d.states[i]==1)&footprints[region]&
                                (abs(rd.geometry.patch_rad-r)<=np.diff(rad).mean()/2)).sum()),
                            **{f"q{k0}":q[ang,j].sum() for k0,q in enumerate(f.q)}))
                full_ids=np.zeros(len(k),np.int32)
                full_ids[k]=ids
                comps=np.vstack((x["w"],x["bg"],x["un"]))
                dummy=np.arange(1,len(comps)+1)
                prow,pcol,_,_,_,sampled,_,_=ref.d19.score(d.evidence[i],comps,np.zeros(len(d.pa)),d.cache[i],dummy)
                support_by_patch={int(a*64+b):j for j,(a,b) in enumerate(zip(prow,pcol))}
                for row in pdata:
                    yy,xx=divmod(row["patch_id"],64)
                    val=sampled[:,support_by_patch[row["patch_id"]]]
                    patches.append(dict(mode=mode,**row,pa=rd.geometry.patch_pa[yy,xx],radius=rd.geometry.patch_rad[yy,xx],
                        track10_q=val[:-3][full_ids==10].sum() if mode=="E7" else None,
                        other_confirmed_q=val[:-3][(full_ids>0)&((full_ids!=10)|(mode!="E7"))].sum(),
                        unconfirmed_q=val[:-3][full_ids==0].sum(),background_q=val[-3],unexplained_q=val[-2],
                        per_gaussian_q=val[:-3].tolist()))
                if pair==39 and mode=="E7" and np.any(ids==10):
                    for slot in np.flatnonzero(ids==0):
                        copied=ids.copy()
                        copied[copied==10]=0
                        copied[slot]=10
                        trial_s,_,_=patch(d,i,x,k,copied)
                        spatial[grid_name+f"_alternative_slot{slot}"]=trial_s
                        for region,mask in [("all",np.ones(s.shape,bool)),*footprints.items()]:
                            counter.append(dict(mode=mode,pair=pair,slot=int(slot),region=region,
                                                newly_owned=count(trial_s[mask],10)))
                if pair==38 and len(main):
                    slot=int(max(main,key=lambda j:f.q[j].sum()))
                    if not ids[slot]:
                        trial_ids=ids.copy()
                        trial_ids[slot]=max(ids,default=0)+1000000
                        trial_s,trial_p,_=patch(d,i,x,k,trial_ids)
                        spatial[grid_name+"_counterfactual"]=trial_s
                        for region,mask in [("all",np.ones(s.shape,bool)),*footprints.items()]:
                            counted=[b for b in trial_p if mask[divmod(b["patch_id"],64)]]
                            counter.append(dict(mode=mode,pair=pair,slot=slot,region=region,detected=len(counted),
                                newly_owned=count(trial_s[mask],trial_ids[slot]),unassigned=counted and sum(b["owner"]==0 for b in counted) or 0,
                                other_owned=int(((trial_s>0)&(trial_s!=trial_ids[slot])&mask).sum()),
                                statuses=str({q:sum(b["status"]==q for b in counted) for q in sorted({b["status"] for b in counted})})))
            if 38<=pair<=44:
                trials.extend(dict(mode=mode,pair=pair,**t) for t in a["trials"])
        for i,a in snapshots:
            x,k,_,f=frame_at(d,i,model[mode,i])
            ids=np.asarray([engine.delayed.get((i,j),0) for j in range(len(f.params))],dtype=np.int32)
            np.testing.assert_array_equal(patch(d,i,x,k,ids)[0],de[i])
            for o,p,m in zip(a["objects"],f.params,x["m"][k]):
                slot=o["component"]
                owner=int(ids[slot])
                birth=births.get(owner)
                members=(o.get("fit") or {}).get("members",[])
                before_res=[engine.members.get(tuple(j),0) if births.get(engine.members.get(tuple(j),0),(999,))[0]<int(d.pairs[i]) else 0 for j in members]
                obs.append(dict(mode=mode,frame=i,pair=int(d.pairs[i]),utc=utc(f.utc),slot=slot,cpa=p[0],sigma=p[1],
                    amplitude=p[2],background=x["b"],mass=m,pending_id=o["group"],displayed_support=o["support"],
                    witness_pairs=[int(d.pairs[j[0]]) for j in members],actual_witness_utc=len({d.times[j[0]] for j in members}) if members else None,
                    final_other_reservations=before_res,state=o["state"],reason=(o.get("fit") or {}).get("decision"),
                    online_track=o["track"],scientific=count(so[i],o["track"]),pending=count(pe[i],o["group"]),
                    delayed_track=owner,delayed=count(de[i],owner),confirmation_pair=birth[0] if birth else None,
                    confirmation_utc=birth[1] if birth else None,birth_witness=(i,slot) in birth[2] if birth else False))
        checks.append(dict(mode=mode,check="full_exact_decisions_online_pending_delayed",frames=len(d.pairs),passed=True))
        if mode in ("O0","E5","E7"):
            for case in ("prefix","future_mutation","resume"):
                view=d.slice(cut+1)
                machine=Replay(d.pa,rad,d29.prior.V,rsun,("C2",),1.)
                first,last=0,cut+1
                if case=="future_mutation":
                    e,t=d.evidence.copy(),d.times.copy()
                    e[cut+1:]*=3
                    t[cut+1:]+=3600*10**9
                    view=replace(d,evidence=e,times=t)
                if case=="resume":
                    view=d
                    machine=pickle.loads(checkpoint)
                    first,last=cut+1,len(d.pairs)
                for i in range(first,last):
                    x,k,_,f=frame_at(view,i,model[mode,i])
                    a=next(machine.step(f,bool(timetable.available.iloc[i]),int(d.pairs[i]) in FOCUS[DAY]))[1]
                    assert d29.base.fmt(a)==expected[i]
                    np.testing.assert_array_equal(patch(view,i,x,k,np.array(a["ids"],np.int32))[0],so[i])
                if case=="resume":
                    assert machine.engines["C2"].delayed==engine.delayed
                checks.append(dict(mode=mode,check=case,frames=last-first,passed=True))
        print(mode,"parity",flush=True)
    for name,data in dict(gaussian_association_audit=obs,track_lifecycle_audit=life,
            track10_track11_witnesses=witnesses,patch_decomposition=patches,radial_profiles=profiles,
            Pair038_allocator_counterfactual=counter,candidate_competition=trials,causality=checks).items():
        pd.DataFrame(data).to_csv(root/f"{name}.csv",index=False)
    o=pd.DataFrame(obs)
    o[o.pair.between(32,36)].to_csv(root/"initial_confirmation_audit.csv",index=False)
    o[o.delayed_track>0].to_csv(root/"delayed_ownership_audit.csv",index=False)
    o[o.state.isin(["pending","ambiguous"])].to_csv(root/"pending_identity_audit.csv",index=False)
    o[o.delayed_track>0].to_csv(root/"catalog_preview_observations.csv",index=False)
    catalog=[]
    for (mode,tid),a in o[o.delayed_track>0].groupby(["mode","delayed_track"]):
        online=a[a.online_track==tid]
        catalog.append(dict(mode=mode,track=tid,first_witness=a.utc.min(),confirmation=a.confirmation_utc.iloc[0],
            first_delayed_patch=a[a.delayed>0].utc.min(),first_online_patch=online[online.scientific>0].utc.min(),
            last_gaussian=online.utc.max(),last_online_patch=online[online.scientific>0].utc.max(),
            last_delayed_patch=a[a.delayed>0].utc.max(),associated=len(online),witness_or_associated=len(a),
            online_p04_frames=int((online.scientific>0).sum()),missing_pairs=sorted(set(range(a.pair.min(),a.pair.max()+1))-set(a.pair))))
    pd.DataFrame(catalog).to_csv(root/"catalog_preview_tracks.csv",index=False)
    l=pd.DataFrame(life)
    l[(l["mode"]=="E7")&(l.track==10)].to_csv(root/"track10_lifecycle.csv",index=False)
    np.savez_compressed(root/"spatial_fields.npz",pa=d.pa,radius=rad,**spatial)
    controls(root,d,pair_idx)


def controls(root,d,pair_idx):
    history=records(SOURCE/DAY/"fitting/search.jsonl.gz")
    out=[]; masks={}
    for pair in (39,40,41):
        a={h["mode"]:h for h in history if h["pair"]==pair}
        pd.DataFrame([dict(mode=m,**t) for m,h in a.items() for t in h.get("attempts",[])]).to_csv(root/f"Pair{pair:03d}_sequential_candidates.csv",index=False)
        i=pair_idx[pair]
        y=d.projection[i]
        for label,m in zip(("F0","F1","F2","F3","F4","F5","F6"),("E0","E1","E2","E7","cap","B1-M0","B1-M1")):
            h=a[m]
            out.append(dict(pair=pair,label=label,mode=m,k=h["k"],r=h["r"],b=h["b"],stop=h["stop"],
                            parameters=h["p"],rejections=[t["rejection"] for t in h.get("attempts",[]) if not t.get("selected")]))
            if h.get("masks"):
                masks[f"Pair{pair}_{label}"]=h["masks"]
        h=a["E7"]
        replay=sequential(y,d.pa,"background",0.,trace=True)
        assert all(d29.base.fmt(v)==d29.base.fmt(h[k]) for k,v in replay.items())
        if h["k"]:
            out.append(dict(pair=pair,label="F7",mode="joint_refinement",**refinement(y,d.pa,h)))
        alt=sequential(y,d.pa,"background",0.,first=True,reverse_first=True,trace=True)
        out.append(dict(pair=pair,label="F8",mode="reversed_first",k=alt["k"],r=alt["r"],b=alt["b"],stop=alt["stop"],parameters=alt["p"]))
        masks[f"Pair{pair}_F8"]=alt["masks"]
    pd.DataFrame(out).to_csv(root/"focused_control_comparison.csv",index=False)
    np.savez_compressed(root/"focused_exclusion_masks.npz",**masks)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--run-id",default="v01")
    execute(OUT/p.parse_args().run_id)
