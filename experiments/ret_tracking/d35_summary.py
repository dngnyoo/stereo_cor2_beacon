"""Focused model-selection and reserved-witness comparisons."""
import argparse
from collections import defaultdict
import gzip
import json

import numpy as np
import pandas as pd

from experiments.ret_tracking.d30_ridge import RESET,WINDOW
from experiments.ret_tracking.d33_inputs import load,d29,records
from experiments.ret_tracking.d35_audit import OUT,FOCUS,independent,area
from experiments.ret_tracking.run_d31 import frame_at,write
from experiments.ret_tracking.run_d35 import REPRESENTATIVES
from experiments.ret_tracking.d35_fit import fit
from experiments.ret_tracking.d31_global import discovery
from experiments.ret_tracking.d33_model import Model,frames_witness,matched_null


def diagnostic(root):
    loc=root/"20101212"
    d,rad,rsun,_,_=load("20101212","B2-100")
    audit=loc/"missed_cme_audit"
    reject=[]
    for snapshot in records(loc/"fitting/search.jsonl.gz"):
        if not 30<=snapshot["pair"]<=50:
            continue
        for trial in snapshot["rows"]:
            selected=trial["k"] in [r["k"] for r in snapshot["a2"]]
            for slot,(pars,mass) in enumerate(zip(trial["p"],trial["mass"])):
                reject.append(dict(pair=snapshot["pair"],mode=snapshot["mode"],k=trial["k"],slot=slot,pa=pars[0],
                    sigma=pars[1],amplitude=pars[2],mass=mass,in_target=20<=pars[0]<=80,mass_qualified=mass>=100,
                    feasible=trial["active"]==trial["k"] and all(a>=100 for a in trial["mass"]),considered_a2=selected,
                    r=trial["r"],j=trial["j"],delta_j=trial.get("delta_j"),weighted=trial.get("weighted",0),
                    cutoff_or_stop=snapshot["reason"]))
    write(audit/"upper_left_gaussian_rejections.csv",reject)
    all_rows=records(loc/"fitting/models.jsonl.gz")
    traces=records(loc/"tracking/decisions.jsonl.gz")
    with np.load(loc/"tracking/ownership.npz") as f:
        arrays={m:(f["online"][k],f["pending"][k]) for k,m in enumerate(f["methods"])}
    from experiments.ret_tracking.d29_review import ref
    rd=ref.d19.d18.Inputs("20101212")
    footprint=area(rd.geometry.patch_pa)
    rows=[]; diagnostic=[]; direction=[]
    for m in REPRESENTATIVES:
        fits=[r["model"] for r in all_rows if r["mode"]==m]
        logs=[r for r in traces if r["mode"]==m]
        owned={}; history=[]; last=None
        for i,(model,row) in enumerate(zip(fits,logs)):
            a,k,_,f=frame_at(d,i,model)
            past_ok=bool(d.accepted[i] and d.valid[i].any())
            if (last is not None and f.utc-last>RESET) or not past_ok:
                history=[]
            last=f.utc
            history=[z for z in history if f.utc-z.utc<=WINDOW]
            if past_ok:
                history.append(f)
            for ob in row["objects"]:
                if ob["state"]=="continue":
                    owned[i,ob["component"]]=ob["track"]
            pair=int(d.pairs[i])
            slots=[j for j,p in enumerate(f.params) if 20<=p[0]<=80]
            if pair in FOCUS:
                if m=="O0" and len(history)>=2 and len(f.params):
                    hypotheses,maps,volume=discovery(history,d.pa,rad,d29.prior.V,rsun,width=2,score="S2",save=True)
                    np.savez_compressed(audit/f"Pair{pair:03d}_target_search.npz",maps=maps[:,area(d.pa)],
                        volume=volume[:,area(d.pa)],pa=d.pa[area(d.pa)],radius=rad,speeds=d29.prior.V)
                    witnesses={w.key:w for item in history for w in frames_witness(item,d.pa)}
                    shortlist=[h for h in hypotheses if h["members"][-1][1] in slots][:3]
                    for h in shortlist:
                        motion=Model.from_ridge(h,f.utc)
                        comparison=matched_null(motion,[witnesses[tuple(k)] for k in h["members"]],
                                                d.pa,rad,rsun,d29.prior.V)
                        direction.append(dict(pair=pair,mode=m,members=h["members"],**comparison))
                tt=[ob for ob in row["objects"] if ob["component"] in slots]
                reasons=[(ob.get("fit") or {}).get("decision") for ob in tt]
                sc,pe=arrays[m]
                h1=[];h2=[]
                if slots and len(history)>=2:
                    blocked={ob["component"] for ob in tt if ob["state"]=="ambiguous"}
                    h1=independent(history,owned,area(d.pa),blocked,d.pa,rad,rsun)
                    h2=independent(history,owned,area(d.pa),blocked,d.pa,rad,rsun,True)
                    for lab,gs in (("H1",h1),("H2",h2)):
                        diagnostic.extend(dict(mode=m,pair=pair,diagnostic=lab,**g) for g in gs)
                rows.append(dict(mode=m,pair=pair,k=len(f.params),target_count=len(slots),
                    target_q=float(f.q[:,area(d.pa)].sum()),reason=reasons,track=[ob["track"] for ob in tt],
                    pending_support=[ob["support"] for ob in tt],scientific_roi=int((sc[i][footprint]>0).sum()),
                    pending_roi=int((pe[i][footprint]>0).sum()),
                    independent_H1=max((g["n"] for g in h1 if g["members"][-1][1] in slots),default=0),
                    independent_H2=max((g["n"] for g in h2 if g["members"][-1][1] in slots),default=0)))
            for h in row["hypotheses"]:
                if h["decision"]=="confirm":
                    for key in h["members"]:
                        owned[tuple(key)]=row["ids"][h["members"][-1][1]]
    write(audit/"regularized_stage_comparison.csv",rows)
    write(audit/"regularized_H1_H2.csv",diagnostic)
    write(audit/"upper_left_matched_direction.csv",direction)


def summary(root):
    totals=[]; checks=[]
    for day in d29.DAYS:
        f=pd.read_csv(root/day/"fitting/fit_summary.csv")
        t=pd.read_csv(root/day/"tracking/frames.csv")
        d,_,_,_,_=load(day,"B2-100")
        models=records(root/day/"fitting/models.jsonl.gz")
        for m,a in f[f.target&f.valid].groupby("mode"):
            p=t[t.target&t.valid&(t["mode"]==m)]
            totals.append(dict(date=day,mode=m,frames=len(a),k=int(a.k.sum()),r_mean=float(a.r.mean()),
                avg_background=float(a.background.mean()),q=float(a.owned.sum()),target_components=int(a.target_slots.sum()),
                birth=int(p.births.sum()) if len(p) else None,science=int(p.scientific.sum()) if len(p) else None,
                pending=int(p.pending.sum()) if len(p) else None,delayed=int(p.delayed.sum()) if len(p) else None))
            if m not in REPRESENTATIVES:
                continue
            # Independent single-frame repeat on one qualified focus observation per date.
            i=int(a.iloc[len(a)//2].frame)
            item=next(x["model"] for x in models if x["mode"]==m and x["frame"]==i)
            fam,*args=m.split("-")
            l=float(args[0]) if args else 0.
            v=fit(d.projection[i],d.pa,fam,l,full=False)[0]
            assert v["p"]==item["parameters"] and v["b"]==item["background"] and v["j"]==item["j"]
            checks.append(dict(date=day,mode=m,pair=int(d.pairs[i]),exact=True))
    write(root/"method_summary.csv",totals)
    write(root/"deterministic_refits.csv",checks)
    diagnostic(root)


def extras(root):
    from PIL import Image,ImageDraw
    import matplotlib.pyplot as plt
    from experiments.ret_tracking.d29_review import ref

    loc=root/"20101212/missed_cme_audit"
    data=ref.d19.d18.Inputs("20101212")
    sheet=Image.new("RGB",(960,460))
    draw=ImageDraw.Draw(sheet)
    for j,pair in enumerate(range(30,40)):
        im=Image.fromarray(ref.fig.rd_image(data,pair-1))
        im.thumbnail((186,186))
        r,c=divmod(j,5)
        sheet.paste(im,(c*192,r*230+24))
        draw.text((c*192+8,r*230+5),f"Pair {pair} | canonical RD",fill="white")
    sheet.save(loc/"onset_contact_sheet.png")
    with np.load(loc/"Pair037_evidence.npz") as z:
        a=z["q"]
    qrows=[]
    for i in range(len(a)):
        for j in range(i+1,len(a)):
            minimum=float(np.minimum(a[i],a[j]).sum())
            m,n=float(a[i].sum()),float(a[j].sum())
            qrows.append(dict(a=i,b=j,q_intersection=minimum,q_containment=minimum/min(m,n),
                              q_iou=minimum/(m+n-minimum)))
    write(loc/"Pair037_q_containment.csv",qrows)
    from experiments.ret_tracking.run_d31 import patch
    d,rad,rsun,fitrows,_=load("20101212","B2-100")
    native=area(data.geometry.patch_pa)
    trial=[]
    for pair in FOCUS:
        i=int(np.flatnonzero(d.pairs==pair)[0])
        x,k,_,f=frame_at(d,i,fitrows[i])
        ids=np.zeros(len(f.params),np.int32)
        slots=[j for j,p in enumerate(f.params) if 20<=p[0]<=80]
        for j in slots:
            ids[j]=1
        if len(slots)>1:
            continue
        a,_,_=patch(d,i,x,k,ids)
        trial.append(dict(pair=pair,target_slots=slots,forced_target_only_p04=int(np.count_nonzero(a)),
                          target_sector_p04=int(np.count_nonzero(a[native])),
                          diagnostic="fixed original allocator; publication disabled"))
    write(loc/"upper_left_patch_eligibility_counterfactual.csv",trial)
    fig,ax=plt.subplots(2,2,figsize=(11,7),layout="constrained")
    for p,axes in zip(FOCUS,ax.flat):
        f=loc/f"Pair{p:03d}_target_search.npz"
        with np.load(f) as z:
            maps=z["maps"]
            axes.imshow(maps[0],origin="lower",aspect="auto",cmap="magma",vmin=0,vmax=.13,
                        extent=(z["radius"][0],z["radius"][-1],z["pa"][0],z["pa"][-1]))
            axes.set(title=f"Pair {p} native O0/C2 score, PA 20–80°",xlabel="Radius px",ylabel="PA")
    fig.savefig(loc/"target_native_search.png",dpi=110)
    plt.close(fig)


def seal(root):
    entries=sorted(p for p in root.rglob("*") if p.is_file())
    with (root/"artifacts.sha256").open("x") as f:
        for p in entries:
            f.write(f"{d29.raw.sha(p)}  {p.relative_to(root)}\n")


def main():
    p=argparse.ArgumentParser()
    p.add_argument("stage",choices=("summary","extras","seal"))
    p.add_argument("--run-id",default="v01")
    a=p.parse_args()
    {"summary":summary,"extras":extras,"seal":seal}[a.stage](OUT/a.run_id)


if __name__=="__main__":
    main()
