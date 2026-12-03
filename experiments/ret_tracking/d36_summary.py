"""Summarize D36 candidate decisions, containment and fixed C2 outcomes."""
import argparse

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from experiments.ret_tracking.d29_review import ref
from experiments.ret_tracking.d33_inputs import load, records, d29
from experiments.ret_tracking.d35_audit import area
from experiments.ret_tracking.d36_fit import METHODS, support
from experiments.ret_tracking.run_d31 import frame_at, write
from experiments.ret_tracking.run_d36 import OUT


def summarize(root, day):
    loc = root/day
    out = loc/"diagnostics"
    out.mkdir()
    d,rad,_,_,_ = load(day,"B2-100")
    rd = ref.d19.d18.Inputs(day)
    fits = pd.read_csv(loc/"fitting/fit_summary.csv")
    track = pd.read_csv(loc/"tracking/frames.csv")
    models = {(a["mode"],a["frame"]):a["model"] for a in records(loc/"fitting/models.jsonl.gz")}
    focus = records(loc/"fitting/search.jsonl.gz")
    actual = records(loc/"tracking/decisions.jsonl.gz")
    footprint = area(rd.geometry.patch_pa)
    with np.load(loc/"tracking/ownership.npz") as f:
        masks = {m:(f["online"][j],f["pending"][j],f["delayed"][j]) for j,m in enumerate(f["methods"])}
    valid = np.array([bool(d.accepted[i] and d.valid[i].any()) for i in range(len(d.pairs))])
    focus_rows = []
    candidate_rows = []
    step_rows = []
    width_rows = []
    paired = []
    histories = {}
    for h in focus:
        histories[h["mode"],h["frame"]] = h
        for a in h.get("attempts",[]):
            candidate_rows.append(dict(mode=h["mode"],pair=h["pair"],**a))
        for s in h.get("history",[]):
            avail = np.asarray(s["available"])
            res = np.asarray(s["residual"])
            step_rows.append(dict(mode=h["mode"],pair=h["pair"],k=s["k"],b=s["background"],
                available=int(avail.sum()),wedge_available=int((avail&area(d.pa)).sum()),
                wedge_positive=float(np.maximum(res[area(d.pa)&avail],0).sum()),
                positive=float(np.maximum(res[avail],0).sum())))
    write(out/"sequential_candidates.csv",candidate_rows)
    write(out/"sequential_steps.csv",step_rows)
    metrics = []
    for (raw,i),row in models.items():
        mode = raw.replace("O0","E0")
        h = histories.get((mode,i),{})
        x,k,_,f = frame_at(d,i,row)
        b = row["background"]
        zone = h.get("masks") or []
        rule = METHODS.get(mode,("none",0))[0]
        masks_at_i = np.array(zone if zone else [support(q,b,d.pa,rule) for q in f.params],dtype=bool)
        for j,(pa,sigma,a) in enumerate(f.params):
            w = sigma*np.sqrt(2*np.log(a/b)) if 0<b<a else np.inf if b==0 and a>0 else 0.
            width_rows.append(dict(pair=row["pair"],mode=mode,component=j,pa=pa,sigma=sigma,amplitude=a,
                b=b,a_over_b=(a/b if b>0 else np.inf),half_width=w,excluded=int(masks_at_i[j].sum()),
                effective_remaining=int(d.valid[i].any(axis=1).sum()-(masks_at_i.any(axis=0)&d.valid[i].any(axis=1)).sum()),
                owned=row["mass"][j],excludes_old_narrow_at_118=bool(masks_at_i[j,118]),
                excludes_old_target_at_36=bool(masks_at_i[j,36])))
        for j in range(len(f.q)):
            for k0 in range(j):
                m = float(np.minimum(f.q[j],f.q[k0]).sum())
                den = min(float(f.q[j].sum()),float(f.q[k0].sum()))
                paired.append(dict(mode=mode,pair=row["pair"],a=k0,b=j,q_containment=m/den if den else 0,
                    support_overlap=int((masks_at_i[j]&masks_at_i[k0]).sum()),
                    reverse_center=bool(masks_at_i[j,int(round(f.params[k0,0]))%360])))
        obs = np.where(d.valid[i],d.evidence[i],0.)
        q = float(f.q.sum())
        weights = d29.model(row["parameters"],b,d.projection[i],d.pa)
        bg = float((weights["bg"][:,None]*obs).sum())
        metrics.append(dict(mode=mode,pair=row["pair"],q=q,background_q=bg,
            unexplained_q=float(obs.sum())-q-bg))
    write(out/"effective_width_summary.csv",width_rows)
    write(out/"reverse_containment.csv",paired)
    write(out/"evidence_budget.csv",metrics)
    for a in actual:
        m,i,pair = a["mode"],a["frame"],a["pair"]
        if day!="20101212" or not 30<=pair<=50:
            continue
        x,k,_,f = frame_at(d,i,models[m,i])
        s,p,t = masks[m]
        for region, use, patch in (("upper_left",area(d.pa),footprint),
                                   ("main",(d.pa>=90)&(d.pa<=150),(rd.geometry.patch_pa>=90)&(rd.geometry.patch_pa<=150))):
            slots = [j for j,q in enumerate(f.params) if use[int(round(q[0]))%360]]
            obs = [o for o in a["objects"] if o["component"] in slots]
            trials = [h for h in a["trials"] if h["component"] in slots]
            focus_rows.append(dict(mode=m,pair=pair,region=region,k=len(slots),
                cpa=[f.params[j,0] for j in slots],sigma=[f.params[j,1] for j in slots],
                q=float(f.q[:,use].sum()),science=int((s[i][patch]>0).sum()),
                pending=int((p[i][patch]>0).sum()),delayed=int((t[i][patch]>0).sum()),
                tracks=[o["track"] for o in obs],state=[o["state"] for o in obs],
                witness=[o["support"] for o in obs],s2=[h["s2"] for h in trials],
                absolute=[h["absolute"] for h in trials],reason=[h["reason"] for h in trials]))
    if focus_rows:
        write(out/"upper_left_stage_audit.csv",focus_rows)
    t = track[track.target & track.valid].groupby("mode")[["births","scientific","pending","delayed","residual_mass"]].sum()
    t.index = t.index.str.replace("O0","E0")
    a = fits[fits.target & valid[fits.frame]].groupby("mode").agg(
        frames=("k","size"),total_k=("k","sum"),mean_r=("r","mean"),mean_bg=("background","mean"),
        wedge_components=("wedge_components","sum"),wedge_q=("wedge_q","sum"),
        median_seconds=("seconds","median"),p95_seconds=("seconds",lambda v:v.quantile(.95)),
        max_seconds=("seconds","max"))
    a.join(t).to_csv(out/"tracking_summary.csv")
    fig, axes = plt.subplots(1,3,figsize=(11,3.5),layout="constrained")
    for names,label in ((["E3","E4","E5","E6","E7"],"Sequential G>B"),
                        (["E0","F3-0.005","F3-0.003","F3-0.001","F3-0"],"Joint F3")):
        for ax,metric in zip(axes,("total_k","mean_r","wedge_components")):
            ax.plot([.01,.005,.003,.001,0.],a.loc[names,metric],marker="o",label=label)
            ax.set(xlabel="α",title=metric)
            ax.legend(fontsize=7)
    fig.savefig(out/"count_penalty_ablation.png",dpi=120)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--date",required=True)
    parser.add_argument("--run-id",default="v01")
    args = parser.parse_args()
    summarize(OUT/args.run_id,args.date)
