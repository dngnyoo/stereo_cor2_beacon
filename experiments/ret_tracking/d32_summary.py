"""Independent parity, boundary metrics, and sealing of D32 outputs."""
import argparse
import json

import numpy as np
import pandas as pd

from experiments.ret_tracking.run_d31 import write
from experiments.ret_tracking.d32_initial import OUT,D31,POLICIES,STATIC,FIELDS,splice,d29,records
from experiments.ret_tracking.run_d32 import FOCUS


def summarize(root):
    summaries=[]; verified=[]; boundary=[]; gaussians=[]
    from pathlib import Path
    for day in d29.DAYS:
        loc=root/day
        table=pd.read_csv(loc/"rd_timetable.csv")
        if day=="20101212":
            frozen=Path("validation/frozen/20101212/experiments/01_d7_baseline_segmentation/results/00_manifest/01_rd_manifest.csv")
            q=pd.read_csv(frozen).rename(columns={"pair_index":"frozen"})
            both=[]
            for d in (table,q):
                for raw,new in (("start_utc" if d is table else "start_time","start_ns"),
                                ("end_utc" if d is table else "end_time","end_ns")):
                    d[new]=pd.to_datetime(d[raw],utc=True).dt.as_unit("ns").astype("int64")
                both.append(d)
            cross=both[0][["pair","start_ns","end_ns"]].merge(
                both[1][["frozen","start_ns","end_ns"]],on=["start_ns","end_ns"],validate="one_to_one")
            assert cross[cross.pair==33].frozen.item()==30
            cross.to_csv(root/"frozen_pair_crosswalk.csv",index=False)
        f=pd.read_csv(loc/"frames.csv")
        history=pd.read_csv(loc/"tracks.csv")
        fitrows=records(loc/"fits.jsonl.gz")
        models={(b,c):[r["model"] for r in fitrows if r["policy"]==b and r["cut"]==c]
                for b in POLICIES for c in (100,200)}
        flag=table["first"].to_numpy(bool)
        data,_,_,_,_,_,_,_=d29.prior.load(day)
        z={}
        for b,s in POLICIES.items():
            with np.load(STATIC/"v01"/day/s/"evidence.npz") as a:
                z[b]={k:a[k] for k in FIELDS}
        variants={b:splice(data,z["B0"],z[b],flag) if b!="B0" else data for b in POLICIES}
        for b in POLICIES:
            x=variants[b]
            equal=np.asarray(x.evidence).view(np.uint32)==np.asarray(data.evidence).view(np.uint32)
            exact=equal.all(axis=(1,2))
            assert np.all(exact[~flag])
            for cut in (100,200):
                base=models["B0",cut]
                current=models[b,cut]
                assert all(d29.base.fmt(base[i])==d29.base.fmt(current[i]) for i in np.flatnonzero(~flag))
                verified.append(dict(date=day,policy=b,cut=cut,all_frames=len(flag),reset_frames=int(flag.sum()),
                                    changed_frames=int((~exact).sum()),noninitial_evidence_bitwise=True,
                                    noninitial_fit_exact=True))
                if cut==100:
                    for i,row in enumerate(current):
                        if flag[i] or day=="20101212" and row["pair"] in FOCUS:
                            for j,(p,k,mass) in enumerate(zip(row["parameters"],row["keep"],row["mass"])):
                                gaussians.append(dict(date=day,policy=b,frame=i,pair=row["pair"],slot=j,keep=k,
                                    pa=p[0],sigma=p[1],amplitude=p[2],owned_mass=mass,background=row["background"]))
        for cut,g in ((100,"G1"),(200,"G2")):
            old=records(D31/day/g/"decisions.jsonl.gz")
            for m in ("M3","M4"):
                ref=records(loc/f"B0-{cut}-{m}_decisions.jsonl.gz")
                for a,b in zip(ref,old,strict=True):
                    assert a["pair"]==b["pair"] and a["utc"]==b["utc"]
                    assert all(d29.base.fmt(a[k])==d29.base.fmt(v) for k,v in b["methods"][m].items())
        with np.load(loc/"ownership.npz") as o:
            names=list(o["methods"])
            science=o["online"]
            pending=o["pending"]
            delayed=o["delayed"]
        assert not np.any((science>0)&(pending>0))
        for mode,d in f.groupby("mode"):
            b,cut,m=mode.split("-")
            cutoff=int(cut)
            a=d[d.target&d.available]
            orig=names.index(f"B0-{cut}-{m}")
            idx=names.index(mode)
            # Coverage changes are comparable despite a policy re-numbering track IDs.
            ground=science[orig][data.target]>0
            current=science[idx][data.target]>0
            rec={"date":day,"mode":mode,"policy":b,"cut":cutoff,"tracker":m,
                 "net_new_scientific_pixels_on_patch_grid":int((current&~ground).sum()),
                 "lost_scientific_pixels_on_patch_grid":int((ground&~current).sum()),
                 "different_delayed_patch_support":int(((delayed[orig][data.target]>0)!=(delayed[idx][data.target]>0)).sum())}
            rec.update({k:int(a[k].sum()) for k in ("birth","pending_p04","assigned","delayed_p04")})
            summaries.append(rec)
            for i in np.flatnonzero(flag):
                s=d[d.frame==i].iloc[0]
                t=table.iloc[i]
                r=history[(history["mode"]==mode)&history.initial_witness&history.witnesses.str.split(";").apply(
                           lambda a: str(t.pair) in a)]
                boundary.append(dict(date=day,mode=mode,pair=t.pair,utc=t.utc,target=t.target,
                    gap_minutes=t.rd_gap_min,source=POLICIES[b],gaussians=s.gaussians,
                    owned_mass=s.mass_total,positive_mass=s.evidence_mass,pending=s.pending_p04,confirmed=s.assigned,
                    later_births_using_initial=";".join(map(str,r.confirmation_pair)),birth_count=len(r)))
    write(root/"method_summary.csv",summaries)
    write(root/"noninitial_parity.csv",verified)
    write(root/"segment_boundary_comparison.csv",boundary)
    write(root/"gaussian_parameters.csv",gaussians)
    exact=[]
    for j in range(4):
        with np.load(STATIC/"v01"/"20101212"/f"S{j}-P/evidence.npz") as f:
            i=int(np.flatnonzero(f["utc_ns"]==1292131464006000000)[0])
            assert f["pair"][i]==33
            exact.append(dict(archive=f"S{j}-P",pair=int(f["pair"][i]),utc=int(f["utc_ns"][i]),
                positive_sum=float(np.nansum(f["evidence"][i])),outward_sum=float(np.nansum(f["outward"][i])),
                maximum_static_sum=float(np.nansum(f["static"][i])),peak=float(np.nanmax(f["evidence"][i])),
                peak_outward=float(np.nanmax(f["outward"][i])),peak_static=float(np.nanmax(f["static"][i])),
                pa_sum_peak=float(np.nanmax(f["pa_time_sum"][i])),
                trajectory_count=float(np.nanmax(f["trajectory_n_valid"][i])),
                effective_count=float(np.nanmax(f["n_eff"][i]))))
    write(root/"pair033_d23_numerical_audit.csv",exact)


def seal(root):
    entries=sorted(p for p in root.rglob("*") if p.is_file())
    with (root/"artifacts.sha256").open("x") as f:
        for p in entries:
            f.write(f"{d29.raw.sha(p)}  {p.relative_to(root)}\n")


def main():
    p=argparse.ArgumentParser()
    p.add_argument("stage",choices=("summary","seal"))
    p.add_argument("--run-id",default="v01")
    a=p.parse_args()
    (summarize if a.stage=="summary" else seal)(OUT/a.run_id)


if __name__=="__main__":
    main()
