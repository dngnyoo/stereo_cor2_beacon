"""P6-D2a: freeze full-period QC-eligible anchor timeline and audit coverage."""
import argparse
import hashlib
import json
from pathlib import Path
from cme_pipeline.core.stage_lineage import StageArtifacts
import pandas as pd

def stamp(x): return pd.to_datetime(x,utc=True,format="mixed")
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs",type=Path,required=True)
    p.add_argument("--rd-pairs",type=Path,required=True)
    p.add_argument("--reconciled",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    if a.out.exists(): raise FileExistsError(a.out)
    inputs={}
    def read(p,**kw):
        inputs[str(p)]=sha(p)
        return pd.read_csv(p,**kw)
    rd=read(a.rd_pairs)
    rd["stamp"]=stamp(rd.end_time)
    if len(rd)!=296807 or rd.stamp.duplicated().any(): raise ValueError("Frozen RD mismatch")
    pieces=[]; summaries=[]
    for year in range(2007,2027):
        run=a.runs/f"e12_{year}_identity_002"
        tracking=StageArtifacts(run,"tracking")
        detection=StageArtifacts(run,"detection")
        stage=tracking.historical_tracking_path("tracking_observation_manifest")
        qc=detection.path("frame_qc")
        x=read(stage); q=read(qc)
        x["stamp"]=stamp(x.end_time); q["stamp"]=stamp(q.end_time)
        for t in (x,q):
            flags=t.usable_detection.astype(str).str.lower()
            if not flags.isin(["true","false"]).all() or t.pair_index.duplicated().any() or t.stamp.duplicated().any(): raise ValueError("Invalid QC manifest")
            t["usable_detection"]=flags.eq("true")
        check=x[["pair_index","stamp","usable_detection"]].merge(q[["pair_index","stamp","usable_detection"]],on=["pair_index","stamp"],how="outer",indicator=True,suffixes=("_track","_qc"),validate="one_to_one")
        if not check._merge.eq("both").all() or not check.usable_detection_track.eq(check.usable_detection_qc).all(): raise ValueError(f"QC/tracking mismatch {year}")
        v=x[x.stamp.dt.year.eq(year)].copy()
        exp=rd[rd.stamp.dt.year.eq(year)]
        if set(v.stamp)!=set(exp.stamp): raise ValueError(f"RD date mismatch {year}")
        # Verify both catalog geometry timelines against the shared tracking manifest.
        for method in ("identity","r1"):
            catalog=StageArtifacts(a.runs/f"e12_{year}_{method}_002","catalog")
            gp=catalog.path("observation_geometry")
            g=read(gp); g["stamp"]=stamp(g.end_time)
            cmp=x[["pair_index","stamp"]].merge(g[["pair_index","stamp"]],on=["pair_index","stamp"],how="outer",indicator=True,validate="one_to_one")
            if not cmp._merge.eq("both").all(): raise ValueError(f"Geometry mismatch {year} {method}")
        v["run_year"]=year
        v=v.rename(columns={"pair_index":"source_pair_index"})
        pieces.append(v)
        summaries.append(dict(year=year,all_rd=len(v),usable=int(v.usable_detection.sum()),excluded=int((~v.usable_detection).sum()),warmup=len(x)-len(v)))
    full=pd.concat(pieces,ignore_index=True).sort_values("stamp").reset_index(drop=True)
    if len(full)!=len(rd) or full.stamp.duplicated().any(): raise ValueError("Global RD mismatch")
    full["pair_index"]=range(len(full))
    eligible=full[full.usable_detection].copy()
    for method in ("identity","r1"):
        f=read(a.reconciled/f"{method}_evaluation_frames.csv")
        fs=stamp(f.timestamp)
        if not fs.isin(full.stamp).all(): raise ValueError(f"Unknown detection timestamp {method}")
        print(method,"frame rows outside eligible QC:",int((~fs.isin(eligible.stamp)).sum()))
    a.out.mkdir(parents=True,exist_ok=False)
    full.to_csv(a.out/"all_rd_manifest.csv",index=False)
    eligible.to_csv(a.out/"eligible_rd_manifest.csv",index=False)
    s=pd.DataFrame(summaries)
    s.to_csv(a.out/"annual_qc_summary.csv",index=False)
    (a.out/"provenance.json").write_text(json.dumps({"inputs":inputs,"outputs":{p.name:sha(p) for p in a.out.glob("*.csv")},"policy":"Identity shared upstream tracking QC; calendar evaluation year only; global pair_index assigned by unique RD end timestamp; annual local index retained."},indent=2)+"\n")
    print(s.to_string(index=False))
    print("TOTAL",s[["all_rd","usable","excluded","warmup"]].sum().to_dict())
    print("P6-D2a COMPLETED",a.out)
if __name__=="__main__": main()
