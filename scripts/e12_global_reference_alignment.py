"""P6-D2b: common reference alignment on frozen QC-eligible RD anchors.

Reuse legacy 60 s, report-union and liftoff-window semantics. Since RD anchors
are more than twice the tolerance apart, independent nearest reports are
exactly the maximum-cardinality/minimum-offset assignment. Fail otherwise.
"""
import argparse
import hashlib
import json
import re
from pathlib import Path
import numpy as np
import pandas as pd
from cme_pipeline.stages.validation.inter_catalog_spatial_agreement import seeds_frames, convert_height_origin

TOL=60
NS=10**9
NAMES=("SEEDS","MVCC","CACTus")

def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def times(x): return pd.to_datetime(x,utc=True,format="mixed")
def ns(x): return x.to_numpy(dtype="datetime64[ns]").astype("int64")
def day(x): return x.dt.strftime("%Y-%m-%d")

def align_reports(anchors, reports, available):
    """Return legacy anchor policies and unique matched report timestamps."""
    aa=ns(anchors.stamp)
    if len(aa)>1 and np.any(np.diff(aa)<=2*TOL*NS):
        raise ValueError("Overlapping anchor tolerance windows; component assignment required")
    rr=np.sort(np.unique(ns(reports.stamp)))
    selected=np.full(len(aa),-1,dtype=np.int64)
    delta=np.full(len(aa),np.nan)
    if len(rr):
        pos=np.searchsorted(rr,aa)
        lo=np.maximum(pos-1,0); hi=np.minimum(pos,len(rr)-1)
        dl=np.abs(aa-rr[lo]); dh=np.abs(aa-rr[hi])
        j=np.where(dl<=dh,lo,hi)
        dt=np.abs(aa-rr[j])/NS
        ok=(dt<=TOL)&available
        selected[ok]=j[ok]; delta[ok]=dt[ok]
    good=selected>=0
    if len(np.unique(selected[good]))!=good.sum(): raise ValueError("Report reuse")
    policy=np.where(~available,"UNKNOWN",np.where(good,"ALIGNED","ASSUMED_REPORT_ABSENT"))
    result=pd.DataFrame(dict(pair_index=anchors.pair_index,anchor_stamp=anchors.stamp,policy=policy,delta_sec=delta))
    stamps=np.full(len(aa),np.datetime64("NaT","ns"),dtype="datetime64[ns]")
    stamps[good]=rr[selected[good]].astype("datetime64[ns]")
    result["reference_stamp"]=pd.to_datetime(stamps,utc=True)
    return result

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--anchors",type=Path,required=True)
    p.add_argument("--external",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    if a.out.exists(): raise FileExistsError(a.out)
    inputs={}
    def read(p,**kw):
        inputs[str(p)]=sha(p)
        return pd.read_csv(p,low_memory=False,**kw)
    anchors=read(a.anchors/"eligible_rd_manifest.csv")
    anchors["stamp"]=times(anchors.stamp)
    anchors=anchors.sort_values("stamp").reset_index(drop=True)
    if len(anchors)!=289878 or anchors.pair_index.duplicated().any() or anchors.stamp.duplicated().any(): raise ValueError("Anchor mismatch")
    if not anchors.usable_detection.astype(str).str.lower().eq("true").all(): raise ValueError("Ineligible anchor")
    detail=a.external/"normalized_details_002"
    d=read(a.external/"common_catalog_001/daily_availability.csv",dtype={"date":str})
    status=read(detail/"parse_status.csv",dtype={"date":str})
    if d.date.duplicated().any(): raise ValueError("Duplicate coverage date")
    coverage={
        "SEEDS":d.seeds_monthly_status.eq("PARSED")&d.seeds_images.gt(0),
        "MVCC":d.mvcc_monthly_status.eq("PARSED"),
        "CACTus":d.cactus_monthly_status.eq("PARSED")}
    issues=[]
    # Known incomplete reference days are not silently interpreted as no CME.
    for name,cat,kind in [("SEEDS","seeds","detail"),("MVCC","mvcc","morphology")]:
        s=status[status.catalog.eq(cat)&status.kind.eq(kind)].copy()
        partial=s.get("partial_morphology",pd.Series(False,index=s.index)).astype(str).str.lower().eq("true")
        bad=s[~s.status.eq("PARSED")|partial]
        inv=None
        if name=="MVCC":
            inv=read(a.external/"mvcc_recovery_001/inventory_20070101_20261128.csv",dtype={"date":str}).set_index(["date","asset"])
        for row in bad.itertuples():
            dates={pd.to_datetime(str(row.date),format="%Y%m%d").strftime("%Y-%m-%d")}
            if inv is not None and (row.date,row.asset) in inv.index:
                rec=inv.loc[(row.date,row.asset)]
                if rec.status=="RAW_ACQUIRED":
                    path=Path(rec.path)
                    digest=sha(path)
                    if digest!=rec.sha256: raise ValueError("Incomplete source hash mismatch")
                    inputs[str(path)]=digest
                    # Conservative: all explicit observation dates in affected file,
                    # including STB if present, to avoid assuming missing STA reports.
                    for token in re.findall(r"(?m)^\\s*(\\d{8})(?:_\\d{6}|\\s)",path.read_text(errors="replace")):
                        t=pd.to_datetime(token,format="%Y%m%d",errors="coerce")
                        if pd.notna(t): dates.add(t.strftime("%Y-%m-%d"))
            for dt in dates:
                issues.append(dict(catalog=name,date=dt,asset=row.asset,reason="PARTIAL_MORPHOLOGY" if row.status=="PARSED" else row.status))
    issue=pd.DataFrame(issues,columns=["catalog","date","asset","reason"])
    for name in NAMES:
        d[name+"_base_available"]=coverage[name]
        d[name+"_partial"]=d.date.isin(issue.loc[issue.catalog.eq(name),"date"])
        d[name+"_available"]=coverage[name]&~d[name+"_partial"]
    d["eligible_rd"]=d.date.map(day(anchors.stamp).value_counts()).fillna(0).astype(int)
    ad=day(anchors.stamp)
    aligned=[]; geometry=[]; duplicate_audit=[]
    for name in ("SEEDS","MVCC"):
        path=detail/("seeds_frames.csv" if name=="SEEDS" else "mvcc_frames.csv")
        if name=="SEEDS":
            inputs[str(path)]=sha(path)
            x=seeds_frames(path)
        else:
            x=read(path)
            x=x.assign(id=x.catalog_event_id.astype(str),stamp=times(x.timestamp_utc),cpa=x.cpa_deg,width=x.angular_width_deg,height=x.front_rsun)
        x=convert_height_origin(x,"center")
        ambiguous=set()
        if name=="SEEDS":
            duplicate=x[x.duplicated(["id","stamp"],keep=False)]
            drop=[]
            for _, group in duplicate.groupby(["id","stamp"],sort=False):
                if group.source_filename.nunique()!=1: raise ValueError("Cross-file SEEDS identity collision")
                identical=len(group[["cpa","width","height"]].drop_duplicates())==1
                removed=list(group.index[1:] if identical else group.index)
                drop.extend(removed)
                if not identical: ambiguous.add(group.stamp.iloc[0])
                for idx,row in group.iterrows():
                    duplicate_audit.append(dict(row,reason="IDENTICAL_EVALUATION_GEOMETRY" if identical else "AMBIGUOUS_GEOMETRY",removed=idx in removed))
            x=x.drop(index=drop)
            print("SEEDS duplicate geometry rows removed:",len(drop),"ambiguous timestamps:",len(ambiguous),flush=True)
        if x.stamp.isna().any() or x.duplicated(["id","stamp"]).any(): raise ValueError("Duplicate or missing reference timestamp "+name)
        avail=ad.isin(d.loc[d[name+"_available"],"date"]).to_numpy(copy=True)
        if ambiguous:
            aa=ns(anchors.stamp)
            for t in ambiguous:
                lo=np.searchsorted(aa,t.value-TOL*NS,"left")
                hi=np.searchsorted(aa,t.value+TOL*NS,"right")
                avail[lo:hi]=False
        z=align_reports(anchors,x,avail)
        z["catalog"]=name
        g=z[z.policy.eq("ALIGNED")][["pair_index","reference_stamp"]].merge(x[["id","stamp","cpa","width","height"]],left_on="reference_stamp",right_on="stamp",validate="one_to_many")
        geometry.append(g[["pair_index","id","cpa","width","height"]].assign(catalog=name))
        aligned.append(z)
        print(name,z.policy.value_counts().to_dict(),"geometry rows",len(g),flush=True)
    c=read(a.external/"normalized_audit_001/cactus_raw_rows.csv")
    c=c[c.event_type.eq("CME")&~c.duplicate_after_first.astype(str).str.lower().eq("true")].copy()
    c["start"]=times(c.onset_utc)
    duration=pd.to_numeric(c.liftoff_duration_hours)
    if c.start.isna().any() or not np.isfinite(duration).all() or duration.lt(0).any(): raise ValueError("Invalid CACTus duration")
    c["end"]=c.start+pd.to_timedelta(duration,unit="h")
    aa=ns(anchors.stamp)
    avail=ad.isin(d.loc[d.CACTus_available,"date"]).to_numpy()
    rows=[]
    for row in c.itertuples():
        lo=np.searchsorted(aa,row.start.value-TOL*NS,"left")
        hi=np.searchsorted(aa,row.end.value+TOL*NS,"right")
        for i in range(lo,hi):
            if avail[i]:
                rows.append(dict(pair_index=int(anchors.pair_index.iloc[i]),id=row.source_record_id,cpa=row.cpa_deg,width=row.angular_width_deg,height=np.nan,catalog="CACTus"))
    geometry.append(pd.DataFrame(rows,columns=["pair_index","id","cpa","width","height","catalog"]))
    aligned.append(pd.DataFrame(dict(pair_index=anchors.pair_index,anchor_stamp=anchors.stamp,policy=np.where(avail,"LIFTOFF_WINDOW_PROXY","UNKNOWN"),delta_sec=np.nan,reference_stamp=pd.NaT,catalog="CACTus")))
    z=pd.concat(aligned,ignore_index=True)
    g=pd.concat(geometry,ignore_index=True)
    if z.duplicated(["pair_index","catalog"]).any() or g.duplicated(["pair_index","catalog","id"]).any(): raise ValueError("Duplicate anchor geometry")
    z["events"]=pd.MultiIndex.from_frame(z[["pair_index","catalog"]]).map(g.groupby(["pair_index","catalog"]).size()).fillna(0).astype(int)
    if z.loc[z.policy.eq("UNKNOWN"),"events"].ne(0).any(): raise ValueError("Unavailable anchor has geometry")
    a.out.mkdir(parents=True,exist_ok=False)
    tables={"seeds_duplicate_geometry_audit.csv":pd.DataFrame(duplicate_audit),"reference_availability.csv":d,"reference_coverage_issues.csv":issue,"reference_anchor_alignment.csv":z,"reference_anchor_geometry.csv":g,"alignment_summary.csv":z.groupby(["catalog","policy"]).agg(anchors=("pair_index","size"),geometry_rows=("events","sum")).reset_index()}
    for name,t in tables.items(): t.to_csv(a.out/name,index=False)
    (a.out/"provenance.json").write_text(json.dumps(dict(inputs=inputs,outputs={name:sha(a.out/name) for name in tables},settings=dict(tolerance_sec=TOL,absence_policy="report-union",rmin=2.7,rmax=15,height_origin="center"),limitations="Monthly CACTus/MVCC availability is a proxy; SEEDS requires positive daily image count. Known incomplete source dates excluded conservatively. Identical SEEDS evaluation geometry deduplicated; ambiguous duplicate geometry excluded and nearby anchors marked UNKNOWN. CACTus closed liftoff interval padded by 60 s, not visibility. No source report reuse. Nonempty reported geometry retained without speed filters."),indent=2)+"\n")
    print(tables["alignment_summary.csv"].to_string(index=False))
    print("P6-D2b COMPLETED",a.out)
if __name__=="__main__": main()
