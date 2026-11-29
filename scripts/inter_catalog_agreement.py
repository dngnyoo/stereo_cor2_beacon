"""Symmetric event-level agreement of independent COR2-A reference catalogs."""
from __future__ import annotations
import argparse
from datetime import date,timedelta
import json
import hashlib
from pathlib import Path
from itertools import combinations,product
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from scripts.validate_cactus import sector,merge_intervals,angular_iou
from cme_pipeline.external_reference_acquisition import prepare
from cme_pipeline.standard_external_validation_parent import references

NAMES=("SEEDS","CACTus","MVCC","Gottingen")
def normalize(name, paths):
    if name=="SEEDS":
        x=pd.read_csv(paths["seeds_frames_csv"])
        if x.empty:return []
        if {"DATE","TIME","PASTART","PAEND","parent_event_id"}.issubset(x):
            start=pd.to_numeric(x.PASTART); width=(pd.to_numeric(x.PAEND)-start)%360
            x=x.assign(id=x.parent_event_id,stamp=pd.to_datetime(x.DATE.astype(str)+" "+x.TIME.astype(str),utc=True),cpa=(start+width/2)%360,width=width)
        else:
            x=x[x.is_evaluable.astype(str).str.lower().eq("true")].copy()
            x=x.assign(id=x.parent_event_id,stamp=pd.to_datetime(x.seeds_timestamp,utc=True),cpa=x.seeds_bpa,width=x.seeds_width)
    elif name=="MVCC":
        x=pd.read_csv(paths["mvcc_frames_csv"])
        if x.empty:return []
        x=x.assign(id=x.catalog_event_id,stamp=pd.to_datetime(x.timestamp_utc,utc=True),cpa=x.cpa_deg,width=x.angular_width_deg)
    else:
        x=pd.read_csv(paths["cactus_events_csv"])
        x=x[x.event_type.eq("CME")].copy()
        x=x.assign(id=x.catalog_event_id,stamp=pd.to_datetime(x.onset_utc,utc=True),cpa=x.cpa_deg,width=x.angular_width_deg)
    if x.id.isna().any() or x.stamp.isna().any():
        raise ValueError("Missing event identity or timestamp")
    out=[]
    for ident,g in x.groupby("id",sort=True):
        if name=="CACTus" and len(g)!=1:raise ValueError("Duplicate CACTus event")
        if (pd.to_numeric(g.width)<=0).any():raise ValueError("Invalid angular width")
        intervals=merge_intervals([v for r in g.itertuples() for v in sector(r.cpa,r.width)])
        out.append(dict(id=str(ident),start=g.stamp.min(),end=g.stamp.max(),intervals=intervals,frames=len(g),pa=float(g.sort_values("stamp").iloc[0].cpa)%360))
    return out

def load_gottingen(path, *, include_multi=False, audit=None):
    """Best-of export, retaining ambiguous PA and time records in the audit."""
    import re
    x=pd.read_csv(path,dtype=str)
    required={"no","date","time_a","PA_a"}
    if not required.issubset(x):raise ValueError("Missing Göttingen columns")
    if x["no"].isna().any() or x["no"].duplicated().any():raise ValueError("Missing or duplicate Göttingen IDs")
    out=[]
    for row in x.to_dict("records"):
        ident="UGOE_"+str(row["no"])
        time=str(row["time_a"]).strip()
        raw=str(row["PA_a"]).strip()
        status="SINGLE_PA"
        # Legend documents next-day suffix for B only, not A. Do not infer A date.
        if pd.isna(row["time_a"]) or pd.isna(row["PA_a"]) or time in ("","*","-","--","n/a") or raw in ("","*","-","--","n/a"):
            status="MISSING_A"
        elif not re.fullmatch(r"\d{2}:\d{2}:\d{2}",time):
            status="AMBIGUOUS_A_TIME"
        else:
            values=tuple(float(v) for v in raw.split("/"))
            if not np.isfinite(values).all() or any(not 0<=v<=360 for v in values):raise ValueError("Invalid PA_a")
            stamp=pd.to_datetime(str(row["date"])+" "+time,utc=True,errors="raise")
            if not pd.Timestamp("2007-01-01",tz="UTC")<=stamp<pd.Timestamp("2012-01-01",tz="UTC"):raise ValueError("Outside Göttingen coverage")
            status="MULTI_PA" if len(values)>1 else "SINGLE_PA"
            if status=="SINGLE_PA" or include_multi:
                out.append(dict(id=ident,start=stamp,end=stamp,intervals=None,frames=1,pa=values[0]%360,pa_values=tuple(v%360 for v in values)))
        if audit is not None:
            audit.append(dict(id=ident,date=row["date"],time_a=time,PA_a=raw,status=status))
    return out

def compare_pa(a,b,tolerance_min,max_pa_deg):
    """Shared time/PA matching. Maximize cardinality then minimize normalized discrepancy."""
    if not np.isfinite([tolerance_min,max_pa_deg]).all() or tolerance_min<=0 or not 0<max_pa_deg<=180:
        raise ValueError("Invalid time/PA thresholds")
    w=np.zeros((len(a),len(b)))
    rows=[]
    for i,x in enumerate(a):
        for j,y in enumerate(b):
            dt=abs((x["start"]-y["start"]).total_seconds())/60
            if dt>tolerance_min:continue
            dp=min(abs((u-v+180)%360-180) for u in x.get("pa_values",(x["pa"],)) for v in y.get("pa_values",(y["pa"],)))
            eligible=dp<=max_pa_deg
            if eligible:w[i,j]=min(len(a),len(b))+1-(dt/tolerance_min+dp/max_pa_deg)/2
            rows.append(dict(event_a=x["id"],event_b=y["id"],onset_delta_min=dt,signed_delta_min=(y["start"]-x["start"]).total_seconds()/60,pa_delta_deg=dp,eligible=eligible,matched=False))
    chosen=set()
    if w.size:
        rr,cc=linear_sum_assignment(-w)
        chosen={(a[i]["id"],b[j]["id"]) for i,j in zip(rr,cc) if w[i,j]>0}
    for r in rows:r["matched"]=(r["event_a"],r["event_b"]) in chosen
    n=len(chosen); selected=[r for r in rows if r["matched"]]
    return rows,dict(events_a=len(a),events_b=len(b),matched=n,unmatched_a=len(a)-n,unmatched_b=len(b)-n,
        agreement_dice=2*n/(len(a)+len(b)) if len(a)+len(b) else None,
        matched_fraction_a=n/len(a) if a else None,matched_fraction_b=n/len(b) if b else None,
        mean_pa_delta_deg=float(np.mean([r["pa_delta_deg"] for r in selected])) if n else None,
        mean_onset_delta_min=float(np.mean([r["onset_delta_min"] for r in selected])) if n else None)

def compare(a,b,tolerance_min,min_iou):
    if tolerance_min<0 or not 0<=min_iou<=1:raise ValueError("Invalid thresholds")
    w=np.zeros((len(a),len(b)))
    rows=[]
    for i,x in enumerate(a):
        for j,y in enumerate(b):
            delta=abs((x["start"]-y["start"]).total_seconds())/60
            if delta>tolerance_min:continue
            score=angular_iou(x["intervals"],y["intervals"])
            eligible=score>0 and score>=min_iou
            if eligible:w[i,j]=score
            rows.append(dict(event_a=x["id"],event_b=y["id"],start_a=str(x["start"]),start_b=str(y["start"]),onset_delta_min=delta,signed_delta_min=(y["start"]-x["start"]).total_seconds()/60,angular_iou=score,eligible=eligible,matched=False))
    chosen=set()
    if w.size:
        rr,cc=linear_sum_assignment(-w)
        chosen={(a[i]["id"],b[j]["id"]) for i,j in zip(rr,cc) if w[i,j]>0}
    for row in rows:row["matched"]=(row["event_a"],row["event_b"]) in chosen
    n=len(chosen); values=[r["angular_iou"] for r in rows if r["matched"]]
    summary=dict(events_a=len(a),events_b=len(b),matched=n,unmatched_a=len(a)-n,unmatched_b=len(b)-n,
        agreement_dice=2*n/(len(a)+len(b)) if len(a)+len(b) else None,
        mean_matched_iou=float(np.mean(values)) if values else None,
        median_matched_iou=float(np.median(values)) if values else None)
    return rows,summary

def dates(a,b):
    start=date.fromisoformat(a);end=date.fromisoformat(b)
    if end<start:raise ValueError("Invalid date range")
    return [(start+timedelta(days=i)).strftime("%Y%m%d") for i in range((end-start).days+1)]

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--start",required=True)
    p.add_argument("--end",required=True)
    p.add_argument("--cache-root",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--tolerance-min",type=float,nargs="+",default=[30,60,120,180,240,360])
    p.add_argument("--min-iou",type=float,nargs="+",default=[.1,.3,.5])
    p.add_argument("--gottingen-csv",type=Path,help="Verified Best-of CME export with no,date,time_a,PA_a")
    p.add_argument("--gottingen-start",help="First date verified covered by supplied export (YYYY-MM-DD)")
    p.add_argument("--gottingen-end",help="Last date verified covered by supplied export (YYYY-MM-DD)")
    p.add_argument("--max-pa-deg",type=float,nargs="+",default=[15,30,45])
    p.add_argument("--common-all",action="store_true",help="Restrict all pairs to dates available in all four catalogs")
    a=p.parse_args()
    if a.gottingen_csv and not (a.gottingen_start and a.gottingen_end):p.error("Specify verified export date scope")
    got_audit=[]
    got=load_gottingen(a.gottingen_csv,include_multi=True,audit=got_audit) if a.gottingen_csv else []
    scope=set(dates(a.gottingen_start,a.gottingen_end)) if a.gottingen_csv else set()
    days=dates(a.start,a.end)
    a.output.mkdir(parents=True,exist_ok=False)
    if a.gottingen_csv:pd.DataFrame(got_audit).to_csv(a.output/"gottingen_input_audit.csv",index=False)
    settings={"acquisition":{"mode":"auto","reuse_existing":True,"cache_root":str(a.cache_root.resolve())}}
    inventory=[]; normalized={n:{} for n in NAMES}; availability={}
    # Daily catalog acquisition, with full month CACTus cached once by existing loader.
    for day in days:
        for name in NAMES:
            try:
                if name=="Gottingen":
                    if day not in scope or not "20070101"<=day<="20111231":raise FileNotFoundError("No verified Göttingen export coverage")
                    events=[e for e in got if e["start"].strftime("%Y%m%d")==day]
                    normalized[name].update({e["id"]:e for e in events})
                    availability[name,day]=True
                    inventory.append(dict(date=day,catalog=name,status="AVAILABLE",events=len(events),sources=json.dumps({"path":str(a.gottingen_csv.resolve()),"sha256":hashlib.sha256(a.gottingen_csv.read_bytes()).hexdigest()})))
                    continue
                effective,acq=prepare(name,day,settings)
                paths,reason=references(effective,name,day)
                if paths is None or acq["status"] in ("SOURCE_UNAVAILABLE","ACQUISITION_FAILED"):
                    raise FileNotFoundError(reason or acq.get("reason",acq["status"]))
                events=normalize(name,paths)
                # CACTus monthly source is filtered to onset date. Other catalogs
                # are assigned by earliest measured frame, not physical launch.
                events=[e for e in events if e["start"].strftime("%Y%m%d")==day]
                for e in events:
                    if e["id"] in normalized[name]:raise ValueError("Duplicate event across days")
                normalized[name].update({e["id"]:e for e in events})
                availability[name,day]=True
                inventory.append(dict(date=day,catalog=name,status="AVAILABLE",events=len(events),sources=json.dumps({k:{"path":str(v),"sha256":hashlib.sha256(v.read_bytes()).hexdigest()} for k,v in paths.items()})))
            except Exception as exc:
                availability[name,day]=False
                inventory.append(dict(date=day,catalog=name,status="UNAVAILABLE_OR_FAILED",reason=str(exc)))
        pd.DataFrame(inventory).to_csv(a.output/"availability.csv",index=False)
        print("ACQUIRED",day,flush=True)
    summaries=[];all_pairs=[];pa_summary=[];pa_pairs=[]
    for left,right in combinations(NAMES,2):
        common={d for d in days if all(availability[n,d] for n in (NAMES if a.common_all else (left,right)))}
        aa=[e for e in normalized[left].values() if e["start"].strftime("%Y%m%d") in common]
        bb=[e for e in normalized[right].values() if e["start"].strftime("%Y%m%d") in common]
        policies=("strict_single_pa","multi_pa_sensitivity") if "Gottingen" in (left,right) else ("standard",)
        for policy in policies:
            sa=[e for e in aa if policy!="strict_single_pa" or len(e.get("pa_values",(e["pa"],)))==1]
            sb=[e for e in bb if policy!="strict_single_pa" or len(e.get("pa_values",(e["pa"],)))==1]
            for tol,cut in product(a.tolerance_min,a.max_pa_deg):
                row=dict(catalog_a=left,catalog_b=right,pa_policy=policy,tolerance_min=tol,max_pa_deg=cut,common_days=len(common))
                if not common:pa_summary.append(dict(row,status="NO_COMMON_COVERAGE"));continue
                pairs,summary=compare_pa(sa,sb,tol,cut)
                pa_summary.append(dict(row,status="COMPLETED",**summary))
                pa_pairs.extend(dict(row,**r) for r in pairs)
        for tol,cut in product(a.tolerance_min,a.min_iou):
            row=dict(catalog_a=left,catalog_b=right,tolerance_min=tol,min_iou=cut,common_days=len(common))
            if "Gottingen" in (left,right):
                summaries.append(dict(row,status="ANGULAR_WIDTH_UNAVAILABLE"));continue
            if not common:
                summaries.append(dict(row,status="NO_COMMON_COVERAGE"));continue
            pairs,summary=compare(aa,bb,tol,cut)
            summaries.append(dict(row,status="COMPLETED",**summary))
            all_pairs.extend(dict(row,**r) for r in pairs)
    pd.DataFrame(pa_summary).to_csv(a.output/"time_pa_summary.csv",index=False)
    pd.DataFrame(pa_pairs,columns=["catalog_a","catalog_b","pa_policy","tolerance_min","max_pa_deg","common_days","event_a","event_b","onset_delta_min","signed_delta_min","pa_delta_deg","eligible","matched"]).to_csv(a.output/"time_pa_pairs.csv",index=False)
    pd.DataFrame(summaries).to_csv(a.output/"agreement_summary.csv",index=False)
    pd.DataFrame(all_pairs,columns=["catalog_a","catalog_b","tolerance_min","min_iou","common_days","event_a","event_b","start_a","start_b","onset_delta_min","signed_delta_min","angular_iou","eligible","matched"]).to_csv(a.output/"event_pair_scores.csv",index=False)
    for name,events in normalized.items():
        pd.DataFrame([dict(e,intervals=json.dumps(e["intervals"])) for e in events.values()],columns=["id","start","end","intervals","frames","pa","pa_values"]).to_csv(a.output/(name.lower()+"_normalized_events.csv"),index=False)
    (a.output/"method.json").write_text(json.dumps(dict(start=a.start,end=a.end,
        metric="event_full_angular_sector_union_iou",temporal_policy="absolute difference in first reported times; CACTus liftoff versus first measured frame",
        assignment="maximize total eligible IoU, one-to-one",coverage=("all-four common available onset dates" if a.common_all else "pairwise common available onset dates"),signed_time_definition="catalog B first reported time minus catalog A, minutes",
        gottingen_policy="Best-of selected sample, primary single PA, sensitivity minimum circular difference across ambiguous PA values; missing A and undocumented A next-day suffix excluded; matched_fraction for Göttingen is selected-sample coverage, not recall of all CMEs",
        limitations="No physical ground truth, no pixel accuracy; unmatched is disagreement, not false detection; boundary events may be truncated; MVCC morphology only; no frame-level metric"),indent=2)+"\n")

if __name__=="__main__":main()
