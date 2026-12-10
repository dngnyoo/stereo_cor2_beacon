"""P6-A5: common event schema with source semantics and explicit availability."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
from cme_pipeline.stages.validation.inter_catalog_agreement import load_gottingen

START=pd.Timestamp("2007-01-01",tz="UTC")
END=pd.Timestamp("2026-11-29",tz="UTC")
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def numeric(x): return pd.to_numeric(x,errors="coerce")
def times(x): return pd.to_datetime(x,utc=True,format="mixed",errors="coerce")

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--external",type=Path,required=True)
    p.add_argument("--reconciled",type=Path,required=True)
    p.add_argument("--rd-pairs",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    if a.out.exists(): raise FileExistsError(a.out)
    audit=a.external/"normalized_audit_001"
    sources={}
    def read(path,**kw):
        sources[str(path)]=sha(path)
        return pd.read_csv(path,**kw)
    c=read(audit/"cactus_raw_rows.csv")
    s=read(audit/"seeds_raw_rows.csv")
    m=read(audit/"mvcc_raw_rows.csv")
    inv=read(audit/"reparsed_inventory.csv",dtype={"month":str})
    daily=read(audit/"seeds_daily_quality_audit.csv")
    rd=read(a.rd_pairs)
    tables=[]
    def add(name,x,ids,stamp,pa,width,speed,td,sd,*,duration=None,dd="UNAVAILABLE",kind="CME",flags="",raw_pa=None,pa_values=None,source_ids=None):
        x=x.reset_index(drop=True)
        def series(v):
            if isinstance(v,pd.Series): return v.reset_index(drop=True)
            return pd.Series(v,index=x.index)
        raw=series(pa)
        t=pd.DataFrame(dict(catalog=name,event_id=series(ids),reference_time_utc=times(series(stamp)),time_definition=td,
            pa_raw_deg=series(raw if raw_pa is None else raw_pa),cpa_deg=numeric(raw)%360,
            angular_width_deg=numeric(series(width)),speed_km_s=numeric(series(speed)),speed_definition=sd,
            duration_min=numeric(series(duration)),duration_definition=dd,event_type=series(kind),
            quality_flags=series(flags),source_record_id=series(source_ids if source_ids is not None else ids),
            pa_candidates_deg=series(pa_values if pa_values is not None else ""),))
        t["source_duplicate_after_first"]=x.get("duplicate_after_first",False)
        t["in_e12_period"]=t.reference_time_utc.ge(START)&t.reference_time_utc.lt(END)
        t["time_pa_evaluable"]=t.reference_time_utc.notna()&t.cpa_deg.notna()&t.in_e12_period
        t["width_evaluable"]=t.angular_width_deg.gt(0)&t.angular_width_deg.le(360)
        t["speed_positive"]=t.speed_km_s.gt(0)
        t["source_month"]=x.get("source_month","")
        if t.event_id.duplicated().any(): raise ValueError(f"Duplicate common IDs: {name}")
        tables.append(t)
    add("CACTus",c,c.source_record_id,c.onset_utc,c.cpa_deg,c.angular_width_deg,c.median_speed_km_s,
        "EARLIEST_LIFTOFF","MEDIAN_VELOCITY_OVER_ANGULAR_WIDTH",duration=c.liftoff_duration_hours*60,
        dd="LIFTOFF_DURATION",kind=c.event_type,source_ids=c.source_record_id)
    add("SEEDS",s,s.source_record_id,s.timestamp_utc,s.pa_deg,s.angular_width_deg,s.speed_km_s,
        "MONTHLY_REPORTED_EVENT_TIME","MONTHLY_REPORTED_SPEED",
        flags=s.apply(lambda r:";".join(k for k,v in [("AUX_ASTERISK",str(r.auxiliary_raw).startswith("*")),("PA_UNWRAPPED",r.pa_deg>360),("NONPOSITIVE_SPEED",r.speed_km_s<=0),("SPEED_GT_10000_DIAGNOSTIC",r.speed_km_s>10000)] if v),axis=1),source_ids=s.source_record_id)
    # MVCC monthly fields are retained as reported, not substituted for CORSET frame measurements.
    # The physical definitions/units and STA-specific attribution of these fields are not yet verified.
    add("MVCC",m,m.source_record_id,m.date.astype(str)+" "+m.time.astype(str),np.nan,np.nan,np.nan,
        "MONTHLY_REPORTED_EVENT_TIME","UNVERIFIED_MONTHLY_VRAD",
        flags=m.measurement_status+";MONTHLY_GEOMETRY_UNVERIFIED",source_ids=m.source_record_id,
        raw_pa=m.CPA)
    for name in ("identity","r1"):
        x=read(a.reconciled/f"{name}_catalog.csv")
        add("E12_"+name.upper(),x,x.reconciled_event_id,x.first_observed_time,x.cpa_deg,x.angular_width_deg,x.plane_of_sky_speed_km_s,
            "FIRST_NONEMPTY_SEGMENTATION","LINEAR_FIT_FRONT_RADIUS_POS",duration=x.duration_min,
            dd="FIRST_TO_LAST_NONEMPTY_SEGMENTATION",flags=x.speed_quality,source_ids=x.reconciled_event_id)
    gpath=a.external/"gottingen/gottingen_best_cmes_2007_2011.csv"
    g=read(gpath,dtype=str)
    ga=[]; ge=load_gottingen(gpath,include_multi=True,audit=ga)
    gg=pd.DataFrame(ga); mapping={v["id"]:v for v in ge}
    gg["stamp"]=gg.id.map(lambda k:mapping[k]["start"] if k in mapping else pd.NaT)
    gg["pa"]=gg.id.map(lambda k:mapping[k]["pa"] if k in mapping and mapping[k]["pa_values"] and len(mapping[k]["pa_values"])==1 else np.nan)
    gg["candidates"]=gg.id.map(lambda k:"/".join(map(str,mapping[k]["pa_values"])) if k in mapping else "")
    add("Gottingen",gg,gg.id,gg.stamp,gg.pa,np.nan,np.nan,"STA_REPORTED_TIME","UNVERIFIED_CME_SPEED_ATTRIBUTION",
        flags=gg.status,raw_pa=gg.PA_a,pa_values=gg.candidates)
    t=pd.concat(tables,ignore_index=True)
    t["reference_time_utc"]=t.reference_time_utc.dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    if t.duplicated(["catalog","event_id"]).any(): raise ValueError("Common ID collision")
    t["primary_event_record"]=~t.source_duplicate_after_first & ~((t.catalog=="CACTus")&(t.event_type!="CME"))
    t["reference_day"]=t.reference_time_utc.str[:10]
    # Availability is a property of a day, not a count of events.
    d=pd.DataFrame({"date":pd.date_range(START,END-pd.Timedelta(days=1),freq="D").strftime("%Y-%m-%d")})
    d["month"]=d.date.str[:7].str.replace("-","",regex=False)
    for name,asset in [("cactus","cmecat.txt"),("seeds","monthly.txt"),("mvcc","monthly.json")]:
        v=inv[(inv.catalog==name)&(inv.asset==asset)]
        if v.month.duplicated().any(): raise ValueError("Duplicate inventory month")
        d[name+"_monthly_status"]=d.month.map(v.set_index("month").status)
    d=d.merge(daily[["date","seeds_images","seeds_reported_events"]],on="date",how="left",validate="one_to_one")
    d["seeds_regular_diagnostic"]=d.seeds_images.between(25,60)
    d["e12_rd_pairs"]=d.date.map(rd.end_time.str[:10].value_counts()).fillna(0).astype(int)
    d["gottingen_export_scope"]=d.date.str[:4].astype(int).between(2007,2011)
    d["gottingen_selected_events_only"]=True
    a.out.mkdir(parents=True,exist_ok=False)
    t.to_csv(a.out/"common_events_all.csv",index=False)
    t[t.primary_event_record].to_csv(a.out/"common_events_primary.csv",index=False)
    d.to_csv(a.out/"daily_availability.csv",index=False)
    m.to_csv(a.out/"mvcc_monthly_original_fields.csv",index=False)
    g.to_csv(a.out/"gottingen_original_fields.csv",index=False)
    gg.to_csv(a.out/"gottingen_pa_audit.csv",index=False)
    summary=t.groupby("catalog").agg(raw=("event_id","size"),primary=("primary_event_record","sum"),in_period=("in_e12_period","sum"),time_pa=("time_pa_evaluable","sum"),width=("width_evaluable","sum"),positive_speed=("speed_positive","sum"))
    summary.to_csv(a.out/"normalization_summary.csv")
    (a.out/"provenance.json").write_text(json.dumps({"source_sha256":sources,"scope_start":str(START),"scope_end_exclusive":str(END),"notes":["Primary is exact-record deduplication, not physical CME identity.","Monthly availability does not establish daily observation coverage.","MVCC monthly CPA/width/Vrad and Gottingen CMEspeed not promoted until verified.","Gottingen multi-PA retained as candidates only."]},indent=2)+"\n")
    print(summary.to_string())
    print("P6-A5 COMPLETED",a.out)
if __name__=="__main__": main()
