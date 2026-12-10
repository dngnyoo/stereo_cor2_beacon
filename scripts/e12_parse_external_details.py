"""P6-D1d: normalize archived external details independently, preserving failures."""
import argparse
import hashlib
import json
from pathlib import Path
import pandas as pd
from cme_pipeline.stages.validation.parse_seeds_details import parse_detail, EVENT_KEYS, FRAME_KEYS
from cme_pipeline.stages.validation.parse_mvcc import parse_morphology,parse_edges,FRAME_COLS,EDGE_COLS

def sha(path): return hashlib.sha256(path.read_bytes()).hexdigest()

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--external",type=Path,required=True)
    p.add_argument("--details",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--mvcc-partial",action="store_true")
    p.add_argument("--seeds-recovery",type=Path)
    p.add_argument("--mvcc-recovery",type=Path)
    a=p.parse_args()
    if a.out.exists(): raise FileExistsError(a.out)
    audit=a.external/"normalized_audit_001"
    scope="20070101_20261128"
    inputs={}; tables={}; statuses=[]; seed_links=[]
    def read(path,**kw):
        inputs[str(path)]=sha(path)
        return pd.read_csv(path,low_memory=False,**kw)
    for name,expected in [("seeds",45987),("mvcc",3490)]:
        base=a.details/name
        recovery=a.seeds_recovery if name=="seeds" else a.mvcc_recovery
        recovered=recovery is not None
        if recovered: base=recovery
        inv=read(base/f"inventory_{scope}.csv",dtype={"date":str})
        plan=read(base/f"plan_{scope}.csv",dtype={"date":str})
        source=read(audit/f"{name}_raw_rows.csv")
        if (not recovered and len(inv)!=expected) or inv.duplicated(["date","asset"]).any(): raise ValueError("Incomplete or duplicate inventory")
        if source.source_record_id.duplicated().any(): raise ValueError("Duplicate source record ID")
        links=plan.merge(source,on="source_record_id",validate="many_to_one")
        if len(links)!=len(plan): raise ValueError("Lost plan links")
        if recovered and set(zip(inv.date,inv.asset))!=set(zip(plan.loc[~plan.kind.eq("INVALID_SOURCE_FOLDER"),"date"],plan.loc[~plan.kind.eq("INVALID_SOURCE_FOLDER"),"asset"])): raise ValueError("Recovered plan mismatch")
        tables[name+"_source_links.csv"]=plan
        bykey=inv.set_index(["date","asset"])
        def raw(day,asset):
            item=bykey.loc[(day,asset)]
            if item.status!="RAW_ACQUIRED": raise ValueError("SOURCE_"+item.status)
            path=Path(item.path) if recovered else base/"raw"/day/asset
            if sha(path)!=item.sha256: raise RuntimeError(f"Hash mismatch: {path}")
            return path,item.sha256
        events=[]; frames=[]; edges=[]; rejects=[]
        if name=="seeds":
            for (day,asset),g in links.groupby(["date","asset"],sort=True):
                status=dict(catalog=name,date=day,asset=asset,kind="detail",source_links=len(g),source_record_id=g.iloc[0].source_record_id,frames=0)
                try:
                    path,digest=raw(day,asset)
                    ev,fr=parse_detail(path.read_bytes(),asset)
                    ev["source_sha256"]=digest
                    events.append(ev)
                    frames.extend(dict(f,source_sha256=digest) for f in fr)
                    status.update(status="PARSED",frames=len(fr),detail_event_id=ev["event_id"])
                    for source_row in g.to_dict("records"):
                        speed_match=int(round(source_row["speed_km_s"]))==ev["SPEED"]
                        seed_links.append(dict(source_record_id=source_row["source_record_id"],asset=asset,original_asset=source_row.get("original_asset",asset),monthly_speed_km_s=source_row["speed_km_s"],detail_speed_km_s=ev["SPEED"],detail_event_id=ev["event_id"],speed_matches_header=speed_match,source_sha256=digest))
                except (ValueError,OSError,OverflowError) as exc: status.update(status="UNAVAILABLE_OR_PARSE_ERROR",error=str(exc))
                statuses.append(status)
            tables["seeds_events.csv"]=pd.DataFrame(events,columns=["event_id",*EVENT_KEYS,"source_filename","provenance","source_sha256"])
            tables["seeds_frames.csv"]=pd.DataFrame(frames,columns=[*FRAME_KEYS,"parent_event_id","source_filename","source_sha256"])
        else:
            for ident,g in links.groupby("source_record_id",sort=True):
                row=g.iloc[0].to_dict()
                for kind in ("morphology","edges","info"):
                    h=g[g.kind.eq(kind)]
                    status=dict(catalog=name,date=row["date_x"] if "date_x" in row else row["date"],source_record_id=ident,detail_event_id=row["event_id"],kind=kind,frames=0,source_links=1)
                    if len(h)!=1:
                        status.update(status="INVALID_OR_MISSING_PLAN"); statuses.append(status); continue
                    day=str(h.iloc[0]["date_x"] if "date_x" in h else h.iloc[0]["date"]); asset=h.iloc[0].asset
                    status.update(date=day,asset=asset)
                    try:
                        path,digest=raw(day,asset)
                        if kind=="morphology":
                            rejected=[]
                            fr=parse_morphology(path,row,rejected=rejected,angular_only=True,allow_partial=a.mvcc_partial)
                            frames.extend(dict(f,source_sha256=digest) for f in fr)
                            rejects.extend(dict(f,source_sha256=digest) for f in rejected)
                            status.update(status="PARSED" if fr else "NO_VALID_FRAMES",frames=len(fr))
                            if a.mvcc_partial:
                                import re
                                counts=re.findall(r"^\\s*Times for STA:\\s*(\\d+)\\s*$",path.read_text(),re.M)
                                status["declared_frames"]=int(counts[0]) if len(counts)==1 else None
                                status["partial_morphology"]=bool(any(f["reason"]=="AMBIGUOUS_DUPLICATE_TIMESTAMP" for f in rejected) or (len(counts)==1 and int(counts[0])>len(fr)+sum(f["reason"]!="ZERO_HEIGHT_ANGULAR_ONLY" for f in rejected)))
                        elif kind=="edges":
                            er=parse_edges(path,row)
                            edges.extend(dict(f,source_sha256=digest) for f in er)
                            status.update(status="PARSED",frames=len(er))
                        else: status.update(status="ARCHIVED_NOT_PARSED")
                    except (ValueError,OSError,OverflowError) as exc: status.update(status="UNAVAILABLE_OR_PARSE_ERROR",error=str(exc))
                    statuses.append(status)
            tables["mvcc_frames.csv"]=pd.DataFrame(frames,columns=FRAME_COLS+["source_sha256"])
            tables["mvcc_leading_edges.csv"]=pd.DataFrame(edges,columns=EDGE_COLS+["source_sha256"])
            tables["mvcc_rejected_frames.csv"]=pd.DataFrame(rejects,columns=FRAME_COLS+["reason","source_sha256"])
    tables["seeds_detail_link_audit.csv"]=pd.DataFrame(seed_links)
    q=pd.DataFrame(statuses)
    q["year"]=q.date.astype(str).str[:4]
    tables["parse_status.csv"]=q
    summary=q.groupby(["catalog","kind","status"],dropna=False).agg(records=("status","size"),rows=("frames","sum")).reset_index()
    tables["parse_summary.csv"]=summary
    tables["annual_parse_summary.csv"]=q.groupby(["catalog","year","kind","status"],dropna=False).agg(records=("status","size"),rows=("frames","sum")).reset_index()
    a.out.mkdir(parents=True,exist_ok=False)
    for name,t in tables.items(): t.to_csv(a.out/name,index=False)
    (a.out/"provenance.json").write_text(json.dumps({"input_sha256":inputs,"output_sha256":{name:sha(a.out/name) for name in tables},"policy":"Independent detail parsing; SHA mismatch fatal; MVCC zero height retained for angular-only evaluation and separately flagged; HT units not assumed; no synthesized frames."},indent=2)+"\n")
    print(summary.to_string(index=False))
    print("P6-D1d COMPLETED",a.out)
if __name__=="__main__": main()
