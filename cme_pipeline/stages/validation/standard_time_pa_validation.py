"""Optional shared event time/PA comparison; no Göttingen width/height inference."""
import itertools
from pathlib import Path
import numpy as np
import pandas as pd
from cme_pipeline.core.run_layout import _hash_file

NAMES=("Ours","SEEDS","CACTus","MVCC","Gottingen")
PAIR_COLUMNS=["catalog_a","catalog_b","pa_policy","tolerance_min","max_pa_deg","event_a","event_b","onset_delta_min","signed_delta_min","pa_delta_deg","eligible","matched"]

def time_pa_settings(settings):
    x=settings.get("event_time_pa")
    if x is None:return None
    if not isinstance(x,dict) or set(x)-{"gottingen_csv","tolerance_min","max_pa_deg","gottingen_display_tolerance_sec"}:
        raise ValueError("Invalid event_time_pa")
    out=dict(gottingen_csv=None,tolerance_min=120.,max_pa_deg=30.,gottingen_display_tolerance_sec=1800.)
    out.update(x)
    for k in ("tolerance_min","max_pa_deg","gottingen_display_tolerance_sec"):
        out[k]=float(out[k])
    if not np.isfinite([out[k] for k in ("tolerance_min","max_pa_deg","gottingen_display_tolerance_sec")]).all() or out["tolerance_min"]<=0 or not 0<out["max_pa_deg"]<=180 or out["gottingen_display_tolerance_sec"]<0:
        raise ValueError("Invalid event time/PA thresholds")
    if out["gottingen_csv"] is not None and (not isinstance(out["gottingen_csv"],str) or not out["gottingen_csv"].strip()):
        raise ValueError("Invalid Göttingen CSV path")
    return out

def evaluate_time_pa(raw, paths, date, settings):
    # Local imports avoid circular dependency on the standard external runner.
    from cme_pipeline.stages.validation.inter_catalog_agreement import normalize,load_gottingen,compare_pa
    from cme_pipeline.stages.validation.inter_catalog_ours import own_events
    cfg=time_pa_settings(settings)
    def day(events):
        return [e for e in events if e["start"].strftime("%Y%m%d")==date]
    events={"Ours":day(own_events(raw.assign(stamp=pd.to_datetime(raw.timestamp,utc=True,format="ISO8601"))))}
    for name,refs in paths.items():
        events[name]=day(normalize(name,refs))
    audit=[]; sources={}
    status="REFERENCE_UNAVAILABLE"
    if not "20070109"<=date<="20111231":
        status="OUTSIDE_COVERAGE"
    elif cfg["gottingen_csv"]:
        p=Path(cfg["gottingen_csv"]).expanduser().resolve()
        if p.is_file():
            events["Gottingen"]=day(load_gottingen(p,include_multi=True,audit=audit))
            sources["gottingen_csv"]=dict(path=str(p),sha256=_hash_file(p))
            status="AVAILABLE_SELECTED_EVENTS"
    summaries=[];pairs=[]
    for l,r in itertools.combinations(NAMES,2):
        modes=("strict_single_pa","multi_pa_sensitivity") if r=="Gottingen" else ("single_pa",)
        for mode in modes:
            rec=dict(catalog_a=l,catalog_b=r,pa_policy=mode,tolerance_min=cfg["tolerance_min"],max_pa_deg=cfg["max_pa_deg"])
            if l not in events or r not in events:
                summaries.append(dict(rec,status="UNAVAILABLE"));continue
            a,b=events[l],events[r]
            if mode=="strict_single_pa":b=[e for e in b if len(e["pa_values"])==1]
            rr,sm=compare_pa(a,b,cfg["tolerance_min"],cfg["max_pa_deg"])
            if r=="Gottingen" and not b:
                sm.update(agreement_dice=None,matched_fraction_a=None,matched_fraction_b=None)
                label="NO_EVALUABLE_REFERENCE"
            else:label="SCORED" if a and b else "NO_EVENTS"
            summaries.append(dict(rec,status=label,**sm))
            pairs.extend(dict(rec,**v) for v in rr)
    return (pd.DataFrame(summaries),pd.DataFrame(pairs,columns=PAIR_COLUMNS),
            pd.DataFrame(audit,columns=["id","date","time_a","PA_a","status"]),
            dict(settings=cfg,gottingen_status=status,sources=sources,results=summaries,
                 limitations="Selected Göttingen events; not a complete census. Time/PA only, no angular or area IoU. CACTus liftoff differs from first observed time. Daily onset scope; no cross-day matching. Multi-PA uses minimum circular difference without splitting events."),
            events)

def gottingen_display(events, anchors, tolerance):
    out={}
    for e in events:
        if not anchors:break
        t=min(anchors,key=lambda t:abs((e["start"]-t).total_seconds()))
        if abs((e["start"]-t).total_seconds())<=tolerance:
            out.setdefault(t,[]).append(e)
    return out
