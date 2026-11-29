"""Supplemental event-only evaluation; preserve original Stage 09 metrics."""
import itertools
import math
import pandas as pd
from scripts.inter_catalog_agreement import compare, compare_pa
from scripts.validate_cactus import sector, merge_intervals

GROUPS = ("MVCC_Total", "MVCC_Non_CORSET", "MVCC_CORSET_native")

def number(value):
    try:
        v = float(value)
        return v if math.isfinite(v) else None
    except (ValueError, TypeError):
        return None

def native_mvcc(path):
    """Use source event fields, not morphology-derived onset/union."""
    x = pd.read_csv(path, dtype=str)
    if x.catalog_event_id.isna().any() or x.catalog_event_id.duplicated().any():
        raise ValueError("Invalid MVCC event identities")
    groups = {k: [] for k in GROUPS}
    audit = []
    for r in x.to_dict("records"):
        stamp = pd.to_datetime(str(r["date"])+" "+str(r["time"]), utc=True, errors="coerce")
        pa, width = number(r["CPA"]), number(r["width"])
        # Zero CPA can be a real northward direction; audit rather than impute.
        time_ok = not pd.isna(stamp)
        pa_ok = pa is not None and 0 <= pa <= 360
        width_ok = width is not None and 0 < width <= 360
        group = GROUPS[2] if r["measurement_status"] == "CORSET" else GROUPS[1]
        audit.append(dict(id=r["catalog_event_id"], date=r["date"], time=r["time"],
                          measurement_status=r["measurement_status"], CPA=r["CPA"],
                          width=r["width"], valid_time=time_ok, valid_pa=pa_ok,
                          valid_width=width_ok, time_pa_evaluable=time_ok and pa_ok,
                          angular_evaluable=time_ok and pa_ok and width_ok,
                          zero_cpa=pa == 0, pa_360=pa == 360))
        if not (time_ok and pa_ok):
            continue
        e = dict(id=r["catalog_event_id"], start=stamp, end=stamp, pa=pa%360,
                 intervals=merge_intervals(sector(pa%360,width)) if width_ok else None,
                 frames=1)
        groups[GROUPS[0]].append(e)
        groups[group].append(e)
    return groups, audit

def contains(intervals, pa):
    if not intervals:
        return False
    p = pa % 360
    return any(lo <= p <= hi or (p == 0 and hi == 360) for lo,hi in intervals)

def supplemental(by_day, sources, days, tolerance, max_pa, min_iou=.3):
    """Pairwise common coverage; no comparisons between nested MVCC subsets."""
    data = {d: dict(by_day[d]) for d in days}
    audit = []
    for d in days:
        src = sources.get(d, {}).get("MVCC")
        if src:
            groups, rows = native_mvcc(src["mvcc_events_csv"]["path"])
            data[d].update(groups)
            audit.extend(rows)
        if "MVCC" in data[d]:
            data[d]["MVCC_CORSET_morphology"] = data[d].pop("MVCC")
    names = ("Ours","SEEDS","CACTus",*GROUPS,"MVCC_CORSET_morphology","Gottingen")
    summaries, pairs = [], []
    for left,right in itertools.combinations(names,2):
        if left.startswith("MVCC_") and right.startswith("MVCC_"):
            continue
        common = [d for d in days if left in data[d] and right in data[d]]
        def collect(name):
            out = {}
            for d in common:
                for e in data[d][name]:
                    if e["start"].strftime("%Y%m%d") not in common:
                        continue
                    if e["id"] in out:
                        raise ValueError(f"Duplicate event: {name}/{e['id']}")
                    out[e["id"]] = e
            return list(out.values())
        a,b = collect(left),collect(right)
        modes = ("strict_single_pa","multi_pa_sensitivity") if right=="Gottingen" else ("time_pa","angular")
        for mode in modes:
            base = dict(catalog_a=left,catalog_b=right,policy=mode,common_days=len(common))
            if not common:
                summaries.append(dict(base,status="NO_COMMON_COVERAGE"))
                continue
            aa,bb = a,b
            if mode == "strict_single_pa":
                bb = [e for e in b if len(e["pa_values"])==1]
            if mode == "angular":
                aa = [e for e in a if e["intervals"]]
                bb = [e for e in b if e["intervals"]]
                rr,sm = compare(aa,bb,tolerance,min_iou)
            else:
                rr,sm = compare_pa(aa,bb,tolerance,max_pa)
            sm["reference_matching_fraction"] = sm["matched"]/len(bb) if bb else None
            sm["excluded_a"] = len(a)-len(aa)
            sm["excluded_b"] = len(b)-len(bb)
            if right == "Gottingen":
                am,bm = {e["id"]:e for e in aa},{e["id"]:e for e in bb}
                values = []
                for r in rr:
                    x,y = am[r["event_a"]],bm[r["event_b"]]
                    v = (any(contains(x["intervals"],p) for p in y["pa_values"])
                         if x["intervals"] else None)
                    r["pa_contained_in_event_union"] = v
                    if r["matched"] and v is not None:
                        values.append(v)
                sm["containment_evaluable_matches"] = len(values)
                sm["matched_pa_containment_rate"] = sum(values)/len(values) if values else None
                sm["reference_containment_fraction"] = sum(values)/len(bb) if bb else None
            summaries.append(dict(base,status="SCORED" if aa and bb else "NO_EVALUABLE_EVENTS",**sm))
            pairs.extend(dict(base,**r) for r in rr)
    return pd.DataFrame(summaries),pd.DataFrame(pairs),pd.DataFrame(audit)
