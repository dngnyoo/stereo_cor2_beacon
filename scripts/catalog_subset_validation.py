"""Supplemental event-only evaluation; preserve original Stage 09 metrics."""
import itertools
import math
from collections import Counter
import numpy as np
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

def nearest_cpa(a, b, tolerance):
    """Reference-centric nearest CPA within a time window; no angular cutoff."""
    rows = []
    for y in b:
        choices = []
        for x in a:
            dt = (x["start"] - y["start"]).total_seconds()/60
            if abs(dt) > tolerance:
                continue
            for p in y["pa_values"]:
                signed = (x["pa"] - p + 180) % 360 - 180
                choices.append((abs(signed), abs(dt), str(x["id"]), p, signed, dt, x))
        row = dict(event_b=y["id"], reference_time=str(y["start"]),
                   reference_pa_values="/".join(map(str,y["pa_values"])),
                   temporal_candidate_count=len({v[2] for v in choices}),
                   matched=bool(choices))
        if choices:
            err, _, _, p, signed, dt, x = min(choices, key=lambda v:v[:4])
            row.update(event_a=x["id"], candidate_time=str(x["start"]),
                       candidate_cpa_deg=x["pa"], reference_pa_deg=p,
                       cpa_error_deg=err, signed_cpa_error_deg=signed,
                       signed_time_delta_min=dt, onset_delta_min=abs(dt),
                       pa_contained_in_event_union=(contains(x["intervals"],p)
                                                    if x["intervals"] else None))
        rows.append(row)
    selected = [r for r in rows if r["matched"]]
    counts = Counter(r["event_a"] for r in selected)
    for r in selected:
        r["candidate_reuse_count"] = counts[r["event_a"]]
    errors = np.array([r["cpa_error_deg"] for r in selected])
    n, total = len(selected), len(b)
    contained = [r["pa_contained_in_event_union"] for r in selected
                 if r["pa_contained_in_event_union"] is not None]
    sm = dict(events_a=len(a), events_b=total, matched=n,
              temporal_candidate_coverage=n/total if total else None,
              unique_selected_candidates=len(counts),
              reused_candidates=sum(v>1 for v in counts.values()),
              cpa_mae_deg=float(errors.mean()) if n else None,
              cpa_rmse_deg=float(np.sqrt(np.mean(errors**2))) if n else None,
              cpa_median_error_deg=float(np.median(errors)) if n else None,
              mean_signed_cpa_error_deg=float(np.mean([r["signed_cpa_error_deg"] for r in selected])) if n else None,
              mean_onset_delta_min=float(np.mean([r["onset_delta_min"] for r in selected])) if n else None,
              containment_evaluable_matches=len(contained),
              matched_pa_containment_rate=sum(contained)/len(contained) if contained else None,
              reference_containment_fraction=sum(contained)/total if total else None)
    for cut in (15,30,45):
        hits = int((errors<=cut).sum())
        sm[f"within_{cut}_deg_conditional"] = hits/n if n else None
        sm[f"within_{cut}_deg_reference"] = hits/total if total else None
    return rows, sm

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
        modes = ("strict_single_pa","multi_pa_sensitivity","nearest_cpa_single","nearest_cpa_multi") if right=="Gottingen" else ("time_pa","angular")
        for mode in modes:
            base = dict(catalog_a=left,catalog_b=right,policy=mode,common_days=len(common))
            if not common:
                summaries.append(dict(base,status="NO_COMMON_COVERAGE"))
                continue
            aa,bb = a,b
            if mode in ("strict_single_pa","nearest_cpa_single"):
                bb = [e for e in b if len(e["pa_values"])==1]
            if mode.startswith("nearest_cpa_"):
                rr,sm = nearest_cpa(aa,bb,tolerance)
                summaries.append(dict(base,status="SCORED" if aa and bb else "NO_EVALUABLE_EVENTS",**sm))
                pairs.extend(dict(base,**v) for v in rr)
                continue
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
