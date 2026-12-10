"""Matched global leading-front envelopes on verified Stage 08 ancestry."""
import numpy as np
import pandas as pd
from pathlib import Path
from cme_pipeline.core.run_layout import _hash_file
from cme_pipeline.stages.validation.inter_catalog_global_masks import binned_front, front_region, pixel_iou
from cme_pipeline.stages.validation.inter_catalog_front_profile import profile

METRICS = ("profile_region_iou", "common_pa_region_iou", "front_band_iou",
           "angular_support_iou", "radial_mae", "radial_rmse", "radial_bias")

def profile_settings(settings):
    x = settings.get("global_profiles")
    if x is None:
        return None
    if not isinstance(x, dict) or set(x) - {"bin_degrees", "max_gap_deg", "band_rsun", "edge_height_origin"}:
        raise ValueError("Invalid global_profiles")
    if settings.get("global_frames") is None or settings.get("mvcc_assume_ht_rsun_deg") is not True:
        raise ValueError("global_profiles requires global_frames and explicit MVCC HT unit assumption")
    out = dict(bin_degrees=[1, 2, 4, 8], max_gap_deg=10., band_rsun=.5, edge_height_origin="center")
    out.update(x)
    bins = out["bin_degrees"]
    if not isinstance(bins, list) or not bins or any(type(v) is not int or v not in (1,2,4,8) for v in bins) or len(set(bins)) != len(bins):
        raise ValueError("Invalid profile bin degrees")
    for key in ("max_gap_deg", "band_rsun"):
        out[key] = float(out[key])
    if not np.isfinite([out["max_gap_deg"], out["band_rsun"]]).all() or not 0 < out["max_gap_deg"] <= 180 or out["band_rsun"] <= 0 or out["edge_height_origin"] not in ("center","surface"):
        raise ValueError("Invalid profile geometry")
    return out

def diagnostics(a, b, pa, rad, domain, rmin, band):
    n = len(a)
    sa, sb = np.isfinite(a), np.isfinite(b)
    common = sa & sb
    idx = np.floor((pa % 360)*n/360).astype(int)
    # Compare only bins with usable pixels in the observation domain.
    visible = np.bincount(idx[domain], minlength=n)>0
    sa &= visible
    sb &= visible
    common = sa & sb
    x = front_region(a, pa, rad, rmin)
    y = front_region(b, pa, rad, rmin)
    z = pixel_iou(x,y,domain)
    cond = pixel_iou(x,y,domain & common[idx])
    ba = sa[idx] & (np.abs(rad-a[idx])<=band/2)
    bb = sb[idx] & (np.abs(rad-b[idx])<=band/2)
    err = b[common]-a[common]
    union = (sa|sb).sum()
    return dict(profile_region_iou=z["iou"], common_pa_region_iou=cond["iou"],
                front_band_iou=pixel_iou(ba,bb,domain)["iou"],
                angular_support_iou=float(common.sum()/union) if union else np.nan,
                radial_mae=float(np.abs(err).mean()) if len(err) else np.nan,
                radial_rmse=float(np.sqrt(np.mean(err**2))) if len(err) else np.nan,
                radial_bias=float(err.mean()) if len(err) else np.nan,
                own_support_deg=float(sa.sum()*360/n), mvcc_support_deg=float(sb.sum()*360/n),
                common_support_deg=float(common.sum()*360/n),
                intersection=z["intersection"], union=z["union"], valid_pixels=int(domain.sum()))

def evaluate_profiles(seg, global_rows, paths, settings, rsun):
    cfg = profile_settings(settings)
    from cme_pipeline.stages.validation.standard_global_validation import settings_for
    geometry = settings_for(settings)
    rmin,rmax = geometry["rmin"],geometry["rmax"]
    track = seg.size_gate_output.birth_gate_output.association_output.tracking_output
    radii = np.asarray(rsun, dtype=float)
    if radii.ndim == 0:
        radii = np.full(len(track.manifest_df), float(radii))
    if radii.shape != (len(track.manifest_df),) or not np.isfinite(radii).all() or np.any(radii <= 0):
        raise ValueError("Invalid catalog solar radius")
    pa = np.asarray(track.geometry.pa_raster,float)
    rad_px = np.asarray(track.geometry.radius_raster,float)
    masks = seg.final_pixel_segmentation_union
    if pa.shape != rad_px.shape or masks.shape != (len(track.manifest_df),*pa.shape) or not np.isfinite(pa).all() or not np.isfinite(rad_px).all():
        raise ValueError("Invalid saved profile geometry")
    positions = {int(v):i for i,v in enumerate(track.manifest_df.pair_index)}
    rows = []
    sources = {}
    edges = None
    ref = None
    if paths:
        f = paths["mvcc_frames_csv"]
        files = f if isinstance(f, (list, tuple)) else [f]
        refs, edge_tables = [], []
        for file in files:
            refs.append(pd.read_csv(file))
            edgefile = Path(file).with_name("mvcc_leading_edges.csv")
            if edgefile.is_file():
                edge_tables.append(pd.read_csv(edgefile))
                key = "mvcc_leading_edges_csv" if len(files) == 1 else str(edgefile)
                sources[key] = dict(path=str(edgefile),sha256=_hash_file(edgefile))
        if refs:
            ref = pd.concat(refs, ignore_index=True).drop_duplicates()
            ref["stamp"] = pd.to_datetime(ref.timestamp_utc,utc=True,format="mixed")
            if ref.duplicated(["catalog_event_id", "stamp"]).any():
                raise ValueError("Conflicting MVCC frame identities")
        if edge_tables:
            edges = pd.concat(edge_tables, ignore_index=True).drop_duplicates()
            edges["stamp"] = pd.to_datetime(edges.timestamp_utc,utc=True,format="mixed")
    if {"catalog_a","catalog_b"}.issubset(global_rows):
        selected = global_rows[(global_rows.catalog_a=="Ours")&(global_rows.catalog_b=="MVCC")]
    else:
        selected = pd.DataFrame()
    for row in selected.itertuples():
        i = positions[int(row.pair_index)]
        rad = rad_px / radii[i]
        fc = track.frame_cache[i]
        if int(fc["pair_idx"]) != int(row.pair_index):
            raise ValueError("Frame cache identity mismatch")
        domain = np.asarray(fc["val"],bool)&np.isfinite(fc["rd"])&(rad>=rmin)&(rad<=rmax)
        for step in cfg["bin_degrees"]:
            rec = dict(pair_index=int(row.pair_index),anchor_stamp=row.anchor_stamp,bin_deg=step,
                       policy_mvcc=row.policy_b,stamp_mvcc=row.stamp_b)
            rows.append(rec)
            if row.policy_b=="UNKNOWN":
                rec["status"]="UNKNOWN_OBSERVATION"; continue
            if not domain.any():
                rec["status"]="EMPTY_VALID_DOMAIN"; continue
            n=360//step
            grid=(np.arange(n)+.5)*step
            a=binned_front(pa,rad,masks[i]&domain,n)
            b=np.full(n,np.nan)
            if row.events_b:
                if edges is None:
                    rec["status"]="EDGE_SOURCE_UNAVAILABLE"; continue
                stamp=pd.Timestamp(row.stamp_b)
                events=ref[ref.stamp.eq(stamp)]
                if len(events)!=row.events_b:
                    raise ValueError("MVCC alignment count mismatch")
                try:
                    for event in events.itertuples():
                        pts=edges[(edges.catalog_event_id==event.catalog_event_id)&edges.stamp.eq(stamp)]
                        if pts.empty:
                            raise ValueError("NO_EXACT_EDGE_FRAME")
                        h=profile(pts.position_angle,pts.leading_edge_height.to_numpy(float)+int(cfg["edge_height_origin"]=="surface"),grid,cfg["max_gap_deg"])
                        if not np.isfinite(h).any():
                            raise ValueError("INSUFFICIENT_PROFILE")
                        b=np.fmax(b,h)
                except ValueError as exc:
                    rec.update(status="EDGE_PROFILE_UNAVAILABLE",reason=str(exc)); continue
            rec.update(diagnostics(a,b,pa,rad,domain,rmin,cfg["band_rsun"]))
            rec["status"]="SCORED" if rec["union"] else "BOTH_EMPTY"
    df=pd.DataFrame(rows,columns=None if rows else ["pair_index","anchor_stamp","bin_deg","status",*METRICS])
    summaries=[]
    for step in cfg["bin_degrees"]:
        g=df[df.bin_deg.eq(step)]
        item=dict(bin_deg=step,status_counts=g.status.value_counts().to_dict())
        for metric in METRICS:
            v=g[metric].dropna() if metric in g else pd.Series(dtype=float)
            item["mean_"+metric]=float(v.mean()) if len(v) else None
            item["n_"+metric]=len(v)
        summaries.append(item)
    return df,dict(settings=cfg,sources=sources,results=summaries,
        status="COMPLETED" if len(df) else "MVCC_UNAVAILABLE_OR_NO_ANCHORS",
        limitations="Raster filled-envelope proxy; missing PA support is not verified absence. Common-PA metrics conditional on shared support. Bias MVCC minus Ours. Radial diagnostics use unclipped reference heights and observed own front within configured annulus. HT Rsun/deg assumed; no pixel ground truth.")
