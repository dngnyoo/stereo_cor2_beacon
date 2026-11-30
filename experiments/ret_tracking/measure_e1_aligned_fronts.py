"""Measure height and same-window slope differences for matched observed fronts."""
import numpy as np
import pandas as pd

from experiments.ret_tracking.run_e1_pipeline_catalog_validation import OUT

SOLAR_RADIUS_KM = 695700.


def measure(root, day):
    matches = pd.read_csv(root/"geometry_errors.csv")
    external = OUT/"external"/day
    seeds = pd.read_csv(external/"seeds_observation_aligned.csv")
    seeds = seeds[seeds.is_evaluable].rename(columns={"parent_event_id":"reference_id",
        "seeds_timestamp":"ref_time","seeds_lead":"ref_front","seeds_bpa":"ref_cpa","seeds_width":"ref_width"})
    refs = {"SEEDS":seeds}
    mvcc = external/"mvcc_frames_csv.csv"
    if mvcc.is_file():
        refs["MVCC"] = pd.read_csv(mvcc).rename(columns={"catalog_event_id":"reference_id",
            "timestamp_utc":"ref_time","front_rsun":"ref_front","cpa_deg":"ref_cpa","angular_width_deg":"ref_width"})
    frames_out, summary = [], []
    for row in matches.itertuples():
        if row.catalog not in refs:
            continue
        meta = {k:getattr(row,k) for k in ("date","configuration","recovery","catalog","reference_id","event_id")}
        d = pd.read_csv(root/row.configuration/row.recovery/"cme_frame_measurements.csv")
        d = d[d.event_id.eq(row.event_id)].assign(own_time=lambda x:pd.to_datetime(x.timestamp,utc=True))
        ref=refs[row.catalog]
        ref=ref[ref.reference_id.eq(row.reference_id)].assign(ref_time=lambda x:pd.to_datetime(x.ref_time,utc=True))
        a = pd.merge_asof(d.sort_values("own_time"),ref[["ref_time","ref_front","ref_cpa","ref_width"]].sort_values("ref_time"),
                          left_on="own_time",right_on="ref_time",direction="nearest",
                          tolerance=pd.Timedelta(seconds=900 if row.catalog=="SEEDS" else 60))
        a = a.dropna(subset=["ref_time"]).assign(delta_sec=lambda x:(x.own_time-x.ref_time).dt.total_seconds())
        a = a.assign(abs_offset=a.delta_sec.abs()).sort_values(["abs_offset","own_time"]).drop_duplicates("ref_time").sort_values("own_time")
        a["front_error_rsun"] = a.front_rsun-a.ref_front
        a["circular_cpa_error_deg"] = (a.cpa_deg-a.ref_cpa+180)%360-180
        a["width_error_deg"] = a.angular_width_deg-a.ref_width
        frames_out.append(a.assign(**meta))
        h = a.dropna(subset=["front_rsun","ref_front"])
        record = dict(**meta,n_frames=len(a),n_front_frames=len(h),front_mae_rsun=h.front_error_rsun.abs().mean(),
                      duration_difference_min=row.predicted_duration_min-(ref.ref_time.max()-ref.ref_time.min()).total_seconds()/60)
        if len(h)>=3:
            own, ref_speed = [float(np.polyfit((h[t]-h[t].iloc[0]).dt.total_seconds(),
                h[y],1)[0]*SOLAR_RADIUS_KM) for t,y in (("own_time","front_rsun"),("ref_time","ref_front"))]
            record.update(same_window_predicted_kms=own,same_window_reference_kms=ref_speed,
                          signed_speed_error_kms=own-ref_speed,absolute_speed_error_kms=abs(own-ref_speed),
                          relative_speed_error=(own-ref_speed)/abs(ref_speed) if ref_speed else np.nan)
        summary.append(record)
    if frames_out:
        pd.concat(frames_out,ignore_index=True).to_csv(root/"aligned_front_frames.csv",index=False)
        pd.DataFrame(summary).to_csv(root/"aligned_front_kinematics.csv",index=False)
