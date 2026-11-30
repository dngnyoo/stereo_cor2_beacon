"""Summarize gate and recovery effects on the same upstream output."""
import argparse
import pandas as pd

from experiments.ret_tracking.run_e1_pipeline_catalog_validation import METHODS, OUT


def summarize(runs, destination):
    tracks, events, checks = [], [], []
    tables=OUT/"tables"/destination
    for day,attempt in runs:
        root=OUT/attempt/day
        daily=pd.read_csv(root/"daily_pipeline_summary.csv")
        manifest=pd.read_csv(root/"observation_manifest.csv")
        valid=set(manifest.loc[manifest.usable_detection,"pair_index"])
        metric=pd.read_csv(root/"external_catalog_metrics.csv").query("status == 'COMPLETED'")
        for b in METHODS:
            r=daily[daily.configuration.eq(b)&daily.recovery.eq("OFF")].iloc[0]
            st=pd.read_csv(root/b/"track_states.csv")
            st=st[st.pair_index.isin(valid)]
            states=st.state.value_counts()
            tracks.append(dict(date=day,configuration=b,detected=r.detected,assigned=r.assigned,
                unassigned=r.detected-r.assigned,raw_tracks=r.raw_tracks,birth_admitted=r.birth,
                rejected_at_birth=r.raw_tracks-r.birth,admitted=r.admitted,
                rejected_at_size_or_persistence=r.birth-r.admitted,
                observed_instances=states.get("OBSERVED",0),predicted_only_instances=states.get("PREDICTED_ONLY",0)))
            before,after=(pd.read_csv(root/b/mode/"cme_event_catalog.csv").set_index("event_id") for mode in ("OFF","ON"))
            for event,row in after.iterrows():
                if event in before.index:
                    old=before.loc[event]
                    events.append(dict(date=day,configuration=b,event_id=event,
                        area_delta=row.total_mask_pixels-old.total_mask_pixels,
                        width_delta_deg=row.angular_width_deg-old.angular_width_deg,
                        front_delta_rsun=row.max_front_rsun-old.max_front_rsun,
                        speed_delta_kms=row.plane_of_sky_speed_km_s-old.plane_of_sky_speed_km_s,
                        speed_quality_off=old.speed_quality,speed_quality_on=row.speed_quality))
            geo=pd.read_csv(root/"geometry_errors.csv").query("configuration == @b")
            for cat,group in metric[metric.configuration.eq(b)].groupby("catalog"):
                old,new=list(group.sort_values("recovery").itertuples())
                width=geo[geo.catalog.eq(cat)].groupby("recovery").width_error.median()
                checks.append(dict(date=day,configuration=b,catalog=cat,delta_match=new.matches-old.matches,
                    delta_unmatched_pred=new.unmatched_predictions-old.unmatched_predictions,
                    delta_matched_mean_iou=new.mean_iou-old.mean_iou,
                    delta_median_signed_width_error=width.get("ON",float("nan"))-width.get("OFF",float("nan"))))
    for label,values in (("tracking_gate_diagnostics",tracks),("recovery_event_deltas",events),
                         ("recovery_catalog_deltas",checks)):
        pd.DataFrame(values).to_csv(tables/f"{label}.csv",index=False)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--summary-id",required=True)
    p.add_argument("run",nargs="+")
    a=p.parse_args()
    summarize([value.split(":",1) for value in a.run],a.summary_id)
