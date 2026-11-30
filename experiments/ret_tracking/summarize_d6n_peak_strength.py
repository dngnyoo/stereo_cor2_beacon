"""Summarize retained and rejected peak evidence for every D6-N sweep point."""
import argparse

import numpy as np
import pandas as pd

from experiments.ret_tracking.run_d6n_raw_angular_peak_detection import OUT


def summarize(root):
    peaks=pd.read_csv(root/"absolute_peak_statistics.csv").query("enabled and eligible and subset=='EVALUATION'")
    fitted=pd.read_csv(root/"gaussian_candidate_parameters.csv").query("subset=='EVALUATION'")
    scenarios=pd.read_csv(root/"daily_candidate_summary.csv")
    rows=[]
    for record in scenarios.itertuples():
        loc=fitted.method.eq(record.method)
        if record.method=="N1":
            loc &= fitted.threshold.eq(record.threshold)
        admitted=fitted[fitted.date.eq(record.date)&loc][["frame","initial_peak"]]
        keys=pd.MultiIndex.from_frame(admitted)
        day=peaks[peaks.date.eq(record.date)]
        kept=pd.MultiIndex.from_frame(day[["frame","pa"]]).isin(keys)
        for state,values in (("retained",day[kept]),("rejected",day[~kept])):
            for kind in ("absolute_height","absolute_prominence"):
                finite=values[kind][np.isfinite(values[kind])]
                stats=finite.quantile([0,.05,.5,.95,1])
                rows.append(dict(date=record.date,method=record.method,threshold=record.threshold,state=state,
                    metric=kind,count=len(values),finite_count=len(finite),minimum=stats[0],p05=stats[.05],
                    median=stats[.5],p95=stats[.95],maximum=stats[1]))
    pd.DataFrame(rows).to_csv(root/"retained_rejected_peak_distributions.csv",index=False)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--run-id",required=True)
    summarize(OUT/p.parse_args().run_id)
