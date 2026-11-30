"""Extend selected D21 budget-limited fits without recomputing their prefix."""
import argparse
from itertools import chain
import json
from time import perf_counter
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.ret_tracking import run_d21_count as d21
from experiments.ret_tracking import run_d19_loss_selection as d19
from experiments.ret_tracking import render_raw_evidence_projections as raw
from experiments.ret_tracking.pa_time_count import CONFIG, fit_steps, stop_counts


def run(root):
    specs=(("20101212",4,.001,"A1"),("20101212",4,.001,"A2"),
           ("20240503",1,.001,"A2"),("20101212",5,0.,"A1"))
    summary,details=[],[]
    for day,s,alpha,rule in specs:
        z,v,t,h,obs,paths,saved=d19.source(day)
        ix=np.flatnonzero(saved.segment==s)
        prior_table=pd.read_csv(d21.d20.D19/day/"sum/M1/L0/parameters.csv")
        prior={r.k:np.array(json.loads(r.values_json),float).reshape(-1,5)
               for r in prior_table[prior_table.segment==s].itertuples()}
        y=obs["sum"][ix]
        assumed=pd.read_csv(d21.folder(day,s,"C0")/"objective.csv")
        j8=np.min(assumed.j+alpha*assumed.k)
        start=perf_counter()
        step=fit_steps(y,np.isfinite(y),h[ix]-h[ix[0]],z["pa_deg"],*CONFIG["C0"],prior,{})
        b,trial,reason=stop_counts(step,alpha,rule,8)
        summary.append(dict(date=day,segment=s,config="C0",rule=rule,alpha=alpha,budget=8,
                            archived_best_j8=j8,**d21.pack(b,trial,reason,alpha,perf_counter()-start)))
        if reason=="budget_limit":
            start2=perf_counter()
            b,trial,reason=stop_counts(chain(trial,step),alpha,rule,12)
            summary.append(dict(date=day,segment=s,config="C0",rule=rule,alpha=alpha,budget=12,
                                archived_best_j8=j8,extra_seconds=perf_counter()-start2,
                                **d21.pack(b,trial,reason,alpha,perf_counter()-start)))
        details.extend(dict(date=day,segment=s,rule=rule,alpha=alpha,**rec,parameters=par.tolist())
                       for par,rec in trial)
    assert any(row["budget"]==12 for row in summary)
    pd.DataFrame(summary).to_csv(root/"budget_extension.csv",index=False)
    with (root/"budget_extension_history.jsonl").open("w") as f:
        for row in details:
            f.write(json.dumps(row)+"\n")
    fn=Path(__file__)
    (root/"budget_extension_source.json").write_text(json.dumps({str(fn):raw.sha(fn)},indent=2)+"\n")


if __name__=="__main__":
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument("--run-id",default="v01")
    run(d21.OUT/a.parse_args().run_id)
