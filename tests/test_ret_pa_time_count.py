from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from experiments.ret_tracking.pa_time_count import TOL, fit_steps, stop_counts
from experiments.ret_tracking.run_d21_count import offline, target_indices
from experiments.ret_tracking.d21_count_figures import frames_export


def curve(vals):
    return [dict(k=k,j=x,r=x,p=0.,active=0 if k==0 else k-1,converged=False,method="test")
            for k,x in enumerate(vals)]


def test_immediate_lookahead_and_archive_gap():
    rows=curve([1.,.4,.39,.22,.22,.21])
    x=offline(rows,.03,"A1")
    y=offline(rows,.03,"A2")
    assert x["selected_k"]==1 and x["gap"]>0
    assert y["selected_k"]==3 and y["active"]==2 and y["gap"]==pytest.approx(0.)
    assert y["evaluated_counts"]==6 and y["reason"]=="two_non_improvements"


def test_best_retention_equality_and_budget():
    rows=curve([1.,.7,.7-TOL/4,.6])
    assert offline(rows,0,"A1")["selected_k"]==1
    assert offline(rows,0,"A2")["selected_k"]==3
    assert offline(rows,0,"A2")["reason"]=="curve_end"
    assert offline(curve(np.linspace(1,.1,9)),0,"A1")["reason"]=="budget_limit"


def test_actual_zero_stops_and_conserves_calls():
    h=np.arange(5)*.5
    pa=np.arange(0.,360,15)
    y=np.zeros((len(h),len(pa)))
    observed=[]
    def run():
        for p,row in fit_steps(y,np.ones_like(y,bool),h,pa,"min",0,{},{}):
            observed.append(row["k"])
            yield p,row
    (p,best),trials,why=stop_counts(run(),.01,"A2",8)
    assert best["k"]==0 and p.shape==(0,5)
    assert observed==[0,1,2] and why=="two_non_improvements"
    assert all(row["solver_calls"]==0 for _,row in trials)


def test_target_exports_omit_warmup_keep_excluded_and_chronology(tmp_path):
    labels=np.array(["WARMUP","EVALUATION","EVALUATION","EVALUATION"])
    ns=np.datetime64("2024-05-10T00:00","ns")+np.arange(4)*np.timedelta64(30,"m")
    z=dict(pair_index=np.array([91,92,93,94]),timestamp_ns=ns.astype(np.int64),
           qc=np.array(["WARMUP","VALID","SPATIAL_QC","UNAVAILABLE"]))
    i=target_indices(labels)
    paths=[]
    for frame in i:
        p=tmp_path/f"Pair{z['pair_index'][frame]:03d}.png"
        Image.new("RGB",(50,30),(40*frame,80,200)).save(p)
        paths.append(p)
    data=SimpleNamespace(subset=lambda frame:labels[frame])
    frames_export(tmp_path,paths,i,data,z,pd.DataFrame(dict(subset=labels)))
    m=pd.read_csv(tmp_path/"target_manifest.csv")
    assert m.pair.tolist()==[92,93,94] and "UNAVAILABLE" in m.qc.tolist()
    assert len(z["timestamp_ns"])==4 and labels[0]=="WARMUP"
