"""Verify target exports and directed confirmation-time causality."""
import argparse
from zipfile import ZipFile

import numpy as np
import pandas as pd
from PIL import Image

from experiments.ret_tracking.d33_inputs import d29,records,load
from experiments.ret_tracking.d39_accumulate import events
from experiments.ret_tracking.d39_review import TOPICS
from experiments.ret_tracking.run_d39 import D38,MODES,OUT,Inputs,online


def focus(root):
    day="20101212"
    d=Inputs(day)
    ans=records(D38/day/"G0/decisions.jsonl.gz")
    rows=[]
    for m in MODES:
        source=[r for r in ans if r["mode"]==m]
        last=online(d,source)
        for pair in (34,36,39):
            end=int(np.flatnonzero(d.pair==pair)[0])+1
            before=events(source[:end])
            after=events(source)
            late=[r for r in after if r["frame"]<end<=r["published"]]
            assert all(r["published"]<end for r in before)
            assert online(d,source[:end])==last[:end]
            assert online(d,source,mutation=lambda v:v*-2,cut=end)[:end]==last[:end]
            assert online(d,source,resume=True,cut=end)==last
            rows.append(dict(mode=m,prefix_to_pair=pair,future_birth_witnesses=len(late),
                online_prefix_equal=True,future_signed_q_utc_equal=True,resume_equal=True))
    pd.DataFrame(rows).to_csv(root/"focused_causal_backfill.csv",index=False)


def q_input(root):
    rows=[]
    for day in d29.DAYS:
        a=Inputs(day)
        b,r,_,_,_=load(day,"B2-100")
        for x,y in ((a.ev,b.evidence),(a.ret_valid,b.valid),(a.projection,b.projection),
                    (a.rad,r),(a.utc,b.times),(a.available,b.accepted)):
            np.testing.assert_array_equal(x,y)
        rows.append(dict(date=day,observations=len(a.utc),q_input_exact=True,
                         projection_exact=True,validity_exact=True))
    pd.DataFrame(rows).to_csv(root/"original_q_input_parity.csv",index=False)


def verify(root):
    rows=[]
    for day,n in (("20101212",33),("20240503",43),("20240510",43)):
        loc=root/day
        for topic in TOPICS:
            a=loc/"animations"/topic
            meta=pd.read_csv(a/"target_manifest.csv")
            names=meta.filename.tolist()
            qc=int(meta.qc.isin(["GLOBAL_ACTIVATION","SPATIAL_QC"]).sum())
            assert len(names)==n and meta.pair.is_monotonic_increasing and meta.pair.is_unique
            assert pd.to_datetime(meta.utc,utc=True).dt.strftime("%Y%m%d").eq(day).all()
            assert pd.to_datetime(meta.utc,utc=True).is_monotonic_increasing
            assert day!="20240510" or qc==12
            assert (a/"tracking_contact_01.png").is_file()
            with Image.open(a/"tracking.gif") as g,ZipFile(a/"tracking.zip") as z:
                assert g.n_frames==n and z.testzip() is None and z.namelist()==names
                assert all(z.read(p)==(a/"frames"/p).read_bytes() for p in names)
            rows.append(dict(date=day,topic=topic,frames=n,qc=qc,scope="target-day"))
        for m in MODES:
            for p in sorted((loc/m/"tracks").glob("T*")):
                a=pd.read_csv(p/"animation_manifest.csv")
                names=[f"Pair{i:03d}.png" for i in a.pair]
                assert a.pair.is_monotonic_increasing and a.utc.is_monotonic_increasing
                with Image.open(p/"tracking.gif") as g,ZipFile(p/"tracking.zip") as z:
                    assert g.n_frames==len(a) and z.namelist()==names and z.testzip() is None
                    assert all(z.read(name)==(p/"frames"/name).read_bytes() for name in names)
                rows.append(dict(date=day,topic=f"{m}/{p.name}",frames=len(a),qc=None,scope="lifetime"))
        a=pd.read_csv(loc/"patch_independent_replay.csv")
        assert len(a)==3*(63 if day=="20101212" else 138) and a.exact.all()
        c=pd.read_csv(loc/"causality.csv")
        assert len(c)==12 and c.exact.all()
    pd.DataFrame(rows).to_csv(root/"verified_exports.csv",index=False)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--run-id",default="v01")
    p.add_argument("--focus",action="store_true")
    p.add_argument("--q-input",action="store_true")
    a=p.parse_args()
    (focus if a.focus else q_input if a.q_input else verify)(OUT/a.run_id)
