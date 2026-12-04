"""Read-only verification of scientific arrays and D40-A exports."""
import argparse
from zipfile import ZipFile

import numpy as np
import pandas as pd
from PIL import Image

from experiments.ret_tracking.d33_inputs import d29,records
from experiments.ret_tracking.d40_overlay import Overlay,track_color
from experiments.ret_tracking.run_d40 import Inputs,D38,D39
from experiments.ret_tracking.d40a_audit import D40,OUT
from experiments.ret_tracking.d40a_figures import FULL_TOPICS,FOCUS_TOPICS


def scientific(root):
    proof=[]; causal=[]
    for day in d29.DAYS:
        d=Inputs(day)
        q=[a for a in records(D40/day/"G0/decisions.jsonl.gz") if a["mode"]=="B0"]
        before=[a for a in records(D38/day/"G0/decisions.jsonl.gz") if a["mode"]=="M0"]
        assert len(q)==len(before)==len(d.utc)
        with np.load(D39/day/"signed_rd_and_candidates.npz") as arc:
            np.testing.assert_array_equal(d.ev,arc["positive_ret"])
            np.testing.assert_array_equal(d.ret_valid,arc["ret_valid"])
            for i,(a,b) in enumerate(zip(q,before)):
                assert d29.base.fmt({k:v for k,v in a.items() if k!="mode"})==d29.base.fmt({k:v for k,v in b.items() if k!="mode"})
                f=d.frame(i)
                pair=d.pair[i]
                np.testing.assert_array_equal(f.q,arc[f"p{pair}_q"])
                np.testing.assert_array_equal(f.params,arc[f"p{pair}_parameters"])
                np.testing.assert_array_equal(d.weights[i],arc[f"p{pair}_w"])
                x,k=d.parts[i]
                np.testing.assert_allclose(x["w"].sum(0)+x["bg"]+x["un"],1,rtol=0,atol=1e-12)
                proof.append(dict(date=day,pair=pair,ret=True,Q=True,parameters=True,weights=True,membership=True))
        full=Overlay(q,d.utc)
        for i in np.flatnonzero(d.target)[::5]:
            prefix=Overlay(q[:i+1],d.utc[:i+1])
            altered=[*q[:i+1],*(dict(x,objects=[],expired=[]) for x in q[i+1:])]
            clocks=d.utc.copy()
            clocks[i+1:]+=3600*10**9
            mutated=Overlay(altered,clocks)
            for typ in ("H0","H1"):
                a=full.rows(i,typ)
                assert a==prefix.rows(i,typ)==mutated.rows(i,typ)
                assert all(p<=i for t,r in a.items() for p,k in r)
                for t in a:
                    np.testing.assert_array_equal(track_color(t),track_color(t))
                causal.append(dict(date=day,pair=d.pair[i],history=typ,exact=True))
    pd.DataFrame(proof).to_csv(root/"complete_scientific_parity.csv",index=False)
    pd.DataFrame(causal).to_csv(root/"contour_causality.csv",index=False)


def exports(root):
    rows=[]
    for day,n in (("20101212",33),("20240503",43),("20240510",43)):
        topics=tuple(FOCUS_TOPICS) if day=="20101212" else FULL_TOPICS
        for topic in topics:
            rows.append(check(root/day/"animations"/topic,day,topic,n,"target-day"))
    for t in FOCUS_TOPICS:
        rows.append(check(root/"20101212/focused_033_049"/t,"20101212",t,17,"Pair033–049"))
    pd.DataFrame(rows).to_csv(root/"verified_exports.csv",index=False)


def check(folder,day,topic,n,scope):
    m=pd.read_csv(folder/"target_manifest.csv")
    assert len(m)==n and m.pair.is_monotonic_increasing and m.pair.is_unique and m.utc.is_monotonic_increasing
    assert pd.to_datetime(m.utc,utc=True).dt.strftime("%Y%m%d").eq(day).all()
    if scope=="Pair033–049":
        assert m.pair.tolist()==list(range(33,50))
    if day=="20240510":
        assert m.qc.isin(["GLOBAL_ACTIVATION","SPATIAL_QC"]).sum()==12
    assert (folder/"tracking_contact_01.png").is_file()
    with Image.open(folder/"tracking.gif") as gif,ZipFile(folder/"tracking.zip") as z:
        assert gif.n_frames==n and z.testzip() is None and list(m.file)==z.namelist()
        assert all(z.read(f)==(folder/"frames"/f).read_bytes() for f in m.file)
    return dict(date=day,topic=topic,scope=scope,frames=n,exact=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--run-id",default="v01")
    p.add_argument("--scientific",action="store_true")
    a=p.parse_args()
    (scientific if a.scientific else exports)(OUT/a.run_id)
