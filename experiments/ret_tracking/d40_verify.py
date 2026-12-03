"""Verify trajectory products, exports, and image-level causal isolation."""
import argparse
from copy import deepcopy
from zipfile import ZipFile

import numpy as np
import pandas as pd
from PIL import Image

from experiments.ret_tracking.d33_inputs import records
from experiments.ret_tracking.d40_overlay import Overlay,composite
from experiments.ret_tracking.d40_review import TOPICS,C
from experiments.ret_tracking.run_d40 import Inputs,OUT,D38


def verify(root):
    chrono=[]; causal=[]
    for day,n in (("20101212",33),("20240503",43),("20240510",43)):
        loc=root/day
        d=Inputs(day)
        for topic in TOPICS:
            folder=loc/"animations"/topic
            meta=pd.read_csv(folder/"target_manifest.csv")
            files=meta.filename.tolist()
            assert len(files)==n and meta.pair.is_monotonic_increasing and meta.pair.is_unique and meta.utc.is_monotonic_increasing
            assert pd.to_datetime(meta.utc,utc=True).dt.strftime("%Y%m%d").eq(day).all()
            qc=int(meta.qc.isin(["GLOBAL_ACTIVATION","SPATIAL_QC"]).sum())
            assert day!="20240510" or qc==12
            with Image.open(folder/"tracking.gif") as gif,ZipFile(folder/"tracking.zip") as z:
                assert gif.n_frames==n and z.testzip() is None and z.namelist()==files
                assert all(z.read(f)==(folder/"frames"/f).read_bytes() for f in files)
            assert (folder/"tracking_contact_01.png").is_file()
            chrono.append(dict(date=day,topic=topic,frames=n,qc=qc,verified=True))
        trace=[a for a in records(D38/day/"G0/decisions.jsonl.gz") if a["mode"]=="M0"]
        a=Overlay(trace,d.utc)
        for i in (int(np.flatnonzero(d.target)[10]),int(np.flatnonzero(d.target)[21])):
            other=deepcopy(trace)
            for row in other[i+1:]:
                row["objects"]=[]; row["expired"]=[]
            clock=d.utc.copy(); clock[i+1:]+=10**14
            changed=Overlay(other,clock)
            cropped=Overlay(trace[:i+1],d.utc[:i+1])
            for version in ("O0","O1"):
                rows=a.rows(i,mode=version)
                assert rows==changed.rows(i,mode=version)==cropped.rows(i,mode=version)
                assert all(j<=i for rs in rows.values() for j,_ in rs)
                bg=C.rd_image(d,i)
                original=composite(bg,i,d.utc,rows,lambda j,k:d.maps(j,k)[1],0,1.)
                def view(j,k):
                    vals=d.maps(j,k)[1]
                    return vals if j<=i else -10*vals
                after=composite(bg,i,clock,changed.rows(i,mode=version),view,0,1.)
                np.testing.assert_array_equal(after,original)
                causal.append(dict(date=day,pair=d.pair[i],mode=version,byte_equal=True,scope="prefix+future_RD_Q_UTC_membership"))
        check=pd.read_csv(loc/"G0/causality.csv")
        assert len(check)==18 and check.exact.all()
    pd.DataFrame(chrono).to_csv(root/"verified_exports.csv",index=False)
    pd.DataFrame(causal).to_csv(root/"overlay_causality.csv",index=False)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--run-id",default="v01")
    a=p.parse_args()
    verify(OUT/a.run_id)
