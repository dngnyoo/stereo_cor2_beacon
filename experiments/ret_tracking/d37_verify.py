"""Direct D34 parity and chronological D37 export checks."""
import argparse
import csv
import gzip
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image

from experiments.ret_tracking.d33_inputs import d29
from experiments.ret_tracking.d35_audit import D34
from experiments.ret_tracking.d37_review import TOPICS
from experiments.ret_tracking.run_d37 import OUT


def parity(root):
    cases=[]
    for day in d29.DAYS:
        loc=root/day/"G0"
        archive=D34/day/"B2-100"
        with gzip.open(loc/"decisions.jsonl.gz","rt") as f:
            recorded=[{k:v for k,v in a.items() if k not in ("mode","pair","frame")}
                      for a in map(json.loads,f) if a["mode"]=="T0"]
        with gzip.open(archive/"decisions.jsonl.gz","rt") as f:
            direct=[a["modes"]["C2"] for a in map(json.loads,f)]
        assert d29.base.fmt(recorded)==d29.base.fmt(direct)
        with np.load(loc/"ownership.npz") as a,np.load(archive/"ownership.npz") as b:
            i=list(a["methods"]).index("T0")
            j=list(b["methods"]).index("C2")
            for field in ("online","pending","delayed"):
                np.testing.assert_array_equal(a[field][i],b[field][j])
        cases.append(dict(date=day,frames=len(direct),decisions=True,online=True,pending=True,delayed=True))
    with (root/"T0_D34_exact_parity.csv").open("w") as f:
        writer=csv.DictWriter(f,fieldnames=list(cases[0]))
        writer.writeheader()
        writer.writerows(cases)


def exports(root):
    index=[]
    for d,n in (("20101212",33),("20240503",43),("20240510",43)):
        for topic in TOPICS if d=="20101212" else TOPICS[:5]:
            path=root/d/"animations"/topic
            with (path/"target_manifest.csv").open() as f:
                table=list(csv.DictReader(f))
            pair=[int(a["pair"]) for a in table]
            utc=[a["utc"] for a in table]
            png=[a["filename"] for a in table]
            qc=sum(a["qc"] in ("GLOBAL_ACTIVATION","SPATIAL_QC") for a in table)
            assert len(table)==n and len(set(pair))==n and len(set(utc))==n
            assert sorted(pair)==pair and sorted(utc)==utc
            assert all(a.startswith(f"{d[:4]}-{d[4:6]}-{d[6:]}") for a in utc)
            assert d!="20240510" or qc==12
            assert sorted(x.name for x in (path/"frames").glob("*.png"))==sorted(png)
            with ZipFile(path/"tracking.zip") as zipf,Image.open(path/"tracking.gif") as gif:
                assert zipf.testzip() is None and zipf.namelist()==png and gif.n_frames==n
                assert all(zipf.read(p)==(path/"frames"/p).read_bytes() for p in png)
            assert (path/"contact_sheet.png").is_file()
            index.append(dict(date=d,topic=topic,frames=n,qc_excluded=qc,verified=True))
    with (root/"verified_exports.csv").open("w") as f:
        writer=csv.DictWriter(f,fieldnames=list(index[0]))
        writer.writeheader()
        writer.writerows(index)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--run-id",default="v01")
    parser.add_argument("--parity-only",action="store_true")
    args=parser.parse_args()
    root=OUT/args.run_id
    parity(root)
    if not args.parity_only:
        exports(root)
