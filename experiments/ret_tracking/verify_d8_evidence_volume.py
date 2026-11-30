"""Verify D8 artifacts, D6-H peak values and the preservation checkpoint."""
import argparse
import base64
import csv
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
from PIL import Image

from experiments.ret_tracking.run_d8_evidence_volume import OUT, DAYS, D2I


def verify(root):
    report=[]
    height=pd.read_csv(D2I.parent/"ret_d6h_height_based_gaussian_fitting"/"v01"/"gaussian_candidate_parameters.csv")
    for day in DAYS:
        d=root/day
        with np.load(d/"evidence_volume.npz") as a:
            p,valid=a["evidence"],a["spatial_valid"]
            y=a["radial_sum"]
            q=height.query("date==@date_num",local_dict=dict(date_num=int(day))).drop_duplicates(["frame","initial_peak"])
            observed=y[q.frame,q.initial_peak]
            np.testing.assert_allclose(observed,q.raw_height,rtol=2e-14,atol=2e-14)
            html=(d/"evidence_explorer.html").read_text()
            obj=json.loads(html.split("const d=",1)[1].split(";\n",1)[0])
            displayed=np.frombuffer(base64.b64decode(obj["value"]),dtype="<f4").reshape(p.shape)
            np.testing.assert_array_equal(displayed,np.where(valid,p,np.nan))
            report.append(dict(date=day,matched_d6h_unique_peak_samples=len(q),
                               peak_value_max_abs_error=float(np.max(abs(observed-q.raw_height.to_numpy()),initial=0.)),
                               html_payload_exact=True))
    with ZipFile(root/"diagnostic_pngs.zip") as z:
        assert z.testzip() is None
        assert len(z.namelist())==len(list(root.glob("*/*.png")))
    with Image.open(root/"20101212"/"representative.gif") as gif:
        assert gif.n_frames==12
    with Path("experiments/ret_tracking/docs/RET_D7_CHECKPOINT_SHA256.csv").open() as f:
        count=0
        for item in csv.DictReader(f):
            if "ret_d7_motion_aware_gaussian_fitting/v03" in item["path"]:
                with Path(item["path"]).open("rb") as source:
                    assert hashlib.file_digest(source,"sha256").hexdigest()==item["sha256"]
                count+=1
        assert count>0
    pd.DataFrame(report).to_csv(root/"d6h_and_explorer_verification.csv",index=False)
    print("D7 v03 SHA-256 files:",count,"| D6-H, explorer payload, GIF and PNG ZIP verified")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--run-id",required=True)
    verify(OUT/p.parse_args().run_id)
