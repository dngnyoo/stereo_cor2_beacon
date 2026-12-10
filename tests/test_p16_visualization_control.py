import json
from pathlib import Path
from unittest.mock import patch
import numpy as np
import pandas as pd
from cme_pipeline.stages.detection.p16_spatial_diagnostics import run

def test_p16_visualization_modes_preserve_metrics(tmp_path):
    pre = tmp_path / "pre"
    det = tmp_path / "det"
    pre.mkdir()
    det.mkdir()
    n = 8
    times = pd.date_range("2024-05-03", periods=n, freq="30min", tz="UTC")
    pd.DataFrame({"pair_index":range(n),"end_time":times}).to_csv(pre/"01_rd_manifest.csv",index=False)
    np.save(pre/"north_up_RD_DNs_per_second.npy",np.zeros((n,256,256)))
    np.save(pre/"north_up_pair_valid_masks.npy",np.ones((n,256,256),bool))
    pd.DataFrame({"pair_index":range(n),"T24_p16":[1.]*n,"status":["VALID"]*n,
                  "active_fraction_pre":[.1]*n}).to_csv(det/"frame_detection_summary.csv",index=False)
    (det/"detection_metadata.json").write_text(json.dumps(dict(
        detector="d4",input_dir=str(pre),requested_date="20240503",denoiser="gaussian")))
    scores = np.arange(256).reshape(16,16)/100
    with patch("cme_pipeline.stages.detection.p16_spatial_diagnostics._smooth_and_z",return_value=(np.zeros((256,256)),None,None,None)), patch("cme_pipeline.stages.detection.p16_spatial_diagnostics._scores",return_value=(scores,np.ones((16,16),bool))):
        for mode in ("off","diagnostic","all"):
            run(det,tmp_path/mode,visualize=mode,focus_pair=3)
    original = (tmp_path/"all/p16_spatial_metrics.csv").read_bytes()
    for mode,count in (("off",0),("diagnostic",7),("all",9)):
        folder = tmp_path/mode
        assert (folder/"p16_spatial_metrics.csv").read_bytes()==original
        assert (folder/"experiment_metadata.json").is_file()
        assert len(list(folder.rglob("*.png")))==count
    assert (tmp_path/"diagnostic/grids/pair_003.png").is_file()
