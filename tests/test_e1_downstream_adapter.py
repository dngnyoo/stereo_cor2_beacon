"""Contract checks against the archived E1 detection and track payloads."""
import os
from pathlib import Path
import subprocess
import tempfile


def test_adapter_rejects_predicted_or_invalid_ownership():
    root = Path(__file__).resolve().parents[1]
    main = root.parent/"stereo_cor2_clean"
    source = """
from types import SimpleNamespace
import numpy as np
import pandas as pd
from experiments.ret_tracking.run_e1_pipeline_catalog_validation import adapt_ret
valid = np.ones((1, 2, 2), bool)
valid[0, 1, 1] = False
ts = '2024-05-03T00:00:00Z'
det = SimpleNamespace(patch_activation_grid4=valid,
                      frame_cache=[dict(pair_idx=1,timestamp=ts)])
states = pd.DataFrame([dict(frame=0, pair=1,timestamp=ts, track_id=1, observed=False)])
for loc, error in [((0,1,1), 'outside'), ((0,0,0), 'Predicted owner')]:
    owner = np.zeros(valid.shape, int)
    owner[loc] = 1
    try:
        adapt_ret(det, owner, states, 'RET-test')
    except ValueError as exc:
        assert error in str(exc)
    else:
        raise AssertionError('Invalid ownership was accepted')
"""
    env = dict(os.environ, PYTHONPATH=f"{main}:{root}", PYTHONDONTWRITEBYTECODE="1")
    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run([main/".venv/bin/python", "-c", source], cwd=tmp, env=env, check=True)
