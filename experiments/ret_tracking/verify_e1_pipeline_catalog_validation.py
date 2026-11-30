"""Verify saved output identities and catalog denominators for the E1 matrix."""
import argparse
import json

import numpy as np
import pandas as pd

from experiments.ret_tracking.run_e1_pipeline_catalog_validation import DETECTION, D2I, METHODS, OUT, ROOT


def verify(runs):
    for day,attempt in runs:
        root=OUT/attempt/day
        seq=pd.read_csv(root/"observation_manifest.csv")
        index={pair:i for i,pair in enumerate(seq.pair_index)}
        detected=np.load(ROOT/DETECTION[day]/"patch_state_p04.npy",mmap_mode="r")==1
        daily=pd.read_csv(root/"daily_pipeline_summary.csv")
        metrics=pd.read_csv(root/"external_catalog_metrics.csv")
        assert len(daily)==8 and daily.status.eq("COMPLETED").all()
        available=metrics[metrics.status.eq("COMPLETED")]
        assert (available.matches<=available.evaluable_reference).all()
        assert (available.matches<=available.considered_predictions).all()
        for method,original in METHODS.items():
            tracked=root/method
            own=np.load(tracked/"owners.npy",mmap_mode="r")
            assert not np.any((own>0)&~detected)
            if method!="B0":
                arch=np.load(D2I/"arrays"/f"{day}_{original}_track_ownership_masks.npy",mmap_mode="r")
                np.testing.assert_array_equal(own,arch)
            states=pd.read_csv(tracked/"track_states.csv").query("state == 'OBSERVED'")
            observed={(index[r.pair_index],r.track_id) for r in states.itertuples()}
            assert all((i,tid) in observed for i,grid in enumerate(own) for tid in np.unique(grid) if tid>0)
            off=np.load(tracked/"OFF/recovery_union.npy",mmap_mode="r")
            on=np.load(tracked/"ON/recovery_union.npy",mmap_mode="r")
            assert not np.any(off&~on)
            for mode in ("OFF","ON"):
                target=tracked/mode
                matched=available[available.configuration.eq(method)&available.recovery.eq(mode)]
                for row in matched.itertuples():
                    path=target/"validation"/row.catalog/"matched_events.csv"
                    chosen=pd.read_csv(path)
                    assert len(chosen)==row.matches
                    left,right=("seeds_event_id","detected_event_id") if row.catalog=="SEEDS" else ("catalog_event_id","event_id")
                    assert chosen[left].is_unique and chosen[right].is_unique
                global_output=target/"validation/main_stage09/summary.json"
                assert json.loads(global_output.read_text())["global_frames"]["anchors"]>0
        print(f"{day}: 8 downstream configurations; ownership and matching contracts passed")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("run",nargs="+",help="DATE:ATTEMPT")
    a=p.parse_args()
    verify([value.split(":",1) for value in a.run])
