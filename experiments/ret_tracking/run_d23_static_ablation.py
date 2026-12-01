"""Compare four D1-F1 static references with shared trajectory samples."""
import argparse
import json
from pathlib import Path
import resource
from time import perf_counter

import numpy as np
import pandas as pd

from experiments.ret_tracking import run_d22_online_ret as base
from experiments.ret_tracking.d1f_temporal_decay_engine import compute_d1f_volumes_at_t
from experiments.ret_tracking.d1_score_volume_engine import get_trailing_window_indices

OUT = base.raw.RESULTS / "ret_d23_static_ablation"
FOCUS = {"20101212": (33, 34, 36, 38, 40, 42, 44, 49),
         "20240503": (103, 110, 121, 124), "20240510": (122, 132, 134, 137)}
ANGLES = {"20101212": (40, 100, 110, 210), "20240503": (110, 230, 260),
          "20240510": (40, 60, 90)}


def select(volume, current, velocities, mode):
    score = [volume["d_neff"], volume["s_out_neff"], volume["local_diff"],
             volume["half_diff"]][mode]
    local = mode == 2
    n = volume["local_n_valid" if local else "n_valid"]
    ok = np.isfinite(score) & (n > 0) & current[..., None]
    valid = ok.any(axis=-1)
    idx = np.argmax(np.where(ok, score, -1e9), axis=-1)

    def gather(key):
        values = np.take_along_axis(volume[key], idx[..., None], axis=-1)[..., 0]
        return np.where(valid, values, np.nan).astype(np.float32)

    signed = np.where(valid, np.take_along_axis(score, idx[..., None], axis=-1)[..., 0], np.nan)
    return dict(evidence=np.maximum(signed, 0), valid=valid, signed=signed,
                velocity=np.where(valid, velocities[idx], np.nan).astype(np.float32),
                outward=gather("s_out_neff"), static=gather("s_stat_neff"),
                local_outward=gather("local_outward"), local_static=gather("local_static"),
                n_valid=gather("local_n_valid" if local else "n_valid"),
                trajectory_n_valid=gather("n_valid"), local_n_valid=gather("local_n_valid"),
                n_eff=gather("local_n_eff" if local else "n_eff"),
                radius_min=gather("radius_min"), radius_max=gather("radius_max"),
                rho_opt=gather("rho_opt"), candidate_count=gather("candidate_count"))


def run(root, day, polarity):
    start = perf_counter()
    old = base.OUT / "v01" / day
    loc = root / day
    loc.mkdir(parents=True, exist_ok=True)
    kind = "PNA".index(polarity)
    with np.load(old / "inputs.npz") as f:
        a = {k: f[k] for k in f.files if k != "signed_z"}
    p, valid, radius, ts = a["polar"][kind], a["polar_valid"], a["radius_px"], a["ts"]
    maps = [[] for _ in range(4)]
    rows, times = [], []
    for i, pair in enumerate(a["pair"]):
        tick = perf_counter()
        win, segment = get_trailing_window_indices(ts, i, 6.)
        v = compute_d1f_volumes_at_t(p, valid, radius, ts, i, win, base.VELOCITY,
                                     float(a["rsun"]), 3., static_ablation=True)
        elapsed = perf_counter() - tick
        for mode in range(4):
            maps[mode].append(select(v, valid[i].T, base.VELOCITY, mode))
        equal = (v["local_n_valid"] == v["n_valid"]) & valid[i].T[..., None] & (v["n_valid"] > 0)
        affected = (v["local_n_valid"] < v["n_valid"]) & valid[i].T[..., None]
        times.append(dict(pair=pair, history=len(win), segment=segment, seconds=elapsed,
                          outward=v["ablation_timing"][0], local=v["ablation_timing"][1],
                          maximum=v["ablation_timing"][2], common_cells=np.count_nonzero(equal),
                          affected_cells=np.count_nonzero(affected)))
        if pair in FOCUS[day]:
            fields = ("d_neff", "s_out_neff", "s_stat_neff", "rho_opt", "n_valid", "n_eff",
                      "local_outward", "local_static", "local_diff", "local_n_valid", "local_n_eff",
                      "half_diff", "candidate_count", "radius_min", "radius_max")
            for pa in ANGLES[day]:
                for target_r in (5., 8., 11.):
                    r = int(np.argmin(abs(a["radius_rsun"] - target_r)))
                    for j, speed in enumerate(base.VELOCITY):
                        rows.append(dict(pair=pair, pa=pa, radius_px=radius[r],
                                         radius_rsun=a["radius_rsun"][r], velocity=speed,
                                         publication_valid=bool(a["accepted"][i] and valid[i,r,pa]),
                                         **{k: v[k][pa,r,j] for k in fields}))
        del v
        if i % 15 == 0:
            print(day, polarity, i, len(ts), flush=True)
    parity = {}
    for mode, frames in enumerate(maps):
        dest = loc / f"S{mode}-{polarity}"
        dest.mkdir()
        data = {key: np.stack([x[key] for x in frames]) for key in frames[0]}
        mask = data["valid"] & a["accepted"][:, None, None]
        if mode == 0:
            with np.load(old / f"E{kind}" / "evidence.npz") as orig:
                for key in ("evidence", "signed", "velocity", "outward", "static",
                            "n_valid", "n_eff", "valid"):
                    np.testing.assert_array_equal(data[key], orig[key], err_msg=key)
                np.testing.assert_array_equal(mask, orig["publication_valid"])
            parity = dict(frames=len(ts), exact=True)
        for prefix, axis in (("pa_time", 2), ("radius_time", 1)):
            for key, values in zip(("sum", "max", "support"), base.raw.project(data["evidence"], mask, axis)):
                data[f"{prefix}_{key}"] = values
        np.savez_compressed(dest / "evidence.npz", **data, publication_valid=mask,
                            utc_ns=a["timestamp_ns"], pair=a["pair"], radius_px=radius,
                            radius_rsun=a["radius_rsun"], channels_kms=base.VELOCITY)
        frames.clear()
    pd.DataFrame(rows).to_csv(loc / f"velocity_{polarity}.csv", index=False)
    pd.DataFrame(times).to_csv(loc / f"timing_{polarity}.csv", index=False)
    paths = [old/"inputs.npz", old/f"E{kind}"/"evidence.npz", Path(__file__),
             Path(__file__).with_name("d1f_temporal_decay_engine.py")]
    (loc / f"{polarity}_runtime.json").write_text(json.dumps(dict(seconds=perf_counter()-start,
        rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024, parity=parity,
        sha256={str(x):base.raw.sha(x) for x in paths}), indent=2)+"\n")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--date", choices=base.raw.DAYS, required=True)
    p.add_argument("--polarity", choices=tuple("PNA"), required=True)
    p.add_argument("--run-id", default="v01")
    a = p.parse_args()
    run(OUT/a.run_id, a.date, a.polarity)


if __name__ == "__main__":
    main()
