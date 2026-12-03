"""Run D36 fits and reuse the unchanged D35 C2 replay contract."""
import argparse
import gzip
import json
from pathlib import Path
import resource
from time import perf_counter

import numpy as np

from experiments.ret_tracking import d29_gaussian as joint, run_d35
from experiments.ret_tracking.d26_angular import profiles
from experiments.ret_tracking.d33_inputs import load, d29
from experiments.ret_tracking.d35_synthetic import fixtures
from experiments.ret_tracking.d36_fit import ALPHAS, METHODS, sequential
from experiments.ret_tracking.run_d31 import frame_at, write

OUT = Path("experiments/ret_tracking/results/ret_d36_sequential_angular_exclusion")
CONTROLS = {
    "cap": {"cap": True}, "fallback": {"fallback": True}, "reject_empty": {"reject_empty": True},
    "B1-M0": {"policy": "B1/M0"}, "B1-M1": {"policy": "B1/M1"},
    "reciprocal": {"reciprocal": True}, "disjoint": {"disjoint": True}, "first": {"first": True},
}


def compare(y, pa, focus=False, archived=None):
    path = list(joint.candidates(y, pa, True))
    for alpha in ALPHAS:
        name = "E0" if alpha == .01 else f"F3-{alpha:g}"
        rows = [dict(row, j=row["r"]+alpha*row["k"]) for row in path]
        result, _, stop = joint.choose(rows, 100)
        if name == "E0" and archived is not None:
            assert result["p"] == archived["parameters"] and result["b"] == archived["background"]
            assert result["r"] == archived["r"]
        yield name, dict(result, stop=stop, count_path=rows if focus else [])
    for name, (rule, alpha) in METHODS.items():
        yield name, sequential(y, pa, rule, alpha, trace=focus)
    if focus:
        for name, kw in CONTROLS.items():
            yield name, sequential(y, pa, "background", 0., trace=True, **kw)
        for name in ("E3", "E7"):
            rule, alpha = METHODS[name]
            yield name+"-200", sequential(y, pa, rule, alpha, 200, trace=True)


def fitting(root, day, focused=False):
    d, _, _, archive, inputs = load(day, "B2-100")
    loc = root/day/("focused" if focused else "fitting")
    loc.mkdir(parents=True)
    table = []
    start = perf_counter()
    with gzip.open(loc/"models.jsonl.gz","wt") as models, gzip.open(loc/"search.jsonl.gz","wt") as log:
        for i, pair0 in enumerate(d.pairs):
            pair = int(pair0)
            focus = pair in run_d35.FOCUS[day]
            if focused and not focus:
                continue
            y = d.projection[i]
            if np.isfinite(y).any():
                planned = compare(y, d.pa, focus, archive[i])
            else:
                names = ["E0", *[f"F3-{a:g}" for a in ALPHAS[1:]], *METHODS]
                planned = ((name, dict(k=0,p=[],b=0.,r=0.,j=0.,mass=[],stop="invalid")) for name in names)
            tick = perf_counter()
            for name, fit in planned:
                row = archive[i] if name == "E0" else run_d35.model(fit,pair,i,name)
                models.write(d29.base.fmt(dict(mode=("O0" if name=="E0" else name),frame=i,pair=pair,model=row))+"\n")
                if focus:
                    log.write(d29.base.fmt(dict(mode=name,frame=i,pair=pair,**fit))+"\n")
                x, keep, _, f = frame_at(d,i,row)
                wedge = (d.pa >= 20) & (d.pa <= 80)
                pr = run_d35.pairs(x,keep,f,d.pa,y)
                table.append(dict(mode=name,frame=i,pair=pair,target=bool(d.target[i]),
                    k=fit["k"], r=fit["r"], j=fit["j"], background=fit["b"], stop=fit["stop"],
                    mass=sum(fit["mass"]), wedge_q=float(f.q[:,wedge].sum()),
                    wedge_components=sum(20<=q[0]<=80 for q in f.params),
                    q_iou=max((a["spatial_q_iou"] for a in pr),default=0),
                    angular_containment=max((a["angular_containment"] for a in pr),default=0),
                    profile_containment=max((a["O3"] for a in pr),default=0),
                    seconds=perf_counter()-tick))
                tick = perf_counter()
            if focused or i % 10 == 0:
                print(day,pair,flush=True)
    write(loc/"fit_summary.csv",table)
    (loc/"inputs.json").write_text(json.dumps({str(f):d29.raw.sha(f) for f in inputs},indent=2))
    (loc/"runtime.json").write_text(json.dumps(dict(seconds=perf_counter()-start,
        rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)))


def synthetic(root):
    loc = root/"synthetic"
    loc.mkdir(parents=True)
    result = []
    for name, truth, y in fixtures():
        pa = np.arange(360.)
        for mode, fit in compare(y, pa, True):
            result.append(dict(case=name,truth=truth,mode=mode,k=fit["k"],r=fit["r"],b=fit["b"],mass=sum(fit["mass"])))
    write(loc/"fit_summary.csv", result)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("focus","fit","track","synthetic"))
    parser.add_argument("--date")
    parser.add_argument("--run-id",default="v01")
    args = parser.parse_args()
    root = OUT/args.run_id
    if args.stage == "track":
        run_d35.REPRESENTATIVES = ("O0","E1","E2","E3","E5","E7","F3-0")
        run_d35.tracking(root,args.date)
    elif args.stage == "synthetic":
        synthetic(root)
    else:
        fitting(root,args.date,args.stage=="focus")


if __name__ == "__main__":
    main()
