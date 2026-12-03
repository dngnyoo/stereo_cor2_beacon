"""Focused post-fit refinement and observation-local deterministic replays."""
from pathlib import Path
import sys

import numpy as np

from experiments.ret_tracking.d26_angular import TOL, optimize, profiles
from experiments.ret_tracking.d29_gaussian import audit, model_residual
from experiments.ret_tracking.d33_inputs import load, records, d29
from experiments.ret_tracking.d36_fit import METHODS, sequential, support
from experiments.ret_tracking.run_d31 import write


def refinement(y, pa, fit):
    valid = np.isfinite(y)
    scale = y[valid].max() or 1.
    x = y[valid]/scale
    energy = x@x or 1.
    p = np.asarray(fit["p"])/[1,1,scale]
    q, opt = optimize(p,x,pa[valid],energy,background=True,details=True)
    err,b = model_residual(q,x,pa[valid],True)
    r = float(err@err/energy)
    p_native = q*[1,1,scale]
    mass = audit(p_native,b*scale,y,pa)[3]
    old = np.asarray(fit["masks"],dtype=bool)
    new = [support(p,b,pa,"background") for p in q]
    centers = np.round(q[:,0]).astype(int)%360
    assigned = np.round(np.asarray(fit["p"])[:,0]).astype(int)%360
    valid_centers = bool(valid[centers].all())
    # Preserve both the original discovery masks and forward exclusion in the refined model.
    forbidden = any(old[:j,centers[j]].any() or
                    any(new[a][centers[j]] for a in range(j)) for j in range(len(q)))
    reason = ("excluded_center" if forbidden or not valid_centers else
              "mass" if (mass<100).any() else "objective" if fit["r"]-r<=TOL else "")
    return dict(k=len(p),previous_r=fit["r"],proposed_r=r,gain=fit["r"]-r,accepted=not reason,
                reason=reason,old_pa=assigned.tolist(),new_pa=centers.tolist(),optimizer=int(opt.status))


def main(root):
    tests = []
    refine = []
    for day in d29.DAYS:
        d,*_ = load(day,"B2-100")
        source = records(root/day/"fitting/search.jsonl.gz")
        selected = [36,37,42,43] if day=="20101212" else [103,120] if day=="20240503" else [130,134]
        for a in source:
            if a["pair"] not in selected or a["mode"] not in ("E2","E3","E5","E7"):
                continue
            i = a["frame"]
            complete = d.projection
            future = complete.copy()
            future[i+1:] *= 2
            cut = complete[:i+1]
            rule, alpha = METHODS[a["mode"]]
            reruns = [sequential(x[i],d.pa,rule,alpha,trace=True) for x in (cut,future)]
            keys = tuple(reruns[0])
            archived = {k:a[k] for k in keys}
            exact = all(d29.base.fmt(r)==d29.base.fmt(archived) for r in reruns)
            assert exact
            tests.append(dict(date=day,pair=a["pair"],mode=a["mode"],prefix=True,future_evidence=True,
                              exact_parameters_masks_seeds_rejections=True))
            if day=="20101212" and a["mode"]=="E7" and a["k"]:
                refine.append(dict(date=day,pair=a["pair"],**refinement(complete[i],d.pa,a)))
    write(root/"fit_causal_refits.csv",tests)
    write(root/"focused_refinement.csv",refine)


if __name__=="__main__":
    main(Path(sys.argv[1]))
