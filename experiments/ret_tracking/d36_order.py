"""Order and exclusion edge cases kept separate from the primary fits."""
from pathlib import Path
import sys

import numpy as np

from experiments.ret_tracking.d26_angular import profiles
from experiments.ret_tracking.d36_fit import sequential
from experiments.ret_tracking.run_d31 import write

PA = np.arange(360.)


def g(*p):
    return profiles(p,PA).sum(axis=0)


def run(root):
    strong = g((110,22,22))
    fixtures = {
        "widely_separated": (strong+g((247,17,12))+2,2),
        "zero_bg_two": (g((110,22,22),(255,8,11)),2),
        "near_zero_bg": (strong+2e-5,1),
        "weak_below_b": (strong+g((250,28,4))+12,2),
        "weak_near_boundary": (strong+g((51,14,5))+1,2),
        "same_pa_stress": (strong+g((110,6,10))+2,2),
        "skewed_tail": (strong+g((159,32,9))+2,1),
        "narrow_adjacent_to_broad": (g((115,7,22),(147,43,17))+2,2),
        "wrap": (g((355,18,15),(28,8,9))+1,2),
        "largest_gaussian_peak_low_mass": (g((90,1,19),(240,22,9))+2,2),
    }
    output = []
    options = {"E7":{}, "strongest_first":{"first":True},
               "weakest_first":{"first":True,"reverse_first":True},
               "cap":{"cap":True}, "reciprocal":{"reciprocal":True},
               "B1-M0":{"policy":"B1/M0"},"B1-M1":{"policy":"B1/M1"}}
    for case,(y,truth) in fixtures.items():
        for mode,kw in options.items():
            a = sequential(y,PA,"background",0.,trace=True,**kw)
            output.append(dict(case=case,mode=mode,truth=truth,k=a["k"],r=a["r"],background=a["b"],
                excluded=int(np.any(a["masks"],axis=0).sum()),pa=[p[0] for p in a["p"]],
                accepted_seeds=[t["seed"] for t in a["attempts"] if t.get("selected")],
                failed_mass=sum(t["rejection"]=="mass" for t in a["attempts"]),stop=a["stop"]))
    write(root/"synthetic"/"edge_and_order_comparison.csv",output)


if __name__=="__main__":
    run(Path(sys.argv[1]))
