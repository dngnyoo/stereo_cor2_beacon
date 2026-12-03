"""Compare freshly optimized F3 A2 with D36 on identical observations."""
from pathlib import Path
import resource
import sys
from time import perf_counter

import numpy as np

from experiments.ret_tracking.d29_gaussian import candidates, choose
from experiments.ret_tracking.d33_inputs import load, d29
from experiments.ret_tracking.d36_fit import METHODS, sequential
from experiments.ret_tracking.run_d31 import write


def run(root):
    rows = []
    for day in d29.DAYS:
        d,*_ = load(day,"B2-100")
        ii = np.flatnonzero(d.target & np.isfinite(d.projection).any(axis=1))
        for i in ii:
            y = d.projection[i]
            start = perf_counter()
            base, seen, reason = choose(candidates(y,d.pa,True),100)
            rows.append(dict(date=day,pair=int(d.pairs[i]),mode="E0",k=base["k"],seconds=perf_counter()-start,
                attempts=len(seen)-1,rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024))
            for m in ("E1","E2","E3","E5","E7"):
                start = perf_counter()
                a = sequential(y,d.pa,*METHODS[m],trace=True)
                rows.append(dict(date=day,pair=int(d.pairs[i]),mode=m,k=a["k"],seconds=perf_counter()-start,
                    attempts=len(a["attempts"]),rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024))
    write(root/"fresh_optimizer_benchmark.csv",rows)


if __name__=="__main__":
    run(Path(sys.argv[1]))
