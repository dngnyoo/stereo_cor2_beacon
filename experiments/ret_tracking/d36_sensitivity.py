"""Plot support widths and focused sensitivity against unchanged archived fits."""
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from experiments.ret_tracking.d33_inputs import d29


def run(root):
    for day in d29.DAYS:
        loc = root/day/"diagnostics"
        w = pd.read_csv(loc/"effective_width_summary.csv")
        f = pd.read_csv(root/day/"fitting/fit_summary.csv")
        pair = f[f["mode"]=="B1-M1"].pair
        f = f[f.pair.isin(pair)]
        fig, axes = plt.subplots(2,2,figsize=(12,7),layout="constrained")
        for mode in ("E3","E5","E7"):
            v = w[w["mode"]==mode]
            width = sorted(v.half_width[np.isfinite(v.half_width)])
            axes[0,0].plot(width,np.arange(1,len(width)+1)/len(width),label=mode)
            axes[0,1].hist(v.excluded,bins=np.arange(-.5,361,15),histtype="step",label=mode)
        axes[0,0].set(xlabel="Finite analytic half-width (degrees)",ylabel="Empirical CDF")
        axes[0,1].set(xlabel="Native excluded bins",ylabel="Count")
        for mode in ("E7","B1-M0","B1-M1","cap","reciprocal","disjoint","E7-200"):
            v = f[f["mode"]==mode]
            axes[1,0].plot(v.pair,v.background,marker=".",label=mode)
            axes[1,1].plot(v.pair,v.wedge_q,marker=".",label=mode)
        axes[1,0].set(xlabel="Pair",ylabel="Shared background")
        axes[1,1].set(xlabel="Pair",ylabel="Q in PA20–80° diagnostic wedge")
        for ax in axes.flat:
            ax.legend(fontsize=7)
        fig.savefig(loc/"background_width_sensitivity.png",dpi=115)
        plt.close(fig)


if __name__ == "__main__":
    run(Path(sys.argv[1]))
