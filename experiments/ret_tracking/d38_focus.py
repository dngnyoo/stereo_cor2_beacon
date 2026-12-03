"""Controlled radial profiles and focused continuation diagnostics."""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from experiments.ret_tracking.d30_ridge import corridor
from experiments.ret_tracking.d33_model import Witness
from experiments.ret_tracking.d38_relative import MODES,gate,native_corridors,relative


def analytic(root):
    r=np.arange(22.,123.)
    g=lambda mu,s:np.exp(-.5*((r-mu)/s)**2)
    cases={
        "narrow":(g(60,2),60.,None),"broad_low_s2":(g(62,24),62.,None),
        "far_tail":(g(72,2),52.,None),"flat_diffuse":(np.full(len(r),1e-10),62.,None),
        "weak_concentrated":(1e-10*g(62,2),62.,None),
        "equal_maxima":(g(46,1.2)+g(88,1.2),46.,None),
        "front_weaker_than_trailing":(g(46,3)+.38*g(86,4),86.,None),
        "brightness_reversal":(.38*g(46,3)+g(86,4),86.,None),
        "fov_truncated":(g(114,8),95.,r<102),
        "fractional":(g(58.5,2),58.5,None),
        "masked_gap":(g(62,7),62.5,(r<59)|(r>63)),
    }
    rows=[]; arrays={}
    for case,(p,rp,valid) in cases.items():
        valid=np.ones(len(r),bool) if valid is None else valid
        mass=float(p[valid].sum())
        q=p[None,:]
        w=Witness(0,0,0,0.,1.,q/mass,valid[None,:],np.asarray([.025]),q/mass,mass)
        y=native_corridors(w)[0]
        ep,n=corridor(p,valid,np.array([rp]),r,2)
        raw=float(ep[0]*5)
        s2=float(ep[0]/mass)
        row=dict(raw=raw,samples=int(n[0]),qualified=bool(n[0] and s2>=.025),angular_eligible=True)
        diag=relative(raw,y,r,rp)
        rows.append(dict(case=case,predicted=rp,raw=raw,s2=s2,**diag,
            **{mode:gate(mode,row,diag,1.) for mode in MODES[:6]}))
        arrays[case]=y
    pd.DataFrame(rows).to_csv(root/"synthetic"/"broad_profile_controls.csv",index=False)
    np.savez_compressed(root/"synthetic"/"broad_profile_controls.npz",radius=r,**arrays)


def figures(root):
    for day in ("20101212","20240503","20240510"):
        loc=root/day/"G0"
        a=pd.read_csv(loc/"original_history_relative_audit.csv")
        fig,axes=plt.subplots(1,3,figsize=(12,4),layout="constrained")
        for label,mask in (("Original selected",a.reason.isin(["fixed","refined"])),
                           ("Original ineligible",~a.eligible)):
            b=a[mask&a.denominator_positive]
            for ax,key in zip(axes,("absolute","s2","e_max")):
                ax.scatter(b[key],b.relative,s=8,alpha=.55,label=label)
                ax.set(xlabel=key,ylabel="Predicted / maximum")
                ax.axhline(.5,lw=.6,ls=":",c="grey")
                ax.legend(fontsize=7)
        fig.savefig(loc/"raw_s2_maximum_relative.png",dpi=125)
        plt.close(fig)
    folder=root/"20101212"/"focused"
    folder.mkdir()
    a=pd.read_csv(root/"20101212/G0/frames.csv")
    a=a[a.pair.between(33,50)]
    fig,axes=plt.subplots(2,1,figsize=(11,7),layout="constrained",sharex=True)
    for m in ("M0","M1","M3","M4","M5","M6-A","M6-B"):
        b=a[a["mode"]==m]
        for ax,k in zip(axes,("main_science","upper_left_science")):
            ax.plot(b.pair,b[k],label=m,marker=".",lw=.9)
            ax.set_ylabel(k.replace("_"," "))
    axes[-1].set_xlabel("RET Pair")
    axes[0].legend(fontsize=8,ncol=4)
    fig.savefig(folder/"continuation_timeline.png",dpi=120)
    plt.close(fig)


if __name__=="__main__":
    root=Path(sys.argv[1])
    analytic(root)
    figures(root)
