"""Summarize controlled reference continuity and validate saved D2-J masks."""

import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from experiments.ret_tracking.d2_front_kinematics import compute_track_kinematics
from experiments.ret_tracking.d2j_whole_cme_h2 import BASE
from experiments.ret_tracking.render_d2i_visualization_v2 import Inputs
from experiments.ret_tracking.run_d2g_real_data_diagnostic import load_st0_volume
from experiments.ret_tracking.run_d2j_whole_cme_h2 import DETECTION, D2I, OUT, VARIANTS


def summarize(day):
    folder = OUT/day
    data = Inputs(day)
    frames = pd.read_csv(folder/"frames.csv.gz")
    tracks = pd.read_csv(folder/"tracks.csv.gz")
    h2 = pd.read_csv(folder/"h2.csv.gz")
    old_fits = pd.read_csv(D2I/"tables"/f"{day}_fits.csv.gz")
    old_fits = old_fits.sort_values("candidate")
    idx = {i:rows.track_id.to_numpy() for i,rows in old_fits.groupby("frame")}
    h2["component_ids"] = [str(sorted(idx[r.frame][int(j)] for j in r.members.strip("[]").split(",")))
                           for r in h2.itertuples()]
    h2["radial_width_bound"] = np.isclose(h2.sigma_r_px,1) | np.isclose(h2.sigma_r_px,60)
    h2["curvature_bound"] = np.isclose(h2.c.abs(),.04)
    for _,g in h2.groupby(["variant","margin","component_ids"]):
        g = g.sort_values("frame")
        for column in ("sigma_r_px","c"):
            h2.loc[g.index,f"delta_{column}"] = g[column].diff().where(g.frame.diff().eq(1))
    h2.to_csv(folder/"h2_temporal_diagnostics.csv.gz",index=False)

    by_track, lifecycle = [], []
    for (v,m),g in frames.groupby(["variant","method"]):
        mask = np.load(folder/f"{v}_{m}_patch_owners.npy",mmap_mode="r")
        ref = np.load(folder/f"{v}_{m}_reference.npy",mmap_mode="r")
        indices = g.frame.to_numpy()
        assert mask.shape == (len(g),64,64)
        assert not np.any((mask>0)&(data.states[indices]!=1))
        np.testing.assert_array_equal(np.count_nonzero(mask,axis=(1,2)),g.all_assigned)
        np.testing.assert_array_equal(np.count_nonzero(ref,axis=(1,2)),g["count"])
        if v=="J0":
            np.testing.assert_array_equal(mask,data.owners[1 if m=="normalized" else 3][indices])
        for i,grid,reference,r in zip(indices,mask,ref,g.itertuples()):
            on_frame = tracks[(tracks.frame==i)&(tracks.variant==v)]
            assert set(np.unique(grid))-{0} <= set(on_frame[on_frame.observed].track_id)
            if r.n_ref==0:
                assert not reference.any()
            if v != "J0" and pd.notna(r.track_id):
                assert r.track_id in set(on_frame.track_id)
                assert r.track_id in set(on_frame[on_frame.origin.eq("reference")].track_id)
            for t in on_frame.itertuples():
                by_track.append(dict(frame=i,pair=r.pair,variant=v,method=m,track_id=t.track_id,
                                     origin=t.origin,state=t.state,patch_count=int(np.count_nonzero(grid==t.track_id))))
    if day=="20101212":
        for (v,tid),g in tracks.groupby(["variant","track_id"]):
            if not g.origin.eq("reference").any():
                continue
            first = g.frame.min()
            last = g.frame.max()
            lifecycle.append(dict(variant=v,track_id=tid,birth_pair=int(data.manifest.pair_index.iloc[first]),
                                  observed_reference_pairs=str(g.loc[g.origin.eq("reference"),"pair"].tolist()),
                                  observed_other_pairs=str(g.loc[g.observed & ~g.origin.eq("reference"),"pair"].tolist()),
                                  predicted_pairs=str(g.loc[~g.observed,"pair"].tolist()),
                                  terminated_pair=int(data.manifest.pair_index.iloc[last+1]) if last+1 < len(data.manifest) else np.nan))
        pd.DataFrame(lifecycle).to_csv(folder/"reference_lifecycle.csv",index=False)
        speeds = []
        rsun = load_st0_volume(day)["rsun_px"]
        for (v,m),g in frames[frames.pair.between(34,37)].groupby(["variant","method"]):
            result = compute_track_kinematics(g.elapsed_unix.tolist(),g.leading_r_px.tolist(),g["count"].gt(0).tolist(),rsun)
            speeds.append(dict(variant=v,method=m,**result))
        pd.DataFrame(speeds).to_csv(folder/"early_patch_front_34_37.csv",index=False)
        timeline(folder,frames,h2)
    pd.DataFrame(by_track).to_csv(folder/"track_patch_counts.csv.gz",index=False)
    print(day,"verified all saved masks, component IDs, and observed ownership")


def timeline(folder, frames, h2):
    sub = frames[frames.pair.between(33,47)]
    fig,axs = plt.subplots(3,2,figsize=(12,9),layout="constrained")
    for (v,m),g in sub.groupby(["variant","method"]):
        linestyle = "--" if m=="residual" else "-"
        for ax,key in zip(axs.ravel()[:5],("count","width_deg","leading_r_px","whole_v_kms","motion_iou")):
            ax.plot(g.pair,g[key],linestyle,marker=".",label=f"{v} {m}")
    for ax,title in zip(axs.ravel()[:5],("Reference owned patches","PA width [deg]","Patch leading radius [px]",
                                           "Whole-event spectral mode [km/s]","Radially compensated IoU")):
        ax.set(xlabel="Pair",title=title)
    axs[0,0].legend(fontsize=8,ncol=2)
    fits = h2[h2.reference & h2.variant.eq("J2") & h2.margin.eq(str(BASE))]
    axs[2,1].plot(fits.pair,fits.sigma_r_px,"o-",color="tab:blue")
    axs[2,1].set(xlabel="Pair",ylabel="sigma_r [px]",title="J2 radial width and curvature")
    twin = axs[2,1].twinx()
    twin.plot(fits.pair,fits.c,"x--",color="tab:orange")
    twin.set_ylabel("c [px/deg²]")
    fig.savefig(folder/"reference_timeline.png",dpi=125)
    plt.close(fig)
    spectra = pd.read_csv(folder/"spectra.csv.gz")
    fig,axes = plt.subplots(2,3,figsize=(12,6),layout="constrained")
    for axs,pair in zip(axes,(36,40)):
        for ax,v in zip(axs,VARIANTS):
            groups = spectra[(spectra.pair==pair)&(spectra.variant==v)&(spectra.method=="residual")]
            for region,g in groups.groupby("region"):
                ax.plot(g.velocity_kms,g.mass,label=region)
            ax.set(title=f"Pair {pair} · {v}",xlabel="Velocity [km/s]",ylabel="Weighted Q mass",xlim=(0,1000))
    axes[0,0].legend(fontsize=8)
    fig.savefig(folder/"velocity_spectra.png",dpi=125)
    plt.close(fig)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("dates",nargs="+",choices=list(DETECTION))
    for day in cli.parse_args().dates:
        summarize(day)
