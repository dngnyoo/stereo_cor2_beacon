"""Motion evidence diagnostics with the canonical RD renderer."""
import numpy as np
from matplotlib import pyplot as plt, dates as mdates

from experiments.ret_tracking import run_d8_evidence_volume as d8
from experiments.ret_tracking.d2_front_kinematics import pa_r_to_xy
from experiments.ret_tracking.d10_motion_masks import regions
from experiments.ret_tracking.render_d2i_visualization_v2 import base, detection
from experiments.ret_tracking.render_d6_angular_tracking import export

KEYS = {"20101212": (15, 32, 33, *range(34, 45)),
        "20240503": (100, 121, 124), "20240510": (120, 132, 134, 137)}
SLICES = {"20101212": (40, 80, 90, 100, 110, 120, 130), "20240503": (110, 240), "20240510": (12, 24, 41)}
LABELS = ("M0 original", "M1 ridge centers", "M2-A ±1 bin", "M2-B basin", "M3-A current patches")
COLORS = ("black", "tab:blue", "tab:orange", "tab:purple", "tab:green")


def polar(ax, field, r, scale, title, cmap="inferno"):
    im = ax.pcolormesh(np.arange(360), r, field.T, shading="nearest", vmin=0, vmax=scale, cmap=cmap)
    ax.set(title=title, xlabel="PA (deg)", ylabel="Radius (px)")
    return im


def save(fig, path):
    fig.savefig(path, dpi=95)
    plt.close(fig)


def figures(folder, day, data, z, out, patch, patch_available, owners, paths):
    p, v, r, pairs, qc = (z[k] for k in ("evidence", "spatial_valid", "radius_px", "pair_index", "qc"))
    t = mdates.date2num(z["timestamp_ns"].astype("datetime64[ns]"))
    usable = v & (z["observation_available"] & ~z["qc_excluded"])[:, None, None]
    display_valid = [usable]*4+[usable & patch_available[:, None, None]]
    mask = [usable, *out[0, [0, 1, 4, 5]]]
    evidence = [np.where(good, np.where(a, p, 0), np.nan) for good, a in zip(display_valid, mask)]
    angular = [np.where(good.any(axis=2), np.nansum(y, axis=2, dtype=float), np.nan)
               for good, y in zip(display_valid, evidence)]
    scale = np.nanmax(evidence[0])
    amax = np.nanmax(angular[0])
    edges = d8.centers_edges(r)
    pa_edges = np.arange(361)-.5
    fig, axs = plt.subplots(5, 1, figsize=(13, 11), sharex=True, layout="constrained")
    for ax, a, label in zip(axs, angular, LABELS):
        im = d8.show_time(ax, t, a, pa_edges, qc, amax)
        ax.set(title=label, ylabel="PA (deg)")
    fig.colorbar(im, ax=axs, label="Absolute Angular Sum")
    axs[-1].set_xlabel("UTC | blank = gap/unavailable | cyan = QC | dark = valid zero")
    save(fig, folder/"PA_time_angular_sum.png")

    region = regions(mask[2], r)
    for label, index in (("M2A1", 2), ("M2B", 3)):
        summary = region if index == 2 else regions(mask[index], r)
        fig, axs = plt.subplots(4, 1, figsize=(13, 9), sharex=True, layout="constrained")
        for ax, key in zip(axs, ("bins", "inner", "outer", "thickness")):
            a = np.where(usable.any(axis=2), summary[key], np.nan)
            im = d8.show_time(ax, t, a, pa_edges, qc)
            ax.set_title(f"{label} | {key} ({'count' if key == 'bins' else 'px'})")
            fig.colorbar(im, ax=ax)
        save(fig, folder/f"PA_time_radial_regions_{label}.png")

    for pa in SLICES[day]:
        fig, axs = plt.subplots(5, 1, figsize=(12, 11), sharex=True, layout="constrained")
        for ax, y, label in zip(axs, evidence, LABELS):
            im = d8.show_time(ax, t, y[:, pa], edges, qc, scale)
            ax.set(title=label, ylabel="Radius (px)")
        for _, path_pa, f, b in paths:
            if path_pa == pa:
                axs[0].plot(t[f], r[b], color="cyan", lw=.8, marker=".", ms=2)
        if day == "20101212":
            axs[0].set_xlim(t[31]-.018, t[43]+.019)
        if day == "20240510" and pa == 24:
            axs[0].set_xlim(t[118]-.01, t[-1]+.012)
        fig.suptitle(f"{day} | PA {pa}° | cyan trajectories = qualifying R1 paths")
        fig.colorbar(im, ax=axs, label="Absolute RET")
        save(fig, folder/f"PA{pa:03}_radius_time.png")

    def profile(ax, i, j=None):
        for a, label, color in zip(angular, LABELS, COLORS):
            ax.plot(np.arange(360), a[i], color=color, lw=1, label=label)
        if j is not None:
            ax.plot(np.arange(360), j, ls="--", color="tab:red", lw=.8, label="M2-A causal")
        ax.set(xlabel="PA (deg)", ylabel="Angular Sum", xlim=(0,359), ylim=(0,amax*1.03))
        ax.legend(fontsize=6, loc="upper right")

    def rd(ax, i):
        base(ax, data.frame(i))
        if patch_available[i]:
            detection(ax, data.states[i], data.meta, guides=False)
        else:
            ax.set_title("Current patch observations unavailable")

    def rd_support(ax, i, select, color, label):
        pa, b = np.nonzero(select)
        if len(pa):
            x, y = pa_r_to_xy(pa, r[b], data.geometry.sx, data.geometry.sy)
            ax.scatter(x, y, s=1.4, c=color, label=label)

    frames = []
    for i in np.flatnonzero(np.isin(pairs, KEYS[day])):
        fig, axes = plt.subplots(2, 2, figsize=(11, 8), layout="constrained")
        ax = axes.ravel()
        rd(ax[0], i)
        im = polar(ax[1], evidence[0][i], r, scale, "M0 original RET")
        polar(ax[2], evidence[2][i], r, scale, "M2-A ±1 motion-supported RET")
        causal = np.where(usable[i].any(axis=1), np.where(out[1,1,i], p[i], 0).sum(axis=1), np.nan)
        profile(ax[3], i, causal)
        fig.colorbar(im, ax=[ax[1], ax[2]], label="Absolute RET", shrink=.75)
        fig.suptitle(data.header(i))
        name = folder/f"Pair{pairs[i]:03}_review.png"
        save(fig, name)
        frames.append(name)

        fig, axes = plt.subplots(2, 3, figsize=(15, 8), layout="constrained")
        ax = axes.ravel()
        im = polar(ax[0], evidence[0][i], r, scale, "Original evidence")
        polar(ax[1], evidence[2][i], r, scale, "M2-A retained evidence")
        polar(ax[2], evidence[0][i]-evidence[2][i], r, scale, "Removed evidence")
        envelope = (r >= region["inner"][i,:,None]) & (r <= region["outer"][i,:,None])
        geo = np.where(envelope & ~mask[2][i], .35, np.where(mask[2][i], 1., 0.))
        polar(ax[3], np.where(usable[i], geo, np.nan), r, 1, "Envelope (gray) and actual mask (white)", "gray")
        patch_field = np.where(usable[i] & patch_available[i], patch[i], np.nan)
        polar(ax[4], patch_field, r, 1, "Current P04" if patch_available[i] else "Current P04 unavailable", "gray")
        rd(ax[5], i)
        rd_support(ax[5], i, mask[2][i], "cyan", "M2-A")
        if day == "20101212" and patch_available[i]:
            for ids, color, label in (((7,8), "lime", "T7/T8 ref"), ((9,), "gold", "T9 ref"), ((10,), "orange", "T10 ref")):
                rd_support(ax[5], i, np.isin(owners[i], ids) & usable[i], color, label)
        if ax[5].get_legend_handles_labels()[0]:
            ax[5].legend(fontsize=6, loc="upper right")
        fig.colorbar(im, ax=ax[:3], label="Absolute RET", shrink=.65)
        fig.suptitle(data.header(i))
        save(fig, folder/f"Pair{pairs[i]:03}_radial_RD.png")
    export(frames, folder, "representative")
