"""Common masks, metrics, figures and provenance for D2-H runners."""

import json
import resource
from pathlib import Path
from time import perf_counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from experiments.ret_tracking.d2_continuous_localization import circular_pa_diff_deg
from experiments.ret_tracking.d2_front_kinematics import pa_r_to_xy
from experiments.ret_tracking.d2g_gaussian_loss_metrics import build_common_domain_mask
from experiments.ret_tracking.d2h_curved_gaussian import centerline, loss, peak_regions

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "experiments/ret_tracking/results/ret_d2h_curved_gaussian"
MARGINS = ((10, 8), (25, 16), (45, 28))


def domains(peaks, radius, valid):
    pa, r = zip(*peaks)
    return {f"{a}/{b}": build_common_domain_mask(pa, r, radius, valid, a, b)
            for a, b in MARGINS}


def metrics(obs, fit, mask, regions):
    local = [loss(obs, fit.prediction, mask & region) for region in regions]
    norms = [m["norm"] for m in local if np.isfinite(m["norm"])]
    result = dict(peak_balanced_norm=np.mean(norms) if norms else np.nan,
                  fit_sec=fit.seconds, converged=fit.converged, at_bound=fit.at_bound,
                  evaluations=fit.evaluations, starts=fit.starts, params=json.dumps(fit.params.tolist()))
    return {**loss(obs, fit.prediction, mask), **result}, local


def write_runtime(folder, start):
    (folder / "runtime.json").write_text(json.dumps(dict(
        seconds=perf_counter() - start,
        peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
    ), indent=2) + "\n")


def plot_maps(name, obs, radius, mask, peaks, fits, path, truth=None, scales=None):
    ref = peaks[0][0]
    relative = circular_pa_diff_deg(np.arange(obs.shape[0]), ref)
    selected = mask.any(axis=1)
    indices = np.argsort(relative)
    lo, hi = relative[selected].min(), relative[selected].max()
    indices = indices[(relative[indices] >= lo) & (relative[indices] <= hi)]
    pa = relative[indices] + ref
    active_r = radius[mask.any(axis=0)]
    obs_cut = np.where(mask, obs, np.nan)[indices]
    has_ridge = np.nanmax(np.where(np.isfinite(obs_cut), obs_cut, 0), axis=1) > 0
    ridge = radius[np.argmax(np.nan_to_num(obs_cut, nan=-1), axis=1)]
    ridge = np.where(has_ridge, ridge, np.nan)
    vmax = float(np.nanmax(obs_cut)) or 1.0
    delta = max(float(np.max(np.abs(obs[mask] - f.prediction[mask]))) for f in fits.values()) or 1.0
    vmax, delta = scales or (vmax, delta)
    fig, axes = plt.subplots(len(fits), 6, figsize=(17, 2.55 * len(fits)), squeeze=False, layout="constrained")
    for row, (label, fit) in zip(axes, fits.items()):
        err = obs - fit.prediction
        panels = [obs, fit.prediction, err, np.maximum(err, 0)**2, np.minimum(err, 0)**2]
        for ax, arr, title, cmap, vmin, limit in zip(
            row, panels, ["Observed P", f"{label} model", "P − model", "Under²", "Over²"],
            ["magma", "magma", "RdBu_r", "magma", "magma"],
            [0, 0, -delta, 0, 0], [vmax, vmax, delta, delta**2, delta**2],
        ):
            mesh = ax.pcolormesh(pa, radius, np.where(mask, arr, np.nan)[indices].T, shading="nearest",
                                 cmap=cmap, vmin=vmin, vmax=limit)
            ax.set(title=title, xlabel="PA [°]", ylim=(active_r[0] - .5, active_r[-1] + .5))
            fig.colorbar(mesh, ax=ax, shrink=.8)
        row[0].set_ylabel("Radius [px]")
        row[0].plot(pa, ridge, color="cyan", lw=1, label="Observed argmax")
        for p in fit.params:
            row[1].plot(pa, centerline(pa, p), "--", color="cyan", lw=1)
        if truth is not None:
            for line in truth:
                row[1].plot(pa, line[indices], ":", color="lime", lw=1)
        pred = np.where(mask, fit.prediction, np.nan)[indices]
        profile = row[5]
        profile.plot(pa, np.nansum(obs_cut, axis=1), color="black", label="Observed")
        profile.plot(pa, np.nansum(pred, axis=1), "--", label="Fitted")
        profile.set(title="Angular sum", xlabel="PA [°]")
        profile.legend(fontsize=7)
    fig.suptitle(name + "  |  solid cyan: observed row peak / dashed cyan: fitted ridge / dotted green: truth")
    if path is not None:
        fig.savefig(path, dpi=100)
        plt.close(fig)
    return fig


def plot_rd(name, obs, radius, mask, fits, frame, geometry, path):
    pa = np.flatnonzero(mask.any(axis=1))
    ref = fits["H0"].params[0, 1]
    pa = pa[np.argsort(circular_pa_diff_deg(pa, ref))]
    masked = np.where(mask, obs, -1)
    pos = masked[pa].max(axis=1) > 0
    rr = radius[masked[pa].argmax(axis=1)]
    x, y = pa_r_to_xy(pa[pos], rr[pos], geometry.sx, geometry.sy)
    fig, axes = plt.subplots(1, 4, figsize=(12, 3.3), layout="constrained")
    rd = frame["rd"]
    vmax = float(np.nanpercentile(np.abs(rd), 99))
    for ax, (label, fit) in zip(axes, [("Observed evidence peaks", None), *fits.items()]):
        ax.imshow(rd, origin="lower", cmap="gray", vmin=-vmax, vmax=vmax)
        ax.scatter(x, y, s=3, c="cyan")
        if fit:
            for j, p in enumerate(fit.params):
                r = centerline(pa, p)
                inside = (r >= radius[0]) & (r <= radius[-1])
                fx, fy = pa_r_to_xy(pa, np.where(inside, r, np.nan), geometry.sx, geometry.sy)
                ax.plot(fx, fy, "--", color=("orange", "lime", "pink")[j], lw=1)
        ax.set_title(label)
        ax.set_axis_off()
    fig.suptitle(name + " | RD background, cyan observed PA-row argmax, dashed fitted geometry")
    fig.savefig(path, dpi=110)
    plt.close(fig)


def plot_radial(obs, radius, mask, fits, regions, peaks, path):
    fig, axes = plt.subplots(1, len(regions), figsize=(4 * len(regions), 3), squeeze=False, layout="constrained")
    pa = np.arange(obs.shape[0])
    for ax, (p, r) in zip(axes[0], peaks):
        band = mask & (np.abs(circular_pa_diff_deg(pa, p))[:, None] <= 5)
        support = band.any(axis=0)
        ax.plot(radius[support], np.where(band, obs, 0).sum(axis=0)[support], color="black", label="Observed")
        for label, fit in fits.items():
            curve = np.where(band, fit.prediction, 0).sum(axis=0)
            ax.plot(radius[support], curve[support], "--", label=label)
        ax.axvline(r, color="gray", lw=1)
        ax.set(title=f"PA {p:g}° ± 5°", xlabel="Radius [px]", ylabel="Radial evidence sum")
        ax.legend()
    fig.savefig(path, dpi=115)
    plt.close(fig)
