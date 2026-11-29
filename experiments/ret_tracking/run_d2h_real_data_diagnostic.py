"""D2-H real-frame comparisons using frozen ST0 and D1-F1 inputs."""

from io import BytesIO
from time import perf_counter

import numpy as np
import pandas as pd
from PIL import Image
from scipy.optimize import linear_sum_assignment

from cme_pipeline.live_tracking_input import load_live_tracking_input
from experiments.ret_tracking.d2_continuous_localization import circular_pa_boundaries, circular_pa_stats
from experiments.ret_tracking.d2g_adaptive_gaussian_engine import extract_peaks_pre_and_post_suppression
from experiments.ret_tracking.d2h_curved_gaussian import (
    circular_pa_diff_deg, fit_series, gaussian, peak_regions,
)
from experiments.ret_tracking.d2h_diagnostics import (
    OUT, ROOT, domains, metrics, plot_maps, plot_radial, plot_rd, plt, write_runtime,
)
from experiments.ret_tracking.run_d2g_real_data_diagnostic import (
    V_GRID_KMS, _compute_p_r_at_t, load_st0_volume,
)

RESULTS = OUT.parent
DETECTION = {
    "20101212": "runs/integrated_general_63_detection",
    "20240503": "runs/20240503_full_002/stage_runs/01_02_preprocessing_detection/02_detection/data/qc",
    "20240510": "runs/20240510_full_001/stage_runs/01_02_preprocessing_detection/02_detection/data/qc",
}
PARTITIONS = {
    "A T7|T8|T9": [(0,), (1,), (2,)],
    "B T7+T8|T9": [(0, 1), (2,)],
    "C T7+T9|T8": [(0, 2), (1,)],
    "D T7|T8+T9": [(0,), (1, 2)],
    "E T7+T8+T9": [(0, 1, 2)],
}
PADDING = np.array([8., 4.])


def primary_seeds(peaks, track_rows):
    candidates = np.array([(p["pa_deg"], p["r_px"]) for p in peaks if 75 <= p["pa_deg"] <= 135])
    target = track_rows[["cpa_deg", "rep_r_px"]].to_numpy()
    dpa = circular_pa_diff_deg(target[:, None, 0], candidates[None, :, 0])
    dr = target[:, None, 1] - candidates[None, :, 1]
    rows, cols = linear_sum_assignment((dpa / 20)**2 + (dr / 8)**2)
    if len(rows) != len(target):
        raise ValueError("Each observed saved track requires a distinct matched D2 mode")
    return [tuple(p) for p in candidates[cols]]


def velocity_rows(obs, radius, mask, q, fits, patches, track_rows):
    pa = np.arange(360)[:, None]
    velocity = V_GRID_KMS[1:]
    q = np.nan_to_num(q)
    components = [("observed_peak_patch", f"T{tid}", patch.astype(float))
                  for tid, patch in zip(track_rows.track_id, patches)]
    for label, fit in fits.items():
        maps = np.stack([gaussian(pa, radius[None], p) for p in fit.params])
        total = maps.sum(axis=0)
        for j, model in enumerate(maps):
            # Allocate at most the amount of evidence explained by the sum.
            weight = np.divide(model, total, out=np.zeros_like(total), where=total > 0)
            cap = np.divide(np.minimum(total, obs), obs, out=np.zeros_like(total), where=obs > 0)
            name = ("T7+T8", "T9")[j]
            components.append((label, name, weight * cap))
    for model, component, weight in components:
        weight = np.where(mask, weight, 0)
        spectrum = np.einsum("ij,ijv->v", weight, q)
        mass = np.sum(weight * obs)
        for v, value in zip(velocity, spectrum):
            yield dict(model=model, component=component, velocity_kms=v, velocity_score=value,
                       mode_velocity_kms=velocity[spectrum.argmax()] if spectrum.sum() else np.nan,
                       assigned_r_px=np.sum(weight * obs * radius[None]) / mass if mass else np.nan,
                       assigned_mass=mass)


def allocation_rows(obs, valid, radius, fit_mask, seed, smoothed_peak, fits):
    pa = np.arange(360)
    x = circular_pa_diff_deg(pa[:, None], seed[0])
    kernel = np.exp(-.5 * ((x / 22)**2 + ((radius[None] - seed[1]) / 14)**2))
    baseline = np.where(kernel * smoothed_peak > 1e-12, obs, 0)
    maps = {"D2 single normalized responsibility": baseline,
            **{label: np.minimum(obs, fit.prediction) for label, fit in fits.items()}}
    angular = {}
    rows = []
    for label, mass in maps.items():
        for scope, mask in [("all_valid", valid), ("fit_domain", fit_mask)]:
            values = np.where(mask, mass, 0)
            profile = values.sum(axis=1)
            cpa, _ = circular_pa_stats(pa, profile)
            _, _, width = circular_pa_boundaries(profile, cpa)
            rows.append(dict(model=label, scope=scope, cpa_deg=cpa, width_8_92_deg=width,
                             evidence_mass=values.sum(), evidence_fraction=values.sum() / obs[mask].sum(),
                             fraction_outside_fit=values[~fit_mask].sum() / values.sum()))
            if scope == "all_valid":
                angular[label] = profile
    return rows, angular


def main():
    start = perf_counter()
    folder = OUT / "real"
    folder.mkdir(parents=True, exist_ok=True)
    frames, fits_rows, local_rows, velocity, input_rows, allocation = [], [], [], [], [], []
    free_partitions = []
    history = pd.read_csv(RESULTS / "ret_d1f_d2_comparison/tables/d2_per_observation_tracks.csv")
    shared = pd.read_csv(RESULTS / "ret_d2_fragmentation_diagnostic/D1-F1_tau3h/D1-F1_tau3h_pairwise_metrics.csv")
    primary = history[(history.dataset_id == 20101212) & (history.method == "D1-F1_tau3h")
                      & history.track_id.isin([7, 8, 9]) & history.is_observed]
    primary[primary.pair_idx.isin(shared.pair_idx)].to_csv(folder / "saved_d2_track_records.csv", index=False)
    primary_plan = [(p, "outer_trailing" if p >= 36 else "outer") for p in shared.pair_idx]
    plans = {"20101212": primary_plan, "20240503": [(17, "streamer"), (17, "broad")],
             "20240510": [(132, "NE"), (134, "width")]}
    for day, plan in plans.items():
        det = load_live_tracking_input(ROOT / DETECTION[day])
        vdata = load_st0_volume(day)
        radius = vdata["r_px"]
        input_rows.append(dict(date=day, detection=DETECTION[day], frames=len(det.frame_cache),
                               st0_shape=vdata["vol_ev"].shape, valid_st0=int(vdata["vol_val"].sum()),
                               sx=det.geometry.sx, sy=det.geometry.sy))
        last_pair = None
        for pair, target in plan:
            name = f"{day}_pair{pair}_{target}"
            ti = next(i for i, frame in enumerate(det.frame_cache) if int(frame["pair_idx"]) == pair)
            frame = det.frame_cache[ti]
            if pd.Timestamp(frame["timestamp"]) != pd.Timestamp(vdata["ts_str"][ti]):
                raise ValueError(f"ST0/RD timestamps disagree for {name}")
            if pair != last_pair:
                p_r, valid, q, _ = _compute_p_r_at_t(vdata, ti)
                obs = np.where(valid, p_r, 0).astype(float)
                peaks = extract_peaks_pre_and_post_suppression(p_r, radius)
                last_pair = pair
            track_rows = primary[primary.pair_idx == pair].sort_values("track_id")
            if day == "20101212":
                seeds = primary_seeds(peaks["post_peaks"], track_rows)
                partitions = {key: groups for key, groups in PARTITIONS.items()} if pair == 36 else {
                    target: [(0, 1), (2,)] if len(seeds) == 3 else [(0, 1)],
                }
                main_key = "B T7+T8|T9" if pair == 36 else target
            else:
                lo, hi = {"streamer": (110, 110), "broad": (200, 275), "NE": (10, 80), "width": (10, 80)}[target]
                sector = [p for p in peaks["post_peaks"] if lo <= p["pa_deg"] <= hi]
                if target == "streamer" or not sector:
                    i, j = np.unravel_index(np.argmax(obs[lo:hi+1]), obs[lo:hi+1].shape)
                    seeds = [(float(i + lo), float(radius[j]))]
                else:
                    seeds = [(p["pa_deg"], p["r_px"]) for p in (sector[:2] if target == "broad" else sector[:1])]
                partitions, main_key = {target: [tuple(range(len(seeds)))]}, target
            masks = domains(seeds, radius, valid)
            base = masks["25/16"]
            regions = peak_regions(obs, radius, seeds)
            summaries = {}
            for partition, grouping in partitions.items():
                groups = [[seeds[i] for i in members] for members in grouping]
                modes = ("add", "max") if pair == 36 else ("add",)
                for objective in modes:
                    fit_domains = masks if pair == 36 or partition == main_key else {"25/16": base}
                    for fit_margin, fit_mask in fit_domains.items():
                        # Use identical group-anchor rules for every partition on Pair 36.
                        anchored = PADDING if day == "20101212" else None
                        variants = fit_series(obs, fit_mask, radius, groups, objective=objective,
                                              anchor_padding=anchored)
                        if fit_margin == "25/16":
                            summaries[partition, objective] = variants
                        eval_masks = masks if fit_margin == "25/16" else {fit_margin: fit_mask}
                        for eval_margin, mask in eval_masks.items():
                            for model, fit in variants.items():
                                meta = dict(case=name, timestamp=vdata["ts_str"][ti], partition=partition,
                                            objective=objective, model=model, fit_domain=fit_margin,
                                            eval_domain=eval_margin, seeds=seeds)
                                summary, local = metrics(obs, fit, mask, regions)
                                fits_rows.append({**meta, **summary})
                                local_rows.extend({**meta, "peak": i + 1, **m} for i, m in enumerate(local))
            fits = summaries[main_key, "add"]
            plot_maps(name, obs, radius, base, seeds, fits, folder / f"{name}_maps.png")
            plot_radial(obs, radius, base, fits, regions, seeds, folder / f"{name}_radial.png")
            plot_rd(name, obs, radius, base, fits, frame, det.geometry, folder / f"{name}_rd.png")
            if day == "20101212":
                frames.append((name, obs, base, seeds, fits, radius))
                velocity.extend(dict(case=name, **r) for r in velocity_rows(
                    obs, radius, base, q, fits, regions, track_rows))
            if pair == 36:
                comparisons = {f"{p} · {o}": fits_by_model["H2"] for (p, o), fits_by_model in summaries.items()
                               if p[0] in "BCD"}
                for partition, grouping in PARTITIONS.items():
                    groups = [[seeds[i] for i in members] for members in grouping]
                    for objective in ("add", "max"):
                        free = fit_series(obs, base, radius, groups, objective=objective)
                        for model, fit in free.items():
                            summary, _ = metrics(obs, fit, base, regions)
                            free_partitions.append(dict(partition=partition, objective=objective,
                                                        model=model, **summary))
                plot_maps(name + " | jointly optimized H2 partitions", obs, radius, base, seeds,
                          comparisons, folder / "pair36_partition_maps.png")
            if target == "width":
                allocation, angular = allocation_rows(
                    obs, valid, radius, base, seeds[0],
                    peaks["p_sm"][int(seeds[0][0]), np.abs(radius - seeds[0][1]).argmin()], fits)
                fig, ax = plt.subplots(figsize=(9, 4), layout="constrained")
                angles = circular_pa_diff_deg(np.arange(360), seeds[0][0])
                order = angles.argsort()
                for label, profile in angular.items():
                    ax.plot(angles[order], profile[order], label=label)
                ax.set(xlabel="Relative PA [°]", ylabel="Assigned evidence summed over r", title=name)
                ax.legend()
                fig.savefig(folder / "pair134_allocation.png", dpi=120)
                plt.close(fig)
            print(name, seeds, flush=True)
    data = pd.DataFrame(fits_rows)
    data.to_csv(folder / "losses.csv", index=False)
    pd.DataFrame(local_rows).to_csv(folder / "peak_metrics.csv", index=False)
    pd.DataFrame(input_rows).to_csv(folder / "verified_inputs.csv", index=False)
    pd.DataFrame(free_partitions).to_csv(folder / "pair36_free_centers.csv", index=False)
    pd.DataFrame(allocation).to_csv(folder / "pair134_allocation.csv", index=False)
    spectra = pd.DataFrame(velocity)
    spectra.to_csv(folder / "velocity_spectra.csv", index=False)
    plot_summary(data, spectra, folder)
    animate(frames, folder)
    rd_images = []
    for name, *_ in frames:
        with Image.open(folder / f"{name}_rd.png") as img:
            rd_images.append(img.convert("RGB"))
    rd_images[0].save(folder / "20101212_pairs34_42_rd.gif", save_all=True,
                      append_images=rd_images[1:], duration=700, loop=0)
    write_runtime(folder, start)


def plot_summary(data, spectra, folder):
    primary = data[data.case.str.startswith("20101212")]
    p36 = primary[primary.case.str.contains("pair36")]
    central = p36[p36.fit_domain.eq("25/16") & p36.eval_domain.eq("25/16")]
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), layout="constrained")
    for ax, objective in zip(axes[0], ["add", "max"]):
        subset = central[central.objective == objective]
        for label, group in subset.groupby("model"):
            ax.plot(group.partition, group.norm, "o-", label=label)
        ax.tick_params(axis="x", rotation=18)
        ax.set(title=f"Pair 36 · joint {objective}", ylabel="Normalized SSE")
        ax.legend()
    for ax, mode in zip(axes[1], ["fixed", "refit"]):
        subset = p36[(p36.objective == "add") & (p36.partition.str.startswith("B"))]
        subset = subset[subset.fit_domain.eq("25/16") if mode == "fixed" else subset.fit_domain.eq(subset.eval_domain)]
        for label, group in subset.groupby("model"):
            series = group.set_index("eval_domain").loc[["10/8", "25/16", "45/28"]]
            ax.plot(series.index, series.norm, "o-", label=label)
        ax.set(title=f"Pair 36 · Partition B · {mode}", xlabel="PA / radius margins [°/px]", ylabel="Normalized SSE")
        ax.legend()
    fig.savefig(folder / "pair36_partitions_and_sensitivity.png", dpi=130)
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), layout="constrained")
    for (model, component), group in spectra[spectra.case.str.contains("pair36")].groupby(["model", "component"]):
        if model in ("H2", "observed_peak_patch"):
            axes[0].plot(group.velocity_kms, group.velocity_score / group.velocity_score.max(),
                         label=f"{model} {component}")
    for component, group in spectra[spectra.model.eq("H2")].groupby("component"):
        g = group.drop_duplicates("case")
        axes[1].plot(g.case.str.extract(r"pair(\d+)")[0], g.mode_velocity_kms, "o-", label=component)
    axes[0].set(title="Pair 36", xlabel="Velocity [km/s]", ylabel="Spectrum / maximum")
    axes[1].set(title="H2 explained-evidence velocity", xlabel="Pair", ylabel="Mode [km/s]")
    for ax in axes:
        ax.legend()
    fig.savefig(folder / "primary_velocity.png", dpi=125)
    plt.close(fig)


def animate(frames, folder):
    vmax = max(obs[mask].max() for _, obs, mask, _, _, _ in frames)
    delta = max(np.max(np.abs(obs[mask] - f.prediction[mask]))
                for _, obs, mask, _, fits, _ in frames for f in fits.values())
    images = []
    for name, obs, mask, seeds, fits, radius in frames:
        fig = plot_maps(name, obs, radius, mask, seeds, fits, None, scales=(vmax, delta))
        buf = BytesIO()
        fig.savefig(buf, format="png", dpi=72)
        plt.close(fig)
        buf.seek(0)
        with Image.open(buf) as img:
            images.append(img.convert("RGB"))
    images[0].save(folder / "20101212_pairs34_42.gif", save_all=True, append_images=images[1:],
                   duration=700, loop=0)


if __name__ == "__main__":
    main()
