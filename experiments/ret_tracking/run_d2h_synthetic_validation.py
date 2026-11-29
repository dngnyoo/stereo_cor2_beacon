"""Run the unchanged G-S01–15 plus nine known-geometry tests."""

import json
from time import perf_counter

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

from experiments.ret_tracking.d2h_curved_gaussian import (
    centerline, circular_pa_diff_deg, fit_series, gaussian, loss, peak_regions,
)
from experiments.ret_tracking.d2h_diagnostics import OUT, domains, metrics, plot_maps, plt, write_runtime
from experiments.ret_tracking.run_d2g_synthetic_validation import _grid, build_15_cases


def controlled_cases():
    radius, pa, r = _grid()
    base = [8, 105, 65, 16, 4, 0, 0]
    tilted = [8, 105, 65, 16, 4, .48, 0]
    arc = [8, 105, 65, 16, 4, .12, -.014]
    cases = [
        ("straight", [base]), ("tilted", [tilted]), ("arc", [arc]),
        ("multi_peak", [arc]), ("neighbors", [arc, [7, 138, 66, 10, 4, -.18, .009]]),
        ("outer_trailing", [arc, [4, 107, 43, 13, 3, -.08, .006]]),
        ("weak", [arc, [1.8, 157, 64, 8, 3, .2, -.01]]),
        ("gap", [arc]), ("wrap", [[8, 358, 65, 17, 4, -.24, -.012]]),
    ]
    for name, params in cases:
        truth = np.array([gaussian(pa, r, p) for p in params])
        seeds = [(p[1] + 2, p[2] - 1) for p in params]
        if name == "multi_peak":
            x = circular_pa_diff_deg(pa, arc[1])
            truth[0] *= .69 - .31 * np.cos(2 * np.pi * x / 22)
            seeds = [(95, 63), (115, 65)]
        val = np.ones_like(truth[0], dtype=bool)
        if name == "gap":
            val[99:109] = False
        yield dict(id=f"H-{name}", obs=truth.sum(axis=0), val=val, pa=[p for p, _ in seeds],
                   r=[r0 for _, r0 in seeds], truth=truth, true_params=np.array(params))


def truth_metrics(case, fits, radius, domain, kind):
    pa = np.arange(360)
    obs = case["obs"]
    true_params = case["true_params"]
    fit_pa = np.array([centerline(pa, p) for p in fits.params])
    true_pa = np.array([centerline(pa, p) for p in true_params])
    # Match on centerline RMSE inside one true angular sigma on observed in-FOV rows.
    support = []
    for p, line in zip(true_params, true_pa):
        nearest = np.abs(radius[None, :] - line[:, None]).argmin(axis=1)
        support.append((np.abs(circular_pa_diff_deg(pa, p[1])) <= p[3])
                       & (line >= radius[0]) & (line <= radius[-1])
                       & domain[pa, nearest])
    cost = np.array([[np.sqrt(np.mean((f[m] - t[m])**2)) for f in fit_pa]
                     for t, m in zip(true_pa, support)])
    ri, ci = linear_sum_assignment(cost)
    matched = dict(zip(ri, ci))
    for i, (p, evidence) in enumerate(zip(true_params, case["truth"])):
        fraction = np.divide(evidence, obs, out=np.zeros_like(evidence), where=obs > 0)
        j = matched.get(i)
        row = dict(component=i + 1, matched_component=j + 1 if j is not None else None,
                   centerline_rmse_px=cost[i, j] if j is not None else np.nan,
                   **loss(evidence, fraction * fits.prediction, domain),
                   true_params=json.dumps(p.tolist()), geometry_recovery=kind)
        if j is not None:
            estimate = np.pad(fits.params[j], (0, 7 - fits.params.shape[1]))
            error = estimate - p
            error[1] = circular_pa_diff_deg(estimate[1], p[1])
            row["param_errors_A_pa_r_sigpa_sigr_b_c"] = json.dumps(error.tolist())
        yield row


def propagation_check(radius):
    """Known 2:1 speeds, with a fixed fit domain across five independent frames."""
    times = np.arange(5) / 2
    speeds = np.array([12., 6.])
    geometry = np.array([[8., 105, 61, 16, 4, .12, -.014],
                         [4., 107, 42, 13, 3, -.08, .006]])
    pa = np.arange(360)[:, None]
    valid = np.ones((360, len(radius)), dtype=bool)
    mask = domains([(105, 61), (107, 42), (105, 85)], radius, valid)["25/16"]
    fits = []
    for t in times:
        params = geometry.copy()
        params[:, 2] += t * speeds
        obs = sum(gaussian(pa, radius[None], p) for p in params)
        # Deliberately offset starting centers and radii from truth.
        seeds = [[(p[1] + 2, p[2] - 1)] for p in params]
        variants = fit_series(obs, mask, radius, seeds, anchor_padding=np.array([8., 4.]))
        for label, fit in variants.items():
            for j, p in enumerate(fit.params):
                fits.append(dict(model=label, component=j + 1, time_hr=t,
                                 true_r_px=params[j, 2], fit_r_px=centerline(geometry[j, 1], p),
                                 true_speed_px_hr=speeds[j]))
    result = pd.DataFrame(fits)
    for _, group in result.groupby(["model", "component"]):
        result.loc[group.index, "fit_speed_px_hr"] = np.polyfit(group.time_hr, group.fit_r_px, 1)[0]
    return result


def main():
    start = perf_counter()
    folder = OUT / "synthetic"
    folder.mkdir(parents=True, exist_ok=True)
    radius, _, _ = _grid()
    rows, local, truth_rows = [], [], []
    for case in [*build_15_cases(), *controlled_cases()]:
        name, obs = case["id"], case["obs"]
        peaks = list(zip(case["pa"], case["r"]))
        masks = domains(peaks, radius, case["val"])
        base = masks["25/16"]
        patches = peak_regions(obs, radius, peaks)
        midpoint = np.degrees(np.angle(np.exp(1j * np.radians(case["pa"])).mean()))
        # Contiguous right-flank PA block, intersected with valid observations.
        x = circular_pa_diff_deg(np.arange(360), midpoint)[:, None]
        hold = base & (x >= 12) & (x < 22)
        fixed = {}
        for group_name, groups in [("single", [peaks]), ("separate", [[p] for p in peaks])]:
            if group_name == "separate" and len(peaks) == 1:
                continue
            fixed[group_name] = fit_series(obs, base, radius, groups)
            experiments = [(d, d, "refit", fit_series(obs, m, radius, groups))
                           for d, m in masks.items() if d != "25/16"]
            experiments.extend(("25/16", d, "fixed", fixed[group_name]) for d in masks)
            experiments.append(("blocked_train", "blocked_test", "holdout", fit_series(obs, base & ~hold, radius, groups)))
            for fit_domain, eval_domain, mode, variants in experiments:
                mask = hold if mode == "holdout" else masks[eval_domain]
                for label, fit in variants.items():
                    meta = dict(case=name, grouping=group_name, model=label, fit_domain=fit_domain,
                                eval_domain=eval_domain, mode=mode)
                    summary, peak = metrics(obs, fit, mask, patches)
                    rows.append({**meta, **summary})
                    local.extend({**meta, "peak": i + 1, **m} for i, m in enumerate(peak))
                    if "truth" in case and eval_domain == "25/16" and mode == "fixed":
                        kind = "ridge only" if name == "H-multi_peak" else "parameterized truth"
                        truth_rows.extend({**meta, **m} for m in truth_metrics(case, fit, radius, mask, kind))
        lines = [centerline(np.arange(360), p) for p in case["true_params"]] if "truth" in case else None
        plot_maps(name, obs, radius, base, peaks, fixed["single"], folder / f"{name}.png", truth=lines)
        print(name, flush=True)
    data = pd.DataFrame(rows)
    data.to_csv(folder / "losses.csv", index=False)
    pd.DataFrame(local).to_csv(folder / "peak_metrics.csv", index=False)
    pd.DataFrame(truth_rows).to_csv(folder / "truth_metrics.csv", index=False)
    sensitivity = data[(data.grouping == "single") & (data["mode"] != "holdout")]
    fig, axes = plt.subplots(2, 2, figsize=(10, 7), layout="constrained")
    for row, name in zip(axes, ["G-S06_deep_valley", "G-S14_distant_weak"]):
        cases = sensitivity[sensitivity.case == name]
        for ax, mode in zip(row, ["fixed", "refit"]):
            subset = cases[(cases["mode"] == mode) | cases.fit_domain.eq(cases.eval_domain) & cases.eval_domain.eq("25/16")]
            for label, series in subset.groupby("model"):
                series = series.set_index("eval_domain").loc[["10/8", "25/16", "45/28"]]
                ax.plot(series.index, series["norm"], "o-", label=label)
            ax.set(title=f"{name} · {mode}", xlabel="PA / radius margins [°/px]", ylabel="Normalized SSE")
            ax.legend()
    fig.savefig(folder / "domain_sensitivity.png", dpi=120)
    plt.close(fig)
    propagation_check(radius).to_csv(folder / "propagation.csv", index=False)
    write_runtime(folder, start)


if __name__ == "__main__":
    main()
