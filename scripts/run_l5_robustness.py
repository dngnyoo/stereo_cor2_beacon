"""Phase L5: Temporal Validation Methodology and Chance Agreement Robustness.

Builds strictly on Phase L4 (commit 0f2f8d5) without modifying archived server
artifacts or rerunning the annual pipeline.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ARCHIVE = Path("/home/aababc/stereo_cor2_archive/server_backup/stereo_cor2_e12/runs")
L4_DIR = Path("results/l4_full_archive_validation_001")
CAT_RUNS = Path.home() / "stereo_cor2_catalog/runs"
EPOCH_UTC = pd.Timestamp("1970-01-01T00:00:00Z")

WINDOWS_MIN = [30, 60, 120, 180, 360, 720, 1440]
WIN_LABELS = {30: "±30m", 60: "±1h", 120: "±2h", 180: "±3h", 360: "±6h", 720: "±12h", 1440: "±24h"}


def to_unix_sec(series: pd.Series) -> np.ndarray:
    """Convert UTC datetime Series to float64 Unix seconds (pandas 1/2/3 safe)."""
    return (series - EPOCH_UTC).dt.total_seconds().to_numpy(dtype=np.float64)


def chance_adjusted(a_obs: float, a_chance: float) -> float:
    """Return (A_obs - A_chance) / (1 - A_chance) without clipping; NaN if A_chance == 1."""
    if not (np.isfinite(a_obs) and np.isfinite(a_chance)):
        return float("nan")
    if a_chance >= 1.0 - 1e-12:
        return float("nan")
    return float((a_obs - a_chance) / (1.0 - a_chance))


def fast_match_flags(ref_sec: np.ndarray, pipe_sec_sorted: np.ndarray, window_sec: float) -> np.ndarray:
    """Vectorized inclusive match check using sorted pipeline timestamps."""
    if len(pipe_sec_sorted) == 0 or len(ref_sec) == 0:
        return np.zeros(len(ref_sec), dtype=bool)
    pos = np.searchsorted(pipe_sec_sorted, ref_sec)
    ok = np.zeros(len(ref_sec), dtype=bool)
    left = pos > 0
    ok[left] |= (ref_sec[left] - pipe_sec_sorted[pos[left] - 1]) <= window_sec
    right = pos < len(pipe_sec_sorted)
    ok[right] |= (pipe_sec_sorted[pos[right]] - ref_sec[right]) <= window_sec
    return ok


def wilson_ci(k: int, n: int, z: float = 1.95996) -> tuple[float, float]:
    if n <= 0:
        return (np.nan, np.nan)
    p = k / n
    denom = 1.0 + z * z / n
    c = (p + z * z / (2.0 * n)) / denom
    h = z * np.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n) / denom
    return (max(0.0, c - h), min(1.0, c + h))


def check_eligibility(
    ref_sec: np.ndarray,
    rd_sec_sorted: np.ndarray,
    min_n_pm6h: int = 12,
    max_nearest_h: float = 2.0,
    require_both_sides: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate RD coverage eligibility around timestamps (vectorized)."""
    w6 = 6.0 * 3600.0
    lo = np.searchsorted(rd_sec_sorted, ref_sec - w6, side="left")
    hi = np.searchsorted(rd_sec_sorted, ref_sec + w6, side="right")
    n_pm6 = hi - lo

    pos = np.searchsorted(rd_sec_sorted, ref_sec)
    d_left = np.where(pos > 0, ref_sec - rd_sec_sorted[np.maximum(pos - 1, 0)], np.inf)
    d_right = np.where(pos < len(rd_sec_sorted), rd_sec_sorted[np.minimum(pos, len(rd_sec_sorted) - 1)] - ref_sec, np.inf)
    nearest_h = np.minimum(d_left, d_right) / 3600.0

    elig = (n_pm6 >= min_n_pm6h) & (nearest_h <= max_nearest_h)
    if require_both_sides:
        elig &= (d_left <= w6) & (d_right <= w6)
    return elig, n_pm6, nearest_h, d_left / 3600.0, d_right / 3600.0


def load_rd_manifest_all(start_year: int = 2007, end_year: int = 2023) -> tuple[np.ndarray, pd.DataFrame]:
    secs = []
    annual = []
    for y in range(start_year, end_year + 1):
        mp = ARCHIVE / f"e12_{y}_identity_002/stage_runs/01_02_preprocessing_detection/01_preprocessing/data/acquisition/preprocessed/01_rd_manifest.csv"
        if not mp.is_file():
            continue
        m = pd.read_csv(mp, usecols=["end_time"])
        s = np.sort(to_unix_sec(pd.to_datetime(m["end_time"], utc=True, errors="coerce").dropna()))
        secs.append(s)
        obs_days = pd.to_datetime(s, unit="s", utc=True).normalize().nunique()
        gaps_h = np.diff(s) / 3600.0 if len(s) > 1 else np.array([0.0])
        annual.append({
            "year": y,
            "n_rd_pairs": int(len(s)),
            "observed_days": int(obs_days),
            "max_gap_hours": round(float(np.max(gaps_h)), 2),
            "n_gaps_gt_24h": int((gaps_h > 24.0).sum()),
        })
    return np.sort(np.concatenate(secs)), pd.DataFrame(annual)


def load_pipe(mode: str, start_year: int = 2007, end_year: int = 2023) -> pd.DataFrame:
    dfs = []
    for y in range(start_year, end_year + 1):
        p = ARCHIVE / f"e12_{y}_{mode}_002/stage_runs/08_catalog/08_catalog/data/tables/evaluation_event_catalog.csv"
        if not p.is_file():
            continue
        d = pd.read_csv(p)
        if d.empty:
            continue
        d["year"] = y
        d["t0"] = pd.to_datetime(d["first_observed_time"], utc=True, errors="coerce")
        d = d.dropna(subset=["t0"]).copy()
        d["t0_sec"] = to_unix_sec(d["t0"])
        d["t0_sec_int"] = np.round(d["t0_sec"]).astype(np.int64)
        dfs.append(d)
    out = pd.concat(dfs, ignore_index=True)
    out = out.sort_values("t0_sec").drop_duplicates(subset=["family_id", "t0_sec_int"]).reset_index(drop=True)
    return out


def build_eligible_pools_by_year(rd_sec: np.ndarray, start_year: int = 2007, end_year: int = 2023, step_sec: float = 3600.0) -> dict[int, np.ndarray]:
    pools = {}
    for y in range(start_year, end_year + 1):
        ys = (pd.Timestamp(f"{y}-01-01T00:00:00Z") - EPOCH_UTC).total_seconds()
        ye = (pd.Timestamp(f"{y+1}-01-01T00:00:00Z") - EPOCH_UTC).total_seconds()
        grid = np.arange(ys, ye, step_sec, dtype=np.float64)
        elig, _, _, _, _ = check_eligibility(grid, rd_sec, min_n_pm6h=12, max_nearest_h=2.0)
        pools[y] = grid[elig]
    return pools


def run_null_models(
    ref_el: pd.DataFrame,
    pipe_sec: np.ndarray,
    rd_sec: np.ndarray,
    pools_by_year: dict[int, np.ndarray],
    n_perm: int = 1000,
    seed: int = 42,
    windows_min: list[int] = WINDOWS_MIN,
) -> tuple[dict[str, np.ndarray], dict]:
    rng = np.random.default_rng(seed)
    ref_sec = to_unix_sec(ref_el["event_dt"])
    ref_years = ref_el["event_year"].to_numpy(dtype=int)
    unique_years = sorted(np.unique(ref_years).tolist())
    n_ref = len(ref_sec)
    n_w = len(windows_min)
    w_secs = np.array([w * 60.0 for w in windows_min], dtype=np.float64)
    pipe_sorted = np.sort(pipe_sec)

    pipe_by_y, span_by_y, ref_by_y = {}, {}, {}
    for y in unique_years:
        ys = (pd.Timestamp(f"{y}-01-01T00:00:00Z") - EPOCH_UTC).total_seconds()
        ye = (pd.Timestamp(f"{y+1}-01-01T00:00:00Z") - EPOCH_UTC).total_seconds()
        span_by_y[y] = (ys, ye - ys)
        pipe_by_y[y] = pipe_sorted[(pipe_sorted >= ys) & (pipe_sorted < ye)]
        ref_by_y[y] = ref_sec[ref_years == y]

    ref_q = ((ref_el["event_dt"].dt.month.to_numpy() - 1) // 3) + 1
    q_groups = {}
    for y in unique_years:
        for q in (1, 2, 3, 4):
            idx = np.where((ref_years == y) & (ref_q == q))[0]
            if len(idx) == 0:
                continue
            m0 = (q - 1) * 3 + 1
            qs = (pd.Timestamp(f"{y}-{m0:02d}-01T00:00:00Z") - EPOCH_UTC).total_seconds()
            qe = pd.Timestamp(f"{y+1}-01-01T00:00:00Z") if q == 4 else pd.Timestamp(f"{y}-{m0+3:02d}-01T00:00:00Z")
            q_groups[(y, q)] = (ref_sec[idx], qs, (qe - EPOCH_UTC).total_seconds() - qs)

    results = {
        "C0_annual_circ_shift": np.zeros((n_perm, n_w), dtype=float),
        "C1_coverage_aware_unif": np.zeros((n_perm, n_w), dtype=float),
        "C2_local_2_7d": np.zeros((n_perm, n_w), dtype=float),
        "C2_local_7_14d": np.zeros((n_perm, n_w), dtype=float),
        "C2_local_14_30d": np.zeros((n_perm, n_w), dtype=float),
        "C3_quarterly_block_shift": np.zeros((n_perm, n_w), dtype=float),
    }
    meta = {"n_perm": n_perm, "seed": seed, "c2_rejections": {}, "c3_fallbacks": 0}

    # C0: Annual circular shift of pipeline events
    for k in range(n_perm):
        hits = np.zeros(n_w, dtype=int)
        for y in unique_years:
            ys, dur = span_by_y[y]
            ps, rs = pipe_by_y[y], ref_by_y[y]
            if len(ps) == 0 or len(rs) == 0:
                continue
            shift = rng.uniform(86400.0, max(86401.0, dur - 86400.0))
            ps_s = np.sort(ys + ((ps - ys + shift) % dur))
            for wi, ws in enumerate(w_secs):
                hits[wi] += int(fast_match_flags(rs, ps_s, ws).sum())
        results["C0_annual_circ_shift"][k] = hits / n_ref

    # C1: Coverage-aware uniform randomization of reference times
    for k in range(n_perm):
        samp = np.empty(n_ref, dtype=float)
        ptr = 0
        for y in unique_years:
            cnt = len(ref_by_y[y])
            if cnt == 0:
                continue
            samp[ptr:ptr + cnt] = rng.choice(pools_by_year[y], size=cnt, replace=True) + rng.uniform(-1800.0, 1800.0, size=cnt)
            ptr += cnt
        for wi, ws in enumerate(w_secs):
            results["C1_coverage_aware_unif"][k, wi] = fast_match_flags(samp, pipe_sorted, ws).mean()

    # C2: Local temporal displacement (rejection-sampled to stay inside valid coverage)
    for label, d_lo, d_hi in (("C2_local_2_7d", 2, 7), ("C2_local_7_14d", 7, 14), ("C2_local_14_30d", 14, 30)):
        rej_total = 0
        for k in range(n_perm):
            shifted = ref_sec.copy()
            active = np.ones(n_ref, dtype=bool)
            for _ in range(8):
                n_act = int(active.sum())
                if n_act == 0:
                    break
                signs = rng.choice(np.array([-1.0, 1.0]), size=n_act)
                mags = rng.uniform(d_lo * 86400.0, d_hi * 86400.0, size=n_act)
                cand = ref_sec[active] + signs * mags
                ok, _, _, _, _ = check_eligibility(cand, rd_sec, min_n_pm6h=12, max_nearest_h=2.0)
                idx_act = np.where(active)[0]
                shifted[idx_act[ok]] = cand[ok]
                active[idx_act[ok]] = False
                rej_total += int((~ok).sum())
            if active.any():
                for idx in np.where(active)[0]:
                    shifted[idx] = rng.choice(pools_by_year[int(ref_years[idx])]) + rng.uniform(-1800.0, 1800.0)
            for wi, ws in enumerate(w_secs):
                results[label][k, wi] = fast_match_flags(shifted, pipe_sorted, ws).mean()
        meta["c2_rejections"][label] = rej_total

    # C3: Coverage-aware quarterly block circular shift
    for k in range(n_perm):
        shifted_list = []
        for (y, q), (rs, qs, qdur) in q_groups.items():
            accepted = False
            for _ in range(10):
                shift = rng.uniform(86400.0, max(86401.0, qdur - 86400.0))
                cand = qs + ((rs - qs + shift) % qdur)
                ok, _, _, _, _ = check_eligibility(cand, rd_sec, min_n_pm6h=12, max_nearest_h=2.0)
                if ok.mean() >= 0.8:
                    shifted_list.append(cand[ok])
                    accepted = True
                    break
            if not accepted:
                meta["c3_fallbacks"] += 1
                shifted_list.append(rng.choice(pools_by_year[y], size=len(rs), replace=True) + rng.uniform(-1800.0, 1800.0, size=len(rs)))
        samp = np.concatenate(shifted_list)
        for wi, ws in enumerate(w_secs):
            results["C3_quarterly_block_shift"][k, wi] = fast_match_flags(samp, pipe_sorted, ws).mean()

    return results, meta


def block_bootstrap_ci(
    ref_el: pd.DataFrame,
    flags_id: np.ndarray,
    flags_r1: np.ndarray,
    chance_mean: float,
    block_col: str,
    n_boot: int = 1000,
    seed: int = 42,
) -> dict:
    rng = np.random.default_rng(seed)
    blocks = ref_el[block_col].to_numpy()
    idx_by_b = [np.where(blocks == b)[0] for b in np.unique(blocks)]
    n_b = len(idx_by_b)
    obs_b = np.zeros(n_boot)
    diff_b = np.zeros(n_boot)
    for k in range(n_boot):
        pick = rng.integers(0, n_b, size=n_b)
        idx = np.concatenate([idx_by_b[p] for p in pick])
        obs_b[k] = flags_id[idx].mean()
        diff_b[k] = flags_id[idx].mean() - flags_r1[idx].mean()
    adj_b = (obs_b - chance_mean) / (1.0 - chance_mean) if chance_mean < 1.0 else np.full(n_boot, np.nan)
    return {
        f"{block_col}_boot_obs_lo": round(float(np.percentile(obs_b, 2.5)), 4),
        f"{block_col}_boot_obs_hi": round(float(np.percentile(obs_b, 97.5)), 4),
        f"{block_col}_boot_adj_lo": round(float(np.nanpercentile(adj_b, 2.5)), 4) if np.isfinite(adj_b).any() else np.nan,
        f"{block_col}_boot_adj_hi": round(float(np.nanpercentile(adj_b, 97.5)), 4) if np.isfinite(adj_b).any() else np.nan,
        f"{block_col}_boot_diff_id_r1_lo": round(float(np.percentile(diff_b, 2.5)), 4),
        f"{block_col}_boot_diff_id_r1_hi": round(float(np.percentile(diff_b, 97.5)), 4),
    }


def make_figures(
    fig_dir: Path,
    rob_df: pd.DataFrame,
    elig_sens: pd.DataFrame,
    conv_df: pd.DataFrame,
    dens_df: pd.DataFrame,
    sub_df: pd.DataFrame,
    ext_df: pd.DataFrame,
):
    plt.rcParams["font.size"] = 9.3
    x = np.arange(len(WINDOWS_MIN))
    xl = [WIN_LABELS[w] for w in WINDOWS_MIN]
    colors = {
        "C0_annual_circ_shift": "#dc2626",
        "C1_coverage_aware_unif": "#0d9488",
        "C2_local_7_14d": "#7c3aed",
        "C3_quarterly_block_shift": "#f59e0b",
    }
    labels = {
        "C0_annual_circ_shift": "C0: Annual circular shift (L4)",
        "C1_coverage_aware_unif": "C1: Coverage-aware uniform",
        "C2_local_7_14d": "C2: Local displacement (7–14d)",
        "C3_quarterly_block_shift": "C3: Quarterly block shift",
    }
    main_models = list(colors.keys())

    fig, ax = plt.subplots(figsize=(9.2, 5.1))
    obs = rob_df[rob_df["null_model"] == "C0_annual_circ_shift"].sort_values("window_min")["a_obs"].to_numpy() * 100
    ax.plot(x, obs, "o-", color="#1d4ed8", lw=2.5, label="Observed (E12 Identity, n=720)")
    for m in main_models:
        sub = rob_df[rob_df["null_model"] == m].sort_values("window_min")
        ax.plot(x, sub["a_chance"].to_numpy() * 100, "--", marker="^", color=colors[m], lw=1.7, label=labels[m])
    ax.set_xticks(x); ax.set_xticklabels(xl); ax.set_ylim(0, 105)
    ax.set_ylabel("Agreement (%)"); ax.set_xlabel("Symmetric matching window")
    ax.set_title("L5 Fig 1: Observed Agreement vs Alternative Null Models (n_perm=1,000)")
    ax.grid(alpha=0.3); ax.legend(fontsize=8.2, loc="upper left")
    fig.tight_layout(); fig.savefig(fig_dir / "fig1_observed_vs_null_models.png", dpi=150); plt.close(fig)

    fig, ax = plt.subplots(figsize=(9.0, 4.9))
    for m in main_models:
        sub = rob_df[rob_df["null_model"] == m].sort_values("window_min")
        ax.plot(x, sub["a_excess"].to_numpy() * 100, "o-", color=colors[m], lw=2.1, label=labels[m])
    ax.axhline(0, color="#0f172a", lw=0.9, ls=":")
    ax.set_xticks(x); ax.set_xticklabels(xl)
    ax.set_ylabel("Excess agreement A_obs − A_chance (pct pts)"); ax.set_xlabel("Symmetric matching window")
    ax.set_title("L5 Fig 2: Excess Temporal Agreement Across Null Models")
    ax.grid(alpha=0.3); ax.legend(fontsize=8.4)
    fig.tight_layout(); fig.savefig(fig_dir / "fig2_excess_agreement_windows.png", dpi=150); plt.close(fig)

    fig, ax = plt.subplots(figsize=(9.0, 4.9))
    for m in main_models:
        sub = rob_df[rob_df["null_model"] == m].sort_values("window_min")
        ax.plot(x, sub["a_adjusted"].to_numpy() * 100, "s-", color=colors[m], lw=2.1, label=labels[m])
    ax.axhline(0, color="#0f172a", lw=0.9, ls=":")
    ax.set_xticks(x); ax.set_xticklabels(xl)
    ax.set_ylabel("Chance-adjusted agreement (%)"); ax.set_xlabel("Symmetric matching window")
    ax.set_title("L5 Fig 3: Chance-Adjusted Agreement (NOT Cohen's kappa or accuracy)")
    ax.grid(alpha=0.3); ax.legend(fontsize=8.4)
    fig.tight_layout(); fig.savefig(fig_dir / "fig3_chance_adjusted_windows.png", dpi=150); plt.close(fig)

    hm = elig_sens[~elig_sens["require_both_sides"]].pivot(index="min_n_pm6h", columns="max_nearest_h", values="a_excess_pm2h")
    fig, ax = plt.subplots(figsize=(7.6, 4.8))
    im = ax.imshow(hm.to_numpy() * 100, cmap="YlGnBu", aspect="auto")
    ax.set_xticks(range(len(hm.columns))); ax.set_xticklabels([f"≤{c:g}h" for c in hm.columns])
    ax.set_yticks(range(len(hm.index))); ax.set_yticklabels([f"≥{i}" for i in hm.index])
    ax.set_xlabel("Max nearest-RD distance"); ax.set_ylabel("Min RD pairs within ±6h")
    for r_i, rv in enumerate(hm.index):
        for c_i, cv in enumerate(hm.columns):
            val = hm.loc[rv, cv] * 100
            cnt = int(elig_sens[(~elig_sens["require_both_sides"]) & (elig_sens["min_n_pm6h"] == rv) & (elig_sens["max_nearest_h"] == cv)]["eligible_count"].iloc[0])
            ax.text(c_i, r_i, f"+{val:.1f}%p\n(n={cnt})", ha="center", va="center", fontsize=8.0, color="white" if val > 25.0 else "#0f172a")
    fig.colorbar(im, ax=ax, label="Excess agreement at ±2h (pct pts)")
    ax.set_title("L5 Fig 4: Coverage Eligibility Sensitivity (±2h, C0 Null)")
    fig.tight_layout(); fig.savefig(fig_dir / "fig4_eligibility_heatmap.png", dpi=150); plt.close(fig)

    fig, ax = plt.subplots(figsize=(8.4, 4.6))
    for m in main_models:
        sub = conv_df[(conv_df["null_model"] == m) & (conv_df["window_min"] == 120)].sort_values("n_replicates")
        ax.errorbar(sub["n_replicates"], sub["chance_mean"] * 100, yerr=sub["mc_se"] * 100 * 1.96,
                    marker="o", capsize=4, color=colors[m], lw=1.9, label=labels[m])
    ax.set_xlabel("Number of Monte Carlo replicates")
    ax.set_ylabel("Chance agreement at ±2h (%) ± 1.96·MC_SE")
    ax.set_title("L5 Fig 5: Monte Carlo Convergence (±2h)")
    ax.grid(alpha=0.3); ax.legend(fontsize=8.2)
    fig.tight_layout(); fig.savefig(fig_dir / "fig5_mc_convergence.png", dpi=150); plt.close(fig)

    fig, ax = plt.subplots(figsize=(8.4, 4.8))
    sc = ax.scatter(dens_df["events_per_obs_day"], dens_df["chance_pm6h_c0"] * 100,
                    c=dens_df["year"], cmap="viridis", s=70, edgecolor="white", linewidth=0.7)
    for _, r in dens_df.iterrows():
        ax.text(r["events_per_obs_day"] + 0.04, r["chance_pm6h_c0"] * 100 + 0.6, str(int(r["year"])), fontsize=7.5)
    fig.colorbar(sc, ax=ax, label="Year")
    ax.set_xlabel("E12 Identity events per observed day")
    ax.set_ylabel("Annual chance agreement at ±6h (%, C0 null)")
    ax.set_title("L5 Fig 6: Annual Event Density vs Chance Agreement (±6h, 2007–2023)")
    ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(fig_dir / "fig6_event_density_vs_chance.png", dpi=150); plt.close(fig)

    s_cat = sub_df[(sub_df["subgroup_type"].isin(["category", "quality_index"])) & (sub_df["window_min"] == 360)]
    fig, ax = plt.subplots(figsize=(9.4, 4.8))
    bars = ax.bar(s_cat["subgroup_value"], s_cat["a_adjusted"] * 100, color="#0d9488", alpha=0.88)
    for b, (_, r) in zip(bars, s_cat.iterrows()):
        ax.text(b.get_x() + b.get_width()/2, b.get_height() + 2, f"n={int(r['n'])}\n{r['a_adjusted']*100:.1f}%", ha="center", fontsize=7.8)
    ax.axhline(0, color="#0f172a", lw=0.8)
    ax.set_ylim(min(-10, float(s_cat["a_adjusted"].min() * 100) - 10), 100)
    ax.set_ylabel("Chance-adjusted agreement (%) at ±6h (C1 null)")
    ax.set_title("L5 Fig 7: Subgroup Chance-Adjusted Agreement (±6h, C1 null)")
    ax.tick_params(axis="x", rotation=18); ax.grid(axis="y", alpha=0.3)
    fig.tight_layout(); fig.savefig(fig_dir / "fig7_subgroup_chance_adjusted.png", dpi=150); plt.close(fig)

    e6 = ext_df[ext_df["window_min"] == 360]
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.6), sharey=True)
    for ax, nm, title in ((axes[0], "C0_annual_circ_shift", "C0: Annual Circular Shift"), (axes[1], "C1_coverage_aware_unif", "C1: Coverage-Aware Uniform")):
        sub = e6[e6["null_model"] == nm]
        bars = ax.bar(sub["catalog"], sub["a_adjusted"] * 100, color=["#2563eb", "#0891b2", "#ca8a04", "#be185d"], alpha=0.88)
        for b, (_, r) in zip(bars, sub.iterrows()):
            ax.text(b.get_x() + b.get_width()/2, b.get_height() + 1.5, f"{r['a_adjusted']*100:.1f}%\n(ex +{r['a_excess']*100:.1f})", ha="center", fontsize=7.8)
        ax.set_title(f"2011 (±6h) — {title}")
        ax.set_ylim(0, 100); ax.grid(axis="y", alpha=0.3)
    axes[0].set_ylabel("Chance-adjusted agreement (%)")
    fig.suptitle("L5 Fig 8: 2011 External Catalog Chance-Adjusted Agreement (n=59)", fontweight="bold")
    fig.tight_layout(); fig.savefig(fig_dir / "fig8_external_catalog_nulls_2011.png", dpi=150); plt.close(fig)


def main():
    t0 = time.time()
    p = argparse.ArgumentParser()
    p.add_argument("--ref-csv", type=Path, default=Path("external_catalogs/cme_seg_lasco/processed/cme_seg_lasco_events.csv"))
    p.add_argument("--out-dir", type=Path, default=Path("results/l5_methodology_robustness_001"))
    p.add_argument("--n-perm", type=int, default=1000)
    p.add_argument("--n-boot", type=int, default=1000)
    args = p.parse_args()

    out = args.out_dir
    fig_dir = out / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    ref = pd.read_csv(args.ref_csv)
    ref["event_dt"] = pd.to_datetime(ref["event_time_utc"], utc=True)
    ref["year_month"] = ref["event_dt"].dt.strftime("%Y-%m")
    rd_sec, annual_rd = load_rd_manifest_all(2007, 2023)
    pipe_id = load_pipe("identity", 2007, 2023)
    pipe_r1 = load_pipe("r1", 2007, 2023)
    pipe_id_sec = pipe_id["t0_sec"].to_numpy()
    pipe_r1_sec = pipe_r1["t0_sec"].to_numpy()

    ref_07_23 = ref[(ref["event_year"] >= 2007) & (ref["event_year"] <= 2023)].reset_index(drop=True)
    r07_sec = to_unix_sec(ref_07_23["event_dt"])
    elig, n_pm6, near_h, _, _ = check_eligibility(r07_sec, rd_sec, min_n_pm6h=12, max_nearest_h=2.0)
    ref_el = ref_07_23.loc[elig].reset_index(drop=True)
    ref_ex = ref_07_23.loc[~elig].copy()
    ref_ex["n_pairs_pm6h"] = n_pm6[~elig]
    ref_ex["nearest_rd_abs_h"] = np.round(near_h[~elig], 2)
    ref_ex["gap_cause"] = np.where(ref_ex["event_year"] == 2015, "2015_SUPERIOR_CONJUNCTION_GAP",
                          np.where(ref_ex["nearest_rd_abs_h"] > 24.0, "MAJOR_ARCHIVE_OR_INSTRUMENT_GAP_GT24H",
                          np.where(ref_ex["n_pairs_pm6h"] == 0, "ZERO_RD_IN_PM6H", "LOW_CADENCE_OR_PARTIAL_COVERAGE")))
    ref_ex[["reference_event_id", "event_time_utc", "event_year", "category", "quality_index", "n_pairs_pm6h", "nearest_rd_abs_h", "gap_cause"]].to_csv(out / "excluded_reference_event_audit.csv", index=False)

    obs_2h = float(fast_match_flags(to_unix_sec(ref_el["event_dt"]), pipe_id_sec, 7200.0).mean())
    obs_6h = float(fast_match_flags(to_unix_sec(ref_el["event_dt"]), pipe_id_sec, 21600.0).mean())
    l4_audit = {
        "ref_total": int(len(ref)), "ref_2007_2023": int(len(ref_07_23)),
        "eligible_l4_baseline": int(len(ref_el)), "excluded_l4_baseline": int(len(ref_ex)),
        "excluded_breakdown": ref_ex["gap_cause"].value_counts().to_dict(),
        "identity_events": int(len(pipe_id)), "r1_events": int(len(pipe_r1)),
        "obs_agreement_pm2h": round(obs_2h, 4), "obs_agreement_pm6h": round(obs_6h, 4),
        "matches_l4_baseline_exact": bool(len(ref_el) == 720 and len(ref_ex) == 276 and len(pipe_id) == 20658 and len(pipe_r1) == 20698),
        "assignment_note": "L4 used exact Hungarian for components |cr|*|cp|<=10,000 and greedy fallback above that threshold.",
    }
    (out / "l4_reproduction_audit.json").write_text(json.dumps(l4_audit, indent=2), encoding="utf-8")
    print(f"[AUDIT] L4 exact={l4_audit['matches_l4_baseline_exact']} elig={len(ref_el)} ex={len(ref_ex)} obs2h={obs_2h:.4f} obs6h={obs_6h:.4f}", flush=True)

    # Coverage eligibility sensitivity
    elig_rows = []
    rng_e = np.random.default_rng(42)
    for both in (False, True):
        for mn in (6, 9, 12, 15, 18):
            for mh in (0.5, 1.0, 2.0, 3.0):
                e_m, _, _, _, _ = check_eligibility(r07_sec, rd_sec, min_n_pm6h=mn, max_nearest_h=mh, require_both_sides=both)
                sub_sec = r07_sec[e_m]
                sub_y = ref_07_23.loc[e_m, "event_year"].to_numpy(dtype=int)
                a2 = float(fast_match_flags(sub_sec, pipe_id_sec, 7200.0).mean()) if len(sub_sec) else np.nan
                a6 = float(fast_match_flags(sub_sec, pipe_id_sec, 21600.0).mean()) if len(sub_sec) else np.nan
                ch_rates = []
                uy = sorted(np.unique(sub_y).tolist())
                for _ in range(100):
                    hits = 0
                    for y in uy:
                        ys = (pd.Timestamp(f"{y}-01-01T00:00:00Z") - EPOCH_UTC).total_seconds()
                        ye = (pd.Timestamp(f"{y+1}-01-01T00:00:00Z") - EPOCH_UTC).total_seconds()
                        ps = pipe_id_sec[(pipe_id_sec >= ys) & (pipe_id_sec < ye)]
                        sh = rng_e.uniform(86400.0, (ye - ys) - 86400.0)
                        ps_s = np.sort(ys + ((ps - ys + sh) % (ye - ys)))
                        hits += int(fast_match_flags(sub_sec[sub_y == y], ps_s, 7200.0).sum())
                    ch_rates.append(hits / len(sub_sec))
                c2 = float(np.mean(ch_rates))
                elig_rows.append({
                    "min_n_pm6h": mn, "max_nearest_h": mh, "require_both_sides": both,
                    "eligible_count": int(e_m.sum()), "excluded_count": int((~e_m).sum()),
                    "a_obs_pm2h": round(a2, 4), "a_chance_pm2h": round(c2, 4),
                    "a_excess_pm2h": round(a2 - c2, 4), "a_adjusted_pm2h": round(chance_adjusted(a2, c2), 4),
                    "a_obs_pm6h": round(a6, 4),
                })
    elig_sens = pd.DataFrame(elig_rows)
    elig_sens.to_csv(out / "coverage_eligibility_sensitivity.csv", index=False)

    print("[NULL] Running 4 null models (1,000 replicates)...", flush=True)
    pools_by_year = build_eligible_pools_by_year(rd_sec, 2007, 2023, step_sec=3600.0)
    null_id, null_meta = run_null_models(ref_el, pipe_id_sec, rd_sec, pools_by_year, n_perm=args.n_perm, seed=42)
    null_r1, _ = run_null_models(ref_el, pipe_r1_sec, rd_sec, pools_by_year, n_perm=args.n_perm, seed=42)

    pd.DataFrame([{
        "null_model": k, "n_perm": args.n_perm, "seed": 42,
        "c2_rejections": null_meta["c2_rejections"].get(k, 0),
        "c3_fallbacks": null_meta["c3_fallbacks"] if k == "C3_quarterly_block_shift" else 0,
    } for k in null_id.keys()]).to_csv(out / "null_model_audit.csv", index=False)

    rep_rows = []
    for m, arr in null_id.items():
        for k in range(min(200, args.n_perm)):
            row = {"null_model": m, "replicate": k}
            for wi, w in enumerate(WINDOWS_MIN):
                row[f"w_{w}m"] = round(float(arr[k, wi]), 5)
            rep_rows.append(row)
    pd.DataFrame(rep_rows).to_csv(out / "null_model_replicates.csv", index=False)

    ref_el_sec = to_unix_sec(ref_el["event_dt"])
    rob_rows, adj_rows, conv_rows, id_r1_rows = [], [], [], []
    for wi, w in enumerate(WINDOWS_MIN):
        fl_id = fast_match_flags(ref_el_sec, pipe_id_sec, w * 60.0)
        fl_r1 = fast_match_flags(ref_el_sec, pipe_r1_sec, w * 60.0)
        a_obs_id, a_obs_r1 = float(fl_id.mean()), float(fl_r1.mean())
        lo_w, hi_w = wilson_ci(int(fl_id.sum()), len(fl_id))
        for m, arr in null_id.items():
            vals = arr[:, wi]
            ch_m, ch_sd = float(vals.mean()), float(vals.std())
            ex = a_obs_id - ch_m
            adj = chance_adjusted(a_obs_id, ch_m)
            ci_yr = block_bootstrap_ci(ref_el, fl_id, fl_r1, ch_m, "event_year", n_boot=args.n_boot, seed=42 + wi)
            ci_mo = block_bootstrap_ci(ref_el, fl_id, fl_r1, ch_m, "year_month", n_boot=args.n_boot, seed=99 + wi)
            rob_rows.append({
                "null_model": m, "window_min": w, "window_label": WIN_LABELS[w],
                "n_eligible": len(ref_el), "a_obs": round(a_obs_id, 4),
                "wilson_lo": round(lo_w, 4), "wilson_hi": round(hi_w, 4),
                "a_chance": round(ch_m, 4), "chance_sd": round(ch_sd, 4),
                "chance_p025": round(float(np.percentile(vals, 2.5)), 4),
                "chance_p975": round(float(np.percentile(vals, 97.5)), 4),
                "a_excess": round(ex, 4), "a_adjusted": round(adj, 4) if np.isfinite(adj) else np.nan,
                **ci_yr, **ci_mo,
            })
            adj_rows.append({
                "null_model": m, "window_min": w, "window_label": WIN_LABELS[w],
                "a_obs": round(a_obs_id, 4), "a_chance": round(ch_m, 4),
                "a_excess": round(ex, 4), "a_adjusted": round(adj, 4) if np.isfinite(adj) else np.nan,
            })
            for n_sub in (100, 500, 1000):
                if n_sub > args.n_perm:
                    continue
                sv = vals[:n_sub]
                conv_rows.append({
                    "null_model": m, "window_min": w, "n_replicates": n_sub,
                    "chance_mean": round(float(sv.mean()), 5),
                    "chance_sd": round(float(sv.std()), 5),
                    "mc_se": round(float(sv.std() / np.sqrt(n_sub)), 5),
                })
            ch_r1 = float(null_r1[m][:, wi].mean())
            ex_r1 = a_obs_r1 - ch_r1
            adj_r1 = chance_adjusted(a_obs_r1, ch_r1)
            id_r1_rows.append({
                "null_model": m, "window_min": w, "window_label": WIN_LABELS[w],
                "obs_id": round(a_obs_id, 4), "obs_r1": round(a_obs_r1, 4), "diff_obs_id_minus_r1": round(a_obs_id - a_obs_r1, 4),
                "chance_id": round(ch_m, 4), "chance_r1": round(ch_r1, 4), "diff_chance": round(ch_m - ch_r1, 4),
                "excess_id": round(ex, 4), "excess_r1": round(ex_r1, 4), "diff_excess": round(ex - ex_r1, 4),
                "adj_id": round(adj, 4) if np.isfinite(adj) else np.nan,
                "adj_r1": round(adj_r1, 4) if np.isfinite(adj_r1) else np.nan,
            })

    rob_df = pd.DataFrame(rob_rows)
    rob_df.to_csv(out / "matching_window_robustness.csv", index=False)
    pd.DataFrame(adj_rows).to_csv(out / "chance_adjusted_agreement.csv", index=False)
    conv_df = pd.DataFrame(conv_rows)
    conv_df.to_csv(out / "null_model_convergence.csv", index=False)
    pd.DataFrame(id_r1_rows).to_csv(out / "identity_r1_paired_robustness.csv", index=False)

    # Annual event density
    dens_rows = []
    fl_6h = fast_match_flags(ref_el_sec, pipe_id_sec, 21600.0)
    for _, ar in annual_rd.iterrows():
        y = int(ar["year"])
        ys = (pd.Timestamp(f"{y}-01-01T00:00:00Z") - EPOCH_UTC).total_seconds()
        ye = (pd.Timestamp(f"{y+1}-01-01T00:00:00Z") - EPOCH_UTC).total_seconds()
        py = pipe_id_sec[(pipe_id_sec >= ys) & (pipe_id_sec < ye)]
        ry_mask = ref_el["event_year"].to_numpy() == y
        n_ry = int(ry_mask.sum())
        obs_y = float(fl_6h[ry_mask].mean()) if n_ry else np.nan
        ch_y = np.nan
        if n_ry and len(py):
            rng_d = np.random.default_rng(100 + y)
            hits = [fast_match_flags(ref_el_sec[ry_mask], np.sort(ys + ((py - ys + rng_d.uniform(86400.0, (ye - ys) - 86400.0)) % (ye - ys))), 21600.0).mean() for _ in range(300)]
            ch_y = float(np.mean(hits))
        dens_rows.append({
            "year": y, "observed_days": int(ar["observed_days"]), "n_rd_pairs": int(ar["n_rd_pairs"]),
            "max_gap_hours": float(ar["max_gap_hours"]), "pipeline_events": int(len(py)),
            "events_per_obs_day": round(len(py) / max(1, int(ar["observed_days"])), 3),
            "eligible_ref_events": n_ry, "obs_pm6h": round(obs_y, 4) if np.isfinite(obs_y) else np.nan,
            "chance_pm6h_c0": round(ch_y, 4) if np.isfinite(ch_y) else np.nan,
            "excess_pm6h_c0": round(obs_y - ch_y, 4) if (np.isfinite(obs_y) and np.isfinite(ch_y)) else np.nan,
            "adjusted_pm6h_c0": round(chance_adjusted(obs_y, ch_y), 4) if (np.isfinite(obs_y) and np.isfinite(ch_y)) else np.nan,
        })
    dens_df = pd.DataFrame(dens_rows)
    dens_df.to_csv(out / "annual_event_density.csv", index=False)

    # Subgroups (C1 null preserving subgroup year distribution)
    rng_s = np.random.default_rng(77)
    sub_in = ref_el.copy()
    sub_in["width_bin"] = pd.cut(sub_in["angular_width_deg"], bins=[0, 30, 60, 120, 240, 400], labels=["<=30", "31-60", "61-120", "121-240", ">240"])
    sub_rows = []
    for stype in ("category", "quality_index", "width_bin"):
        for val, g in sub_in.groupby(stype, observed=True):
            g_sec = to_unix_sec(g["event_dt"])
            g_years = g["event_year"].to_numpy(dtype=int)
            a6 = float(fast_match_flags(g_sec, pipe_id_sec, 21600.0).mean())
            rates = [fast_match_flags(np.array([rng_s.choice(pools_by_year[int(y)]) + rng_s.uniform(-1800.0, 1800.0) for y in g_years]), pipe_id_sec, 21600.0).mean() for _ in range(500)]
            c6 = float(np.mean(rates))
            sub_rows.append({
                "subgroup_type": stype, "subgroup_value": str(val), "window_min": 360,
                "n": len(g), "a_obs": round(a6, 4), "a_chance_c1": round(c6, 4),
                "a_excess": round(a6 - c6, 4), "a_adjusted": round(chance_adjusted(a6, c6), 4),
            })
    sub_df = pd.DataFrame(sub_rows)
    sub_df.to_csv(out / "subgroup_chance_agreement.csv", index=False)

    # 2011 external catalog check under C0-C3
    ref_11 = ref_el[ref_el["event_year"] == 2011].reset_index(drop=True)
    r11_sec = to_unix_sec(ref_11["event_dt"])
    ext_rows = []
    ext_defs = [
        ("E12_Identity", pipe_id[pipe_id["year"] == 2011]["t0_sec"].to_numpy()),
        ("CACTus", to_unix_sec(pd.to_datetime(pd.read_csv(CAT_RUNS / "inter_catalog_2011_002/cactus_normalized_events.csv")["start"], utc=True))),
        ("SEEDS", to_unix_sec(pd.to_datetime(pd.read_csv(CAT_RUNS / "inter_catalog_2011_002/seeds_normalized_events.csv")["start"], utc=True))),
        ("MVCC", to_unix_sec(pd.to_datetime(pd.read_csv(CAT_RUNS / "inter_catalog_2011_002/mvcc_normalized_events.csv")["start"], utc=True))),
    ]
    for cname, psec in ext_defs:
        null_c, _ = run_null_models(ref_11, psec, rd_sec, pools_by_year, n_perm=500, seed=42, windows_min=[180, 360])
        for wi, w in enumerate((180, 360)):
            a_o = float(fast_match_flags(r11_sec, np.sort(psec), w * 60.0).mean())
            for m in ("C0_annual_circ_shift", "C1_coverage_aware_unif", "C2_local_7_14d", "C3_quarterly_block_shift"):
                cm = float(null_c[m][:, wi].mean())
                ext_rows.append({
                    "catalog": cname, "n_events": int(len(psec)), "window_min": w, "null_model": m,
                    "a_obs": round(a_o, 4), "a_chance": round(cm, 4),
                    "a_excess": round(a_o - cm, 4), "a_adjusted": round(chance_adjusted(a_o, cm), 4),
                })
    ext_df = pd.DataFrame(ext_rows)
    ext_df.to_csv(out / "external_catalog_robustness_2011.csv", index=False)

    # Unmatched reference event audit (56 events)
    unm_p = L4_DIR / "unmatched_reference_events_id_6h.csv"
    if unm_p.is_file():
        unm = pd.read_csv(unm_p)
        u_sec = to_unix_sec(pd.to_datetime(unm["event_time_utc"], utc=True))
        pos = np.searchsorted(pipe_id_sec, u_sec)
        d_l = np.where(pos > 0, (u_sec - pipe_id_sec[np.maximum(pos - 1, 0)]) / 3600.0, np.inf)
        d_r = np.where(pos < len(pipe_id_sec), (pipe_id_sec[np.minimum(pos, len(pipe_id_sec) - 1)] - u_sec) / 3600.0, np.inf)
        nearest_pipe_h = np.minimum(d_l, d_r)
        _, n_pm6_u, near_rd_u, _, _ = check_eligibility(u_sec, rd_sec, 12, 2.0)
        unm["nearest_pipe_event_h"] = np.round(nearest_pipe_h, 2)
        unm["n_rd_pairs_pm6h"] = n_pm6_u
        unm["nearest_rd_h"] = np.round(near_rd_u, 2)
        unm["evidence_category"] = np.where(nearest_pipe_h <= 12.0, "NEARBY_EVENT_6_TO_12H_TIMING_OFFSET",
                                   np.where(nearest_pipe_h <= 24.0, "NEARBY_EVENT_12_TO_24H",
                                   np.where(n_pm6_u < 20, "PARTIAL_LOCAL_CADENCE_LT20_PAIRS",
                                            "NO_PIPELINE_EVENT_WITHIN_24H_VIEWING_OR_WEAK_SIGNAL")))
        unm.to_csv(out / "unmatched_reference_event_audit.csv", index=False)

    make_figures(fig_dir, rob_df, elig_sens, conv_df, dens_df, sub_df, ext_df)
    print(f"[DONE] Phase L5 completed in {time.time() - t0:.1f}s -> {out}", flush=True)


if __name__ == "__main__":
    main()
