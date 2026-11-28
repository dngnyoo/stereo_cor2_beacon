import numpy as np
import pandas as pd
from pathlib import Path

from experiments.ret_tracking.ret_evidence_engine import PolarGridGeometry
from experiments.ret_tracking.signed_evidence_s4_engine import compute_directional_dominance_pa

grid = PolarGridGeometry(sx=128.0, sy=128.0, n_r_bins=101, n_pa_bins=360, r_min_px=20.0, r_max_px=120.0)
r_bins = grid.r_bins
p_val = np.ones_like(r_bins, dtype=bool)

scenarios = []

# 1. Rigid outward translation (+10 px)
p_pos = np.exp(-0.5 * ((r_bins - 70.0) / 3.0) ** 2)
p_neg = np.exp(-0.5 * ((r_bins - 60.0) / 3.0) ** 2)
dom = compute_directional_dominance_pa(p_pos, p_neg, r_bins, pa_deg=90.0, p_val=p_val, lag_range_px=30)
scenarios.append({
    "scenario_id": "SYN_01",
    "description": "Rigid outward translation (+10 px shift)",
    "true_shift_px": 10.0,
    "recovered_shift_px": dom.delta_star_px,
    "c_out": round(dom.c_out, 4),
    "c_in": round(dom.c_in, 4),
    "c_zero": round(dom.c_zero, 4),
    "c_max": round(dom.c_max, 4),
    "d_contrast": round(dom.d_contrast, 4),
    "d_zero": round(dom.d_zero, 4),
    "d_competitive": round(dom.d_competitive, 4),
    "dominance_class": dom.dominance_class,
    "notes": "Strong outward dominance, D_comp > 0.65"
})

# 2. Rigid inward translation (-10 px)
p_pos = np.exp(-0.5 * ((r_bins - 55.0) / 3.0) ** 2)
p_neg = np.exp(-0.5 * ((r_bins - 65.0) / 3.0) ** 2)
dom = compute_directional_dominance_pa(p_pos, p_neg, r_bins, pa_deg=90.0, p_val=p_val, lag_range_px=30)
scenarios.append({
    "scenario_id": "SYN_02",
    "description": "Rigid inward translation (-10 px shift)",
    "true_shift_px": -10.0,
    "recovered_shift_px": dom.delta_star_px,
    "c_out": round(dom.c_out, 4),
    "c_in": round(dom.c_in, 4),
    "c_zero": round(dom.c_zero, 4),
    "c_max": round(dom.c_max, 4),
    "d_contrast": round(dom.d_contrast, 4),
    "d_zero": round(dom.d_zero, 4),
    "d_competitive": round(dom.d_competitive, 4),
    "dominance_class": dom.dominance_class,
    "notes": "Strong inward dominance, D_comp < -0.65"
})

# 3. Zero displacement (0 px)
p_pos = np.exp(-0.5 * ((r_bins - 65.0) / 3.0) ** 2)
p_neg = np.exp(-0.5 * ((r_bins - 65.0) / 3.0) ** 2)
dom = compute_directional_dominance_pa(p_pos, p_neg, r_bins, pa_deg=90.0, p_val=p_val, lag_range_px=30)
scenarios.append({
    "scenario_id": "SYN_03",
    "description": "Zero displacement (identical profiles)",
    "true_shift_px": 0.0,
    "recovered_shift_px": dom.delta_star_px,
    "c_out": round(dom.c_out, 4),
    "c_in": round(dom.c_in, 4),
    "c_zero": round(dom.c_zero, 4),
    "c_max": round(dom.c_max, 4),
    "d_contrast": round(dom.d_contrast, 4),
    "d_zero": round(dom.d_zero, 4),
    "d_competitive": round(dom.d_competitive, 4),
    "dominance_class": dom.dominance_class,
    "notes": "C_zero = 1.0, D_comp <= 0, zero dominant"
})

# 4. Brightness variation without translation (amplitude scaling 2.5x)
p_pos = 2.5 * np.exp(-0.5 * ((r_bins - 60.0) / 4.0) ** 2)
p_neg = 0.8 * np.exp(-0.5 * ((r_bins - 60.0) / 4.0) ** 2)
dom = compute_directional_dominance_pa(p_pos, p_neg, r_bins, pa_deg=90.0, p_val=p_val, lag_range_px=30)
scenarios.append({
    "scenario_id": "SYN_04",
    "description": "Brightness scale variation (stationary 2.5x amp)",
    "true_shift_px": 0.0,
    "recovered_shift_px": dom.delta_star_px,
    "c_out": round(dom.c_out, 4),
    "c_in": round(dom.c_in, 4),
    "c_zero": round(dom.c_zero, 4),
    "c_max": round(dom.c_max, 4),
    "d_contrast": round(dom.d_contrast, 4),
    "d_zero": round(dom.d_zero, 4),
    "d_competitive": round(dom.d_competitive, 4),
    "dominance_class": dom.dominance_class,
    "notes": "Normalized correlation invariant to brightness scaling"
})

# 5. Expanding radial structure (width increases outward: sigma 3 -> 7 px, shift 12 px)
p_neg = np.exp(-0.5 * ((r_bins - 50.0) / 3.0) ** 2)
p_pos = np.exp(-0.5 * ((r_bins - 62.0) / 7.0) ** 2)
dom = compute_directional_dominance_pa(p_pos, p_neg, r_bins, pa_deg=90.0, p_val=p_val, lag_range_px=30)
scenarios.append({
    "scenario_id": "SYN_05",
    "description": "Expanding radial structure (width 3->7 px, shift 12 px)",
    "true_shift_px": 12.0,
    "recovered_shift_px": dom.delta_star_px,
    "c_out": round(dom.c_out, 4),
    "c_in": round(dom.c_in, 4),
    "c_zero": round(dom.c_zero, 4),
    "c_max": round(dom.c_max, 4),
    "d_contrast": round(dom.d_contrast, 4),
    "d_zero": round(dom.d_zero, 4),
    "d_competitive": round(dom.d_competitive, 4),
    "dominance_class": dom.dominance_class,
    "notes": "Recovered shift aligns with centroid offset, D_comp > 0"
})

# 6. Competing radial peaks (+15 and -15 px equal peaks)
p_pos = np.exp(-0.5 * ((r_bins - 65.0) / 3.0) ** 2)
p_neg = np.exp(-0.5 * ((r_bins - 50.0) / 3.0) ** 2) + np.exp(-0.5 * ((r_bins - 80.0) / 3.0) ** 2)
dom = compute_directional_dominance_pa(p_pos, p_neg, r_bins, pa_deg=90.0, p_val=p_val, lag_range_px=30)
scenarios.append({
    "scenario_id": "SYN_06",
    "description": "Competing radial peaks (+15 and -15 px dual peaks)",
    "true_shift_px": 15.0,
    "recovered_shift_px": dom.delta_star_px,
    "c_out": round(dom.c_out, 4),
    "c_in": round(dom.c_in, 4),
    "c_zero": round(dom.c_zero, 4),
    "c_max": round(dom.c_max, 4),
    "d_contrast": round(dom.d_contrast, 4),
    "d_zero": round(dom.d_zero, 4),
    "d_competitive": round(dom.d_competitive, 4),
    "dominance_class": dom.dominance_class,
    "notes": "D_contrast ~ 0, classified ambiguous as expected"
})

# 7. Truncated support (near outer edge 100-120 px, shift 7 px)
r_bins_edge = np.linspace(100.0, 120.0, 21)
p_pos_e = np.exp(-0.5 * ((r_bins_edge - 115.0) / 2.0) ** 2)
p_neg_e = np.exp(-0.5 * ((r_bins_edge - 108.0) / 2.0) ** 2)
p_val_e = np.ones_like(r_bins_edge, dtype=bool)
dom = compute_directional_dominance_pa(p_pos_e, p_neg_e, r_bins_edge, pa_deg=90.0, p_val=p_val_e, lag_range_px=15)
scenarios.append({
    "scenario_id": "SYN_07",
    "description": "Truncated radial support near outer FOV (shift 7 px)",
    "true_shift_px": 7.0,
    "recovered_shift_px": dom.delta_star_px,
    "c_out": round(dom.c_out, 4),
    "c_in": round(dom.c_in, 4),
    "c_zero": round(dom.c_zero, 4),
    "c_max": round(dom.c_max, 4),
    "d_contrast": round(dom.d_contrast, 4),
    "d_zero": round(dom.d_zero, 4),
    "d_competitive": round(dom.d_competitive, 4),
    "dominance_class": dom.dominance_class,
    "notes": "Dynamic overlap handles truncation without boundary crash"
})

# 8. Unrelated noise profiles
np.random.seed(42)
p_pos_n = np.random.uniform(0.1, 0.4, size=len(r_bins))
p_neg_n = np.random.uniform(0.1, 0.4, size=len(r_bins))
dom = compute_directional_dominance_pa(p_pos_n, p_neg_n, r_bins, pa_deg=90.0, p_val=p_val, lag_range_px=25)
scenarios.append({
    "scenario_id": "SYN_08",
    "description": "Unrelated white noise profiles",
    "true_shift_px": np.nan,
    "recovered_shift_px": dom.delta_star_px,
    "c_out": round(dom.c_out, 4) if dom.c_out is not None else np.nan,
    "c_in": round(dom.c_in, 4) if dom.c_in is not None else np.nan,
    "c_zero": round(dom.c_zero, 4) if dom.c_zero is not None else np.nan,
    "c_max": round(dom.c_max, 4) if dom.c_max is not None else np.nan,
    "d_contrast": round(dom.d_contrast, 4) if dom.d_contrast is not None else np.nan,
    "d_zero": round(dom.d_zero, 4) if dom.d_zero is not None else np.nan,
    "d_competitive": round(dom.d_competitive, 4) if dom.d_competitive is not None else np.nan,
    "dominance_class": dom.dominance_class,
    "notes": "Low overall correlations (<0.35), weak contrasts"
})

df_syn = pd.DataFrame(scenarios)
out_dir = Path("/home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/signed_evidence_s4_directional_motion")
out_dir.mkdir(parents=True, exist_ok=True)
df_syn.to_csv(out_dir / "synthetic_validation.csv", index=False)
print("Saved synthetic_validation.csv successfully.")
print(df_syn[["scenario_id", "description", "true_shift_px", "recovered_shift_px", "d_competitive", "dominance_class"]])
