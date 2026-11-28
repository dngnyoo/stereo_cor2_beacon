import numpy as np
from experiments.ret_tracking.ret_evidence_engine import PolarGridGeometry
from experiments.ret_tracking.signed_evidence_s4_engine import compute_directional_dominance_pa

grid = PolarGridGeometry(sx=128.0, sy=128.0, n_r_bins=101, n_pa_bins=360, r_min_px=20.0, r_max_px=120.0)
r_bins = grid.r_bins
p_pos = np.exp(-0.5 * ((r_bins - 65.0) / 3.0) ** 2)
p_neg = np.exp(-0.5 * ((r_bins - 65.0) / 3.0) ** 2)
p_val = np.ones_like(r_bins, dtype=bool)

dom = compute_directional_dominance_pa(p_pos, p_neg, r_bins, pa_deg=90.0, p_val=p_val, lag_range_px=30)
print('c_out:', dom.c_out, 'c_in:', dom.c_in, 'c_zero:', dom.c_zero, 'd_comp:', dom.d_competitive, 'class:', dom.dominance_class)
