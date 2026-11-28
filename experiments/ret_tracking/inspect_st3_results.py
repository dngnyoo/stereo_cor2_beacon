import pandas as pd
from pathlib import Path

BASE = Path('/home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_st3_multi_surface_family/tables')
fm = pd.read_csv(BASE / 'family_membership.csv', dtype={'dataset_id': str})
rs = pd.read_csv(BASE / 'radial_separation_measurements.csv', dtype={'dataset_id': str})

print('=== 20101212 Notable Families (T40, T41, T51) ===')
d10 = fm[fm['dataset_id'] == '20101212'].sort_values(['n_components', 'max_score_c'], ascending=[False, False])
print(d10.head(12)[['family_id', 'n_components', 'pa_min', 'pa_max', 'n_pas', 'v_list_kms_json', 'max_score_c']].to_string(index=False))

print('\n=== 20101212 T40 Radial Separation Stats ===')
t40_fams = d10[(d10['pa_min'] <= 115) & (d10['pa_max'] >= 95) & (d10['n_components'] >= 2)]['family_id'].tolist()
for fid in t40_fams[:2]:
    sub_rs = rs[(rs['dataset_id'] == '20101212') & (rs['family_id'] == fid)]
    dmin, dmed, dmax = sub_rs['d_px'].min(), sub_rs['d_px'].median(), sub_rs['d_px'].max()
    print(f"{fid}: n_pts={len(sub_rs)}, d_min={dmin:.1f}, d_med={dmed:.1f}, d_max={dmax:.1f} px")

print('\n=== 20240503 Broad CME Families (PA 190-290) ===')
d03 = fm[(fm['dataset_id'] == '20240503') & (fm['pa_min'] <= 270) & (fm['pa_max'] >= 200)].sort_values(['n_components', 'max_score_c'], ascending=[False, False])
print(d03.head(8)[['family_id', 'n_components', 'pa_min', 'pa_max', 'n_pas', 'v_list_kms_json', 'max_score_c']].to_string(index=False))

print('\n=== 20240510 NE CME Families (PA 10-46) ===')
d24 = fm[(fm['dataset_id'] == '20240510') & (fm['pa_min'] <= 35) & (fm['pa_max'] >= 15) & (fm['n_pas'] >= 10)].sort_values('max_score_c', ascending=False)
print(d24.head(8)[['family_id', 'n_components', 'pa_min', 'pa_max', 'n_pas', 'v_list_kms_json', 'max_score_c']].to_string(index=False))

print('\n=== Sensitivity Summary ===')
print(pd.read_csv(BASE / 'st3_sensitivity.csv').to_string(index=False))
