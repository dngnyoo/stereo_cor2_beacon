import pandas as pd
import numpy as np

obs_df = pd.read_csv('/home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/signed_evidence_s3_reliability/per_observation_metrics.csv')
t51_obs = obs_df[obs_df['track_id'] == 51]

print("=== T51 Observations across Support Modes ===")
for mode in t51_obs['support_mode'].unique():
    sub = t51_obs[t51_obs['support_mode'] == mode]
    lags = sub['median_optimal_lag_px'].values
    print(f"Mode: {mode}")
    print(f"  Obs median lag values: {lags}")
    print(f"  Median of obs medians: {np.nanmedian(lags):.2f}")
    print(f"  Mean of obs medians:   {np.nanmean(lags):.2f}")
    print(f"  Q_lag mean:            {sub['q_lag_outward'].mean():.4f}")
    print(f"  Frac obs positive:     {(lags > 0).mean():.4f}")

# Also check PA-level metrics for T51
pa_df = pd.read_csv('/home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/signed_evidence_s3_reliability/per_pa_lag_metrics.csv')
t51_pa = pa_df[pa_df['track_id'] == 51]
print("\n=== T51 PA-Level Metrics ===")
for mode in t51_pa['support_mode'].unique():
    sub = t51_pa[t51_pa['support_mode'] == mode]
    sub_elig = sub[sub['is_jointly_eligible']]
    lags = sub_elig['optimal_lag_px'].dropna().values
    print(f"Mode: {mode}")
    print(f"  Total PAs: {len(sub)}, Eligible PAs: {len(lags)}")
    if len(lags) > 0:
        print(f"  PA Median lag: {np.median(lags):.2f}")
        print(f"  PA Mean lag:   {np.mean(lags):.2f}")
        print(f"  PA Pos frac:   {(lags > 0).mean():.4f}")
        print(f"  PA Neg frac:   {(lags < 0).mean():.4f}")
        print(f"  PA Zero frac:  {(lags == 0).mean():.4f}")
