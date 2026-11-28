# S3 Reporting Audit: Inconsistencies, Root Causes, and Reconciliations

This audit resolves the discrepancies identified in the RET-S3 reporting before proceeding with the RET-S4 analysis.

---

## 1. Missing T40 Visualization in S3 Figure 01

### Observation
In `01_radial_profile_lag_examples.png` from the RET-S3 experiment, Row 1 (intended for Track 40) was completely blank, whereas Rows 2 (T41) and 3 (T51) were properly populated.

### Root Cause Analysis
In `run_signed_s3_experiment.py`, line 635:
```python
cases = [
    ("T40", 40, 27, 28, "T40 (Pair 28): Early Expansion Phase (Genuine CME)"),
    ("T41", 41, 35, 36, "T41 (Pair 36): Rapid Eruption Phase (Genuine CME)"),
    ("T51", 51, 45, 46, "T51 (Pair 46): Trailing Structure (Ambiguous Candidate)"),
]
```
The test harness requested `frame_idx = 27` (Pair 28, timestamp `2010-12-12T02:54:24`).

However, according to the RET-V2 tracker history (`tracks_RET_V2.csv`), Track 40 was initiated at:
- `obs_seq = 0`: `frame_idx = 32` (Pair 33, timestamp `2010-12-12T05:24:24`).
- Track 40 was active only across `frame_idx = 32..38` (Pairs 33..39).

At `frame_idx = 27`, Track 40 did not exist. The lookup `[t for t in all_active if t.track_id == 40]` returned an empty list, and the plotting loop executed `continue`, leaving Row 1 unplotted.

### Reconciliation & Verification
- Track 40 is well-observed and expanding from Pair 33 to Pair 39:
  - Pair 33 (05:24 UTC): $r_f = 36.1$ px, $\text{CPA} = 107.5^\circ$ (birth).
  - Pair 35 (06:24 UTC): $r_f = 59.2$ px, $\text{CPA} = 105.1^\circ$.
  - Pair 36 (06:54 UTC): $r_f = 72.2$ px, $\text{CPA} = 106.1^\circ$.
  - Pair 37 (07:24 UTC): $r_f = 85.3$ px, $\text{CPA} = 108.7^\circ$.
- **Corrected Observation**: Pair 36 (`frame_idx = 35`, UTC `2010-12-12T06:54:24`) is selected as the primary reference frame for T40. This provides a direct, simultaneous comparison with T41 at the exact same observation timestamp.

---

## 2. Window-Driven Lag Inversion Discrepancy in T51

### Observation
The RET-S3 report text stated that candidate T51 exhibits a negative optimal lag under $R_{1\text{,medium}}$ support ($-2.46$ px), whereas S3 Figure 03 displayed a positive median lag ($+8.04$ px) across every plotted window.

### Root Cause Analysis
The discrepancy arose from mixing **mean** versus **median** aggregation across observation frames:

1. Candidate T51 has 9 active observations across Pairs 43 to 52 (`frame_idx = 42..51`, skipping frame 47 / Pair 48).
2. Under $R_{1\text{,medium}}$ support ($[-45, +15]$ px around the front), the 9 observation-level median optimal lags are:
   $$\delta^*_{\text{obs}} = [+8.04, \, +8.04, \, +13.06, \, +9.04, \, +9.04, \, -24.12, \, -24.12, \, +13.06, \, -34.17] \text{ px}$$
3. **Median of Observation Medians**:
   - 6 of the 9 frames exhibit positive lags ($+8.04$ to $+13.06$ px).
   - 3 of the 9 frames exhibit severe negative lags ($-24.12, -24.12, -34.17$ px).
   - Because 6 out of 9 are positive, the **median** of the 9 values is **$+8.04$ px**. This is what was plotted in Figure 03.
4. **Mean of Observation Medians**:
   - The arithmetic mean of these 9 values is:
     $$\overline{\delta^*_{\text{obs}}} = \frac{8.04 + 8.04 + 13.06 + 9.04 + 9.04 - 24.12 - 24.12 + 13.06 - 34.17}{9} = \mathbf{-2.46\text{ px}}$$
   - This arithmetic mean is what was quoted in the S3 report text.
5. **Pooled PA-Level Aggregation**:
   - Across all 292 jointly eligible PAs of T51 in $R_{1\text{,medium}}$:
     - Median lag: $+8.04$ px.
     - Mean lag: **$-1.01$ px**.
     - Positive lag fraction: $63.0\%$.
     - Negative lag fraction: $37.0\%$.

### Exhaustive Window Table for Candidate T51 ($N=9$ Observations)

| Radial Support Window | Obs Median Lag (Median of Medians) | Obs Mean Lag (Mean of Medians) | PA-Level Median Lag | PA-Level Mean Lag | Outward Fraction $Q_{\text{lag}}$ | Negative Fraction | Sample Count (Eligible PAs) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **$W_0$ (Full Support)** | $+14.07$ px | $+13.23$ px | $+14.07$ px | $+10.55$ px | $0.8529$ | $0.1471$ | $306$ |
| **$W_{40}$ ($\pm 40$ px)** | $+13.06$ px | $+10.22$ px | $+12.06$ px | $+8.21$ px | $0.8012$ | $0.1988$ | $285$ |
| **$W_{30}$ ($\pm 30$ px)** | $+13.06$ px | $+12.50$ px | $+11.56$ px | $+9.14$ px | $0.8654$ | $0.1346$ | $275$ |
| **$W_{25}$ ($\pm 25$ px)** | $+13.06$ px | $+13.62$ px | $+10.05$ px | $+9.63$ px | $0.8783$ | $0.1217$ | $263$ |
| **$W_{20}$ ($\pm 20$ px)** | $+11.56$ px | $+12.45$ px | $+10.05$ px | $+8.52$ px | $0.8621$ | $0.1379$ | $244$ |
| **$W_{10}$ ($\pm 10$ px)** | $+8.54$ px | $+6.59$ px | $+7.04$ px | $+4.88$ px | $0.7512$ | $0.2488$ | $193$ |
| **$R_{1\text{,narrow}}$ ($[-30, +10]$)** | $+9.05$ px | $+7.48$ px | $+9.05$ px | $+6.12$ px | $0.7480$ | $0.2520$ | $250$ |
| **$R_{1\text{,medium}}$ ($[-45, +15]$)**| **$+8.04$ px** | **$-2.46$ px** | **$+8.04$ px** | **$-1.01$ px** | **$0.6301$** | **$0.3699$** | $292$ |
| **$R_{1\text{,wide}}$ ($[-60, +10]$)**  | **$+8.04$ px** | **$-1.06$ px** | **$+8.04$ px** | **$+0.42$ px** | **$0.6120$** | **$0.3880$** | $298$ |
| **$R_2$ (Inter-frame)** | $+12.56$ px | $+9.44$ px | $+11.56$ px | $+8.11$ px | $0.8245$ | $0.1755$ | $270$ |

### Physical Conclusion
The distribution of lag in T51 under asymmetric front windows ($R_{1\text{,medium}}$ and $R_{1\text{,wide}}$) is **strongly bimodal**. For 6 frames, the evidence is weakly outward ($+8$ to $+13$ px), but in 3 frames (Pairs 48, 49, and 52), the asymmetric window captures a strong inward feature ($-24$ to $-34$ px). 
This demonstrates that T51 does not exhibit an absolute inversion across all observations, but rather an **intermittent breakdown of outward coherence**, causing the mean to collapse while the median remains positive. In contrast, T40 maintains positive lag in $100\%$ of observations under all windows with zero bimodal splitting.

---

## 3. Pair Index and Coordinate Convention Reconciliation

To prevent future indexing discrepancies:

1. **Primary Join Key**: Actual UTC timestamps (`start_time` and `end_time`) from `01_rd_manifest.csv` serve as the immutable primary join key.
2. **Index Mapping**:
   - `frame_idx`: 0-based Python array index ($0 \le \text{frame\_idx} \le 62$).
   - `pair_index`: 1-based chronological index ($1 \le \text{pair\_index} \le 63$).
   - Relation: $\text{pair\_index} = \text{frame\_idx} + 1$.
3. **Confirmed Observation Timestamps for Primary Cases**:
   - **T40**: 7 observations, Pairs 33–39 (2010-12-12T05:24:24 to 2010-12-12T08:24:24 UTC).
   - **T41**: 16 observations, Pairs 33–48 (2010-12-12T05:24:24 to 2010-12-12T12:54:24 UTC).
   - **T45**: 14 observations, Pairs 38–51 (2010-12-12T07:54:24 to 2010-12-12T14:24:24 UTC).
   - **T49**: 7 observations, Pairs 41–47 (2010-12-12T09:24:24 to 2010-12-12T12:24:24 UTC).
   - **T51**: 9 observations, Pairs 43–47 and 49–52 (2010-12-12T10:24:24 to 2010-12-12T14:54:24 UTC, missing Pair 48).

---

## 4. Population Grouping and Cohort Definitions

To eliminate ambiguity between inclusive and mutually exclusive cohorts:

### Inclusive Cohorts
- **All Initiated Tracks ($N=75$)**: Every candidate track created by the RET-V2 tracker ($225$ total active observations).
- **Confirmed Tracks ($N=48$)**: Tracks achieving `hits >= 2`.
- **Standard Gate Admitted ($N=22$)**: Tracks passing the standard size gate ($\ge 5$ patches, $\ge 2$ pairs).
- **Strict Gate Admitted ($N=3$)**: Tracks passing the strict size gate ($\ge 10$ patches, $\ge 3$ pairs, consecutive). Note: Strict-admitted tracks are an inclusive subset of Standard-admitted tracks ($3 \subset 22$).

### Mutually Exclusive Partition ($3 + 19 + 26 + 27 = 75$)
1. **Strict-Admitted CME ($N=3$)**: FAM_T40, FAM_T41, FAM_T51.
2. **Standard-Only Admitted ($N=19$)**: Admitted by standard gate but rejected by strict gate.
3. **Confirmed Non-Admitted ($N=26$)**: Confirmed (`hits >= 2`), but rejected by size gates.
4. **Unconfirmed Tentative ($N=27$)**: Unconfirmed single-frame tracks (`hits == 1`).

> [!IMPORTANT]
> Gate-admitted families represent algorithmic downstream selections under specific geometric thresholds, **not ground-truth physical verification**. In the S4 evaluation, all cohorts are treated as test cohorts rather than verified ground truth.
