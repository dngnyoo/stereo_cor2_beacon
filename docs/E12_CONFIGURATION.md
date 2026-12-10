# E12 configuration guide

Start from [default.yaml](../configs/default.yaml) (Identity) or [recovery.yaml](../configs/recovery.yaml) (optimized ownership-based recovery). Copy the file before editing. This guide describes the explicit canonical settings, not every historical method accepted by legacy runners. Omitting a method now selects the canonical E12 default (score_weighted tracking and Identity recovery). Keep method names explicit for reproducibility, especially when replaying older configurations.

## Input and execution

| Key | Canonical value | Meaning |
| --- | --- | --- |
| experiment.name | cor2_demo or cor2_demo_r1 | Experiment label; CLI --run-name selects output directory |
| experiment.source | download | Automatically acquire both archives |
| experiment.start_date / end_date | '20101212' / '20101212' | Inclusive UTC evaluation interval |
| input.raw_root | ./data/raw/cor2 | Shared download root |
| input.calibration_method | secchi_idl_e12 | E12 calibration implementation |
| input.warmup_days | 2 | Preceding acquisition days for context |
| preprocessing.method | dual_archive_rd | Science-first valid observation selection and RD |

For local input, set source to local and replace raw_root with raw_dir. The root must contain science/YYYYMMDD and beacon/YYYYMMDD trees as available. The original audited E12 replay uses input.e12_archive_csv and input.e12_phase_csv instead; those are research artifacts, not prerequisites for automatic acquisition. Do not supply an explicit phase override for automatic E12 input.

The evaluation period is not the acquisition interval. Warmup observations provide temporal context. Daily cadence selection uses the available full-day timestamps, rather than a fixed universal UTC phase. Keep two warmup days for canonical comparisons. Period catalog geometry is observation-specific; do not set catalog.rsun_px to a scalar.

## Detection

| Key (under detection) | Canonical value |
| --- | --- |
| method | d4 |
| denoiser | gaussian |
| score_mode | abs |
| gaussian_sigma | 1.0 |
| threshold_method | causal_t24 |
| t24_mad_multiplier | 3.0 |
| floor_mode | outer_p95 |
| absolute_p04_floor | 0.5 |
| qc.global_activation_threshold | 0.7 |
| qc.normalized_weighted_tile_variance_min | 1.5 |

These settings define absolute standardized patch activity, causal thresholding, a background floor and frame-level quality control. Changing them changes the scientific detection condition, not just presentation. The spatial QC threshold applies to normalized weighted tile variance.

## Tracking, Association and Filtering

| Key | Canonical value |
| --- | --- |
| tracking.method | score_weighted |
| tracking.pre_size.connectivity | 8 |
| tracking.pre_size.min_component_patches | 8 |
| tracking.parameters.max_missed_frames | 1 |
| tracking.parameters.terminate_on_qc | true |
| tracking.parameters.outward_gate_enabled | true |
| tracking.parameters.outward_gate_tolerance_px | 4.0 |
| tracking.parameters.score_weight_beta | 1.0 |
| association.method | identity |
| filtering.method | filtering |
| filtering.birth_max_radius_px | 30.0 |
| filtering.persistence.method | Omit for the sole supported criterion, consecutive size-qualified observations |
| filtering.persistence.min_detected_patches | 10 |
| filtering.persistence.min_observed_pairs | 3 |
| filtering.outward_split.enabled | false |

Pre-size filtering precedes tracking. The Filtering stage selects candidate families using birth radius and consecutive size-qualified observed pairs. Identity association preserves track-to-family identity. These are algorithmic criteria, not proof of a physical CME.

## Recovery and segmentation

Identity is the canonical no-additional-recovery control:

```yaml
recovery:
  method: identity
segmentation:
  method: island_first
catalog:
  method: event_kinematics
```

The alternative ownership-based configuration changes recovery only (apart from the experiment label):

```yaml
recovery:
  method: ownership_based
  inner_radius_px: 16.326
  radial_window_px: 13.35
  pa_margin_deg: 5.0
  gaussian_sigma: 1.0
  min_pa_width_deg: 8.0
```

Ownership-based recovery recovers support using the saved ownership and signed dynamic-PA procedure. Compare it against Identity using a common completed Filtering parent. Family masks preserve independent membership, including possible overlap. Union masks are not interchangeable with family-resolved masks.

## Validation

| Key (under validation) | Canonical value |
| --- | --- |
| method | external_catalogs |
| catalogs | SEEDS, CACTus, MVCC |
| acquisition.mode | auto |
| acquisition.reuse_existing | true |
| acquisition.cache_root | ./data/catalogs |
| global_frames.absence_policy | report-union |
| global_frames.frame_tolerance_sec | 60 |
| global_frames.rmin / rmax | 2.7 / 15 solar radii |
| global_frames.seeds_height_origin | center |
| global_frames.mvcc_height_origin | center |
| event_time_pa.tolerance_min | 120 |
| event_time_pa.max_pa_deg | 30 |
| event_time_pa.gottingen_csv | ./data/catalogs/gottingen/gottingen_best_cmes_2007_2011.csv |
| mvcc_assume_ht_rsun_deg | true |
| global_profiles.bin_degrees | [1, 2, 4, 8] |
| global_profiles.max_gap_deg | 10 |
| global_profiles.band_rsun | 0.5 |
| global_profiles.edge_height_origin | center |

Göttingen is an optional local event reference. The MVCC height-unit assumption is explicit. Preserve these policies when comparing recovery conditions. Report-union is an absence proxy; unavailable references are not confirmed absence. CACTus liftoff proxy, angular/region scores, event Dice and profile errors are distinct metrics, not pixel ground truth.

## Visualization and stopping

For example, merge these fields into the existing YAML sections:

```yaml
visualization:
  default: 'off'
preprocessing:
  method: dual_archive_rd
  visualization:
    mode: diagnostic
segmentation:
  method: island_first
  visualization:
    mode: all
```

CLI --visualize overrides stage-level mode, which overrides the global default. Diagnostic selects representative frames and summaries; all renders evaluation frames for frame-oriented plots and expanded summaries where applicable. Large-period all mode can be expensive. Render saved outputs separately with the visualize command.

Use --until to stop at a named stage. Mandatory stages cannot be disabled with enabled: false. Use a new run name for every execution.

## Controlled experiments

Keep canonical YAML files unchanged. Save modified settings as a separate config, use a unique run name, and inspect the plan:

```bash
python -m cme_pipeline plan --config configs/my_experiment.local.yaml --until catalog
```

The plan checks the configuration and describes execution; it is not a successful scientific run. Upstream settings and evaluation dates must remain compatible when reusing explicit parent runs. Historical alternative algorithms, including experimental RET and seed trackers, are outside the canonical E12 release scope; this guide does not certify arbitrary parameter combinations.

See [Quick Start](../QUICK_START.md) for actual execution and reuse commands.
