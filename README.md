# STEREO-A COR2 CME Detection, Tracking and Segmentation

A reproducible nine-stage research pipeline for automated detection and tracking of coronal mass ejection (CME) candidates in STEREO-A COR2 running-difference images. The canonical E12 workflow integrates Science and Beacon observations, produces family-resolved segmentation masks and candidate event catalogs, and compares them with external CME catalogs.

## Quick start

Requirements: Linux or WSL, Python 3.12, sufficient disk space for raw FITS and derived arrays, and network access for automatic acquisition.

```bash
git clone https://github.com/dngnyoo/stereo_cor2_beacon.git
cd stereo_cor2_beacon
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt

python -m cme_pipeline run-standard \
    --config configs/default.yaml \
    --until catalog \
    --run-name cor2_demo
```

The default configuration evaluates 2010-12-12, acquiring the preceding two warmup days as well. Edit `experiment.start_date` and `experiment.end_date` (inclusive UTC dates in YYYYMMDD format) to change the evaluation period. Downloads are shared between runs in `data/raw/cor2/{science,beacon}/YYYYMMDD/`. Each run requires a new name and writes to `runs/<run-name>/`.

## Canonical configurations

| Configuration | Recovery method |
| --- | --- |
| [configs/default.yaml](configs/default.yaml) | Identity: preserve admitted observed support |
| [configs/recovery_r1.yaml](configs/recovery_r1.yaml) | Optimized R1: ownership-aware signed dynamic-PA recovery |

The remaining scientific settings are shared. Recovery is optional; neither configuration should be interpreted as universally superior.

## Pipeline

| Stage | Canonical method |
| --- | --- |
| 01 Preprocessing | Dual Science/Beacon archive selection; E12 SECCHI/IDL-derived calibration; north-up 30-minute running differences |
| 02 Detection | D4, Gaussian denoising, absolute standardized patch scores, causal T24 threshold, P16 spatial QC |
| 03 Tracking | A5b-NR2 normalized ownership-aware tracking |
| 04 Association | Identity track-to-family assignment |
| 05 Gates | Birth radius and consecutive size-qualified persistence |
| 06 Recovery | Identity or optimized R1 |
| 07 Segmentation | Island-first pixel segmentation |
| 08 Catalog | Event and frame kinematics |
| 09 Validation | External catalog agreement: SEEDS, CACTus, MVCC; optional local Göttingen reference |

Science is preferred when a valid matched observation is available; Beacon is the fallback. Cadence phase is selected separately for each UTC day using the available daily observations. Adjacent pairs must satisfy the cadence tolerance; missing observations are not bridged. The E12 path excludes unsupported 1024-by-1024 observations from pairing without creating replacement pairs.

Daily phase selection uses full-day information, so this workflow is not a certified real-time detector even though its detection threshold is causal.

## Run, reuse and visualize

Stop after any supported stage using `--until`. For a complete run including external comparison:

```bash
python -m cme_pipeline run-standard \
    --config configs/default.yaml \
    --until validation \
    --run-name cor2_validated
```

External references are acquired and cached when supported; missing reference coverage is recorded separately from measured disagreement. Göttingen uses an optional local CSV configured in the YAML.

Render figures from saved results without rerunning the scientific stages:

```bash
python -m cme_pipeline visualize \
    --run-root runs/cor2_demo \
    --mode diagnostic
```

Use `--stages` to select specific stages and `--output-dir` for a fresh destination. Automatic rendering can also be requested with `run-standard --visualize diagnostic`. Modes are `off`, `diagnostic` (representative frames and summaries), and `all` (all evaluation frames for frame-oriented plots; expanded summaries for validation). Stage-specific configuration overrides the global default; an explicit CLI mode overrides both. Visualization failures are reported separately from completed science outputs.

Reuse a completed Gates run to test R1 without repeating preprocessing, detection or tracking:

```bash
python -m cme_pipeline run-standard \
    --config configs/recovery_r1.yaml \
    --input-run runs/cor2_demo/stage_runs/03_05_tracking_association_gates \
    --until recovery \
    --run-name cor2_r1_recovery
```

Continue explicitly from that Recovery run to Segmentation, then from Segmentation to Catalog. The evaluation period and compatible upstream science settings must match. This is explicit parent reuse, not an automatic resume of an interrupted run.

Inspect the available configuration and command options:

```bash
python -m cme_pipeline plan --config configs/default.yaml --until catalog
python -m cme_pipeline run-standard --help
python -m cme_pipeline visualize --help
```

## Outputs and provenance

Full period runs contain child runs under `stage_runs/`, a `full_run_summary.json`, and optional `visualizations/`. Each child records its configuration snapshot, source revision, stage status, input provenance and SHA-256 hashes of registered outputs. The per-stage `metadata.json` identifies the authoritative artifact paths. Explicit parent branches retain references to their input runs; do not move or delete those parents independently.

The scientific outputs include north-up RD arrays, detection states, track ownership, family membership, gate decisions, recovered patch masks, family-resolved pixel masks, union pixel masks, event and frame catalogs, and external agreement tables. Period family masks use versioned sparse-frame storage; the union masks and family masks have different meanings because families can overlap.

## Verification and limitations

The integration workflow has been exercised on 2010-12-12 using actual automatic NASA acquisition, both recovery configurations, explicit parent reuse, and external catalog validation. The E12 input selection was also checked against the original 2011 audited observation and daily-phase tables.

- The 2010-12-12 experiment with two warmup days reproduced the original 97 RD pair timestamps exactly (SHA-256 of the ordered timestamp pairs: `e58a31ebea4f702e640a3ea16738452fd9bef99fb3d21deba28b158f212a37e7`).
- Saved-run diagnostic and full-frame visualization were exercised on Identity and R1 branches; all 33 evaluation frames were rendered in the six frame-oriented stages of the Identity run.
- A two-day test rendered all 64 evaluation RD frames and verified stage-specific visualization settings.
- The external validation test produced 14 registered scientific artifacts and 24 visualization figures. Registered artifacts passed post-render integrity checks.

These checks do not establish cross-machine bitwise equivalence of every scientific output or certify all dates. A fresh-install release regression is a separate check.

The packaged COR2-A calibration mask is `Calibration/cor2A_mask.fts`. The E12 calibration is an IDL-derived implementation, not a claim of full SECCHI_PREP equivalence.

Admitted families are candidate CME structures, not independently confirmed physical eruptions. Reported angular extents, leading-front measurements and plane-of-sky speeds are exploratory. Catalog agreement is not pixel-level ground truth. CACTus liftoff-window comparison, angular and sector-region IoU, profile metrics, and time–PA event agreement are distinct measures. The report-union absence policy is a proxy, and unavailable coverage must not be counted as confirmed absence.

Large-period runs and all-frame rendering can consume substantial disk space and memory. Absolute source and parent paths limit relocation of saved runs. Historical research algorithms remain available through their original workflows but are not part of the canonical E12 configuration.

## Documentation

- [Documentation index](docs/README.md)
- [Quick start](QUICK_START.md)
- [E12 configuration guide](docs/E12_CONFIGURATION.md)
- [E12 run artifacts and reuse](docs/E12_RUN_ARTIFACTS.md)
- [Historical tracking architecture](cme_pipeline/TRACKING_ARCHITECTURE.md)
- [Historical C0/E1 README](docs/LEGACY_C0_E1_README.md)
- [Integrated legacy C0/E1 pipeline](docs/INTEGRATED_C0_E1_PIPELINE.md)

The public CLI uses the canonical nine-stage workflow. Historical research commands are available in the repository's earlier Git revisions.
