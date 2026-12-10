# Quick Start

## Install

Use Python 3.12 on Linux or WSL. Run the commands from the repository root.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

The checkout provides `Calibration/cor2A_mask.fts`. Automatic acquisition
requires access to the NASA Science and Beacon archives and sufficient space
for the raw cache and run outputs.

## Plan and run Identity

```bash
python -m cme_pipeline plan --config configs/default.yaml
python -m cme_pipeline run --config configs/default.yaml --run-name e12_identity
```

The default evaluates 2010-12-12 UTC with two warmup days. It acquires or
reuses FITS under `data/raw/cor2/{science,beacon}/YYYYMMDD/` and runs through
Validation. Use a fresh run name every time. Add `--until catalog` to stop
after Catalog, or another canonical stage to stop earlier.

Copy a canonical YAML to a local file before customization. Set the inclusive
UTC dates as quoted YYYYMMDD strings in `experiment.start_date` and
`experiment.end_date`. To use a local archive, set `experiment.source: local`
and replace `input.raw_root` with `input.raw_dir`, supplying the Science and
Beacon layout and the required warmup days. To replay original audited E12
inputs, use the paired `input.e12_archive_csv` and `input.e12_phase_csv`
settings described in [E12 configuration](docs/E12_CONFIGURATION.md).

## Run ownership-based recovery from saved Filtering

```bash
python -m cme_pipeline run --config configs/recovery.yaml \
    --input-run runs/e12_identity --input-stage filtering \
    --until catalog --run-name e12_recovery_catalog
```

The parent run must contain completed Filtering. For a custom date interval,
use matching Identity and ownership-based configurations. Keep the parent run available
for lineage resolution and visualization.

## Inspect outputs and visualize

The unified `runs/<name>/` layout contains `run_manifest.json`,
`config_snapshot.json`, the run summary and completed stage directories
from `01_preprocessing` through `09_validation`. Each stage registers its
outputs in `metadata.json`. This includes RD and WCS, detection and QC
masks, ownership and tracking tables, family filtering decisions, recovered
support, segmentation and observation linkage, CME event tables, and
external validation results as applicable.

```bash
python -m cme_pipeline visualize --run-root runs/e12_identity --mode diagnostic
python -m cme_pipeline visualize --run-root runs/e12_recovery_catalog \
    --stages recovery segmentation catalog --mode diagnostic
```

Use `--output-dir` with a fresh directory for repeated rendering. To render
as part of a new run, add `--visualize diagnostic` or `--visualize all`.
Both canonical YAMLs default to visualization off.

Inspect stage completion after a run:

```bash
python - <<'PY_STATUS'
import json
from pathlib import Path

run = Path("runs/e12_identity")
manifest = json.loads((run / "run_manifest.json").read_text())
for stage, status in manifest["stages"].items():
    print(stage, status)
PY_STATUS
```

Use `COMPLETED` to identify finished stages in that run. A branched run
may inherit earlier stages from its parent. Read each completed stage's
`metadata.json` for registered output paths and lineage.

When Tracking reports zero tracks, inspect
`03_tracking/data/tracking_metadata.json`. `NO_TRACKS` means at least one
evaluation pair was eligible and no track was found.
`NO_ELIGIBLE_OBSERVATIONS` means no evaluation pair was eligible. The
2024-05-10 control with only WARMUP pairs is an example of the latter.


## Validate a saved Catalog

```bash
python -m cme_pipeline run --config configs/recovery.yaml \
    --input-run runs/e12_recovery_catalog --input-stage catalog \
    --until validation --run-name e12_recovery_validation
```

Validation acquires or reuses SEEDS, CACTus and MVCC references. Göttingen
can be supplied through the configured local CSV. Check reference coverage
before interpreting match scores. See [Stage 09](docs/EXTERNAL_CATALOG_VALIDATION.md)
for inputs and metric definitions.

Inspect the recorded reference coverage for each catalog and date:

```bash
cat runs/e12_recovery_validation/09_validation/data/tables/reference_availability.csv
```

The `status`, `acquisition`, and `reason` columns distinguish available
inputs, reuse or acquisition outcomes, and limits such as dates outside
catalog coverage.
