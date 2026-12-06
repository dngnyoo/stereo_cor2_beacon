# Quick Start

Run the canonical STEREO-A COR2 E12 pipeline from NASA FITS to candidate CME catalogs and external catalog comparisons.

## 1. Install

Requirements: Linux/WSL, Python 3.12, network access for acquisition, and sufficient storage.

```bash
git clone https://github.com/dngnyoo/stereo_cor2_beacon.git
cd stereo_cor2_beacon
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

The repository includes the COR2-A calibration mask at `Calibration/cor2A_mask.fts`. Run commands from the repository root.

## 2. Run the default experiment

```bash
python -m cme_pipeline run-standard \
    --config configs/default.yaml \
    --until catalog \
    --run-name cor2_demo
```

The default evaluation date is 2010-12-12, with two preceding warmup days. Science and Beacon files are automatically acquired and reused under `data/raw/cor2/{science,beacon}/YYYYMMDD/`. The default Recovery stage preserves the admitted observed support (Identity).

Every run name must be new. Do not repeat a completed command with the same run name; existing results are protected against overwriting.

## 3. Choose dates or local input

Copy the configuration before editing it:

```bash
cp configs/default.yaml configs/my_experiment.local.yaml
```

Set `experiment.start_date` and `experiment.end_date` to the desired inclusive UTC dates, quoted as YYYYMMDD strings. For example, these are the relevant fields of the existing configuration (keep other fields unchanged):

```yaml
experiment:
  name: my_experiment
  source: download
  start_date: '20101211'
  end_date: '20101212'
input:
  raw_root: ./data/raw/cor2
  calibration_method: secchi_idl_e12
  warmup_days: 2
```

For an existing local dual archive, change source to `local` and replace `input.raw_root` with `input.raw_dir`, pointing to the directory containing science/ and beacon/ subdirectories. Include the warmup dates in the local archive. Do not combine automatic input with the original audited E12 CSV replay settings.

Inspect the execution plan before starting:

```bash
python -m cme_pipeline plan \
    --config configs/my_experiment.local.yaml --until catalog
```

## 4. Render saved results

```bash
python -m cme_pipeline visualize \
    --run-root runs/cor2_demo --mode diagnostic
```

For all evaluation frames of selected stages:

```bash
python -m cme_pipeline visualize \
    --run-root runs/cor2_demo \
    --stages tracking recovery segmentation \
    --mode all \
    --output-dir runs/cor2_demo/visualizations_all
```

Use a new output directory for repeated rendering. To request automatic rendering during a new run, add `--visualize diagnostic` or configure `visualization.default` and stage-level `visualization.mode`. The CLI mode overrides stage and global settings. The default is off. Rendering runs after scientific execution in the standard CLI. A visualization failure is recorded separately and returns exit code 2; completed science products remain available. The detection display can reconstruct a diagnostic score map from saved RD; it does not replace detection outputs.

## 5. Compare R1 using the same upstream science

After the default full run in step 2, reuse its Gates child run:

```bash
python -m cme_pipeline run-standard \
    --config configs/recovery_r1.yaml \
    --input-run runs/cor2_demo/stage_runs/03_05_tracking_association_gates \
    --until recovery --run-name cor2_r1_recovery

python -m cme_pipeline run-standard \
    --config configs/recovery_r1.yaml \
    --input-run runs/cor2_r1_recovery \
    --until segmentation --run-name cor2_r1_segmentation

python -m cme_pipeline run-standard \
    --config configs/recovery_r1.yaml \
    --input-run runs/cor2_r1_segmentation \
    --until catalog --run-name cor2_r1_catalog
```

These examples assume the unchanged default evaluation date. If you changed the evaluation period, prepare a matching R1 config before reuse.

```bash
python -m cme_pipeline visualize \
    --run-root runs/cor2_r1_catalog \
    --stages recovery segmentation catalog --mode diagnostic
```

This is explicit parent reuse, not automatic resume. Preserve all parent runs.

## 6. Validate against external catalogs

Reuse the completed default Catalog child:

```bash
python -m cme_pipeline run-standard \
    --config configs/default.yaml \
    --input-run runs/cor2_demo/stage_runs/08_catalog \
    --until validation --run-name cor2_validation

python -m cme_pipeline visualize \
    --run-root runs/cor2_validation \
    --stages validation --mode all
```

The validation stage acquires or reuses SEEDS, CACTus and MVCC references. Göttingen is optional via the configured local CSV. Unavailable references are distinguished from scored disagreement; check reference coverage before interpreting metrics.

## 7. Locate results

```text
runs/cor2_demo/
├── full_run_summary.json
├── stage_runs/
│   ├── 01_02_preprocessing_detection/
│   ├── 03_05_tracking_association_gates/
│   ├── 06_recovery/
│   ├── 07_segmentation/
│   └── 08_catalog/
└── visualizations/                 # if rendered
```

A full run through validation additionally contains 09_validation. Intermediate and explicit-parent runs may have a different layout. Read the run summary and each stage's metadata.json to find registered artifact paths. Configuration snapshots, source revisions, parent references and registered output hashes are retained.

Stage 07 also automatically writes `observation_linkage/` under its data directory, connecting every mask frame to the saved RD, both original FITS observations, primary headers and target WCS. For an existing completed standard run, export the linkage without recomputing science:

```bash
python -m cme_pipeline export-mask-linkage \
    --run-root runs/cor2_demo \
    --output-dir runs/cor2_demo_linkage
```

See [mask observation linkage](docs/E12_MASK_LINKAGE.md) for the schema, path conventions and modeling example. Segmentation visualization includes original RD, family masks and RD overlay panels.

## 8. Troubleshooting

- Existing run or visualization directory: choose a fresh name or output directory; do not delete scientific results merely to regenerate plots.
- Missing local inputs: check both archive trees and the warmup interval.
- Reference acquisition problems: inspect reference availability and acquisition status; do not treat missing coverage as zero agreement.
- Visualization failures: inspect visualizations/render_report.json, then render the affected stage into a new directory.
- Keep parent paths stable; saved runs are not yet guaranteed portable across machines.

See [README.md](README.md) for the scientific scope and limitations. The original C0/E1 workflow is documented separately in [the historical quick start](docs/LEGACY_C0_E1_QUICK_START.md).

Further reading: [E12 configuration guide](docs/E12_CONFIGURATION.md), [run artifacts and reuse](docs/E12_RUN_ARTIFACTS.md), and [documentation index](docs/README.md).
