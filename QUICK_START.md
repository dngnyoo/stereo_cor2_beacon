# Quick Start

Run the STEREO-A COR2 pipeline from raw FITS to CME segmentation and catalog products.

## 1. Install

Requires Linux/WSL and Python 3.12.

```bash
git clone --depth 1 --single-branch https://github.com/dngnyoo/stereo_cor2_beacon.git
cd stereo_cor2_beacon

python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

A shallow clone avoids downloading historical sample FITS retained in Git history.

## 2. Set Dates

Copy `configs/default.yaml` to a local configuration and edit the inclusive UTC dates:

```bash
cp configs/default.yaml configs/custom.yaml
```

```yaml
experiment:
  start_date: '20101212'
  end_date: '20101212'
```

Keep the other settings unchanged. Required FITS files are automatically downloaded and cached (including two warmup days).

## 3. Run

Full pipeline:

```bash
python -m cme_pipeline run \
    --config configs/custom.yaml \
    --run-name cor2_demo
```

Or stop at segmentation:

```bash
python -m cme_pipeline run \
    --config configs/custom.yaml \
    --until segmentation \
    --run-name cor2_demo_seg
```

Use a copy of `configs/recovery.yaml` with matching dates to enable ownership-based patch recovery. Use a fresh run name for each execution.

## 4. Visualize

```bash
python -m cme_pipeline visualize \
    --run-root runs/cor2_demo_seg \
    --stages segmentation \
    --mode all
```

- `diagnostic`: representative frames
- `all`: all evaluation frames

Add `--visualize all` to the run command to generate visualizations during execution.

## 5. Results

Run outputs are saved under `runs/<run-name>/`.

| Output | Directory |
|---|---|
| Raw FITS (shared cache) | `data/raw/cor2/` (repository-relative) |
| Running differences | `01_preprocessing/` |
| Segmentation masks | `07_segmentation/` |
| Raw–RD–mask linkage | `07_segmentation/data/observation_linkage/` |
| CME catalog | `08_catalog/` |
| External validation | `09_validation/` |

Check `run_manifest.json` for execution status and each stage's `metadata.json` for output paths. Preserve referenced FITS and relative paths when sharing linkage files. Check observation and reference availability before interpreting empty results.

## Further Documentation

- [Configuration](docs/E12_CONFIGURATION.md)
- [Pipeline Architecture](docs/STAGE_ARCHITECTURE.md)
- [Output Files and Stage Reuse](docs/E12_RUN_ARTIFACTS.md)
- [Mask–Observation Linkage](docs/E12_MASK_LINKAGE.md)
- [External Catalog Validation](docs/EXTERNAL_CATALOG_VALIDATION.md)
