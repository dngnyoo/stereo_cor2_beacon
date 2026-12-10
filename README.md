# STEREO-A COR2 E12 CME pipeline

E12 processes calibrated STEREO-A COR2 observations into candidate coronal mass
ejection (CME) masks, event catalogs, and comparisons with external catalogs.
The canonical detector is `detection` and the tracker is score_weighted. The default
configuration uses Identity recovery. The optional ownership-based configuration extends
admitted support with optimized A5b ownership recovery.

Start with the [Quick Start](QUICK_START.md) for installation, NASA FITS
acquisition, local inputs, execution, visualization, and validation.

| Configuration | Recovery |
| --- | --- |
| `configs/default.yaml` | Identity |
| `configs/recovery.yaml` | Optimized ownership-based recovery |

## Repository layout

| Location | Responsibility |
| --- | --- |
| `cme_pipeline/stages/` | Preprocessing, Detection, Tracking, Association, Filtering, Recovery, Segmentation, Catalog, Validation |
| `cme_pipeline/orchestration/` | Stage order, parent selection, configuration binding, stage execution and registration |
| `cme_pipeline/core/` | Configuration, stage contracts, run layout and lineage |
| `cme_pipeline/diagnostics/` | Rendering and inspection of saved products |
| `cme_pipeline/utils/` | Shared geometry and utilities |
| `scripts/` | Annual evaluation, research tools, and external catalog CLI entry points |

Runs register scientific artifacts, content hashes and parent lineage. See
[run artifacts](docs/E12_RUN_ARTIFACTS.md), [external validation](docs/EXTERNAL_CATALOG_VALIDATION.md),
and [frozen references](validation/frozen/README.md).

## Regression

```bash
python -m pip install -r requirements-dev.txt
python -m compileall -q cme_pipeline scripts
python -m pip check
python -m pytest -q -rs --tb=short
```

Historical replay tests require original reference inputs. The
[release verification report](docs/E12_RELEASE_VERIFICATION.md) records the
2010-12-12 benchmark and the scope of the release comparisons.

See the [algorithm naming migration guide](docs/ALGORITHM_NAMING_MIGRATION.md) for historical method aliases and lineage compatibility.
