# E12 final repository audit

The refactor checkpoint is `c408a0b`. The separate zero-track bug fix is
`d5dff7a`.

## Tracked directories

```text
.
├── Calibration/
├── DATA/
├── cme_pipeline/
│   ├── core/
│   ├── diagnostics/
│   ├── orchestration/
│   ├── stages/
│   │   ├── preprocessing/
│   │   ├── detection/
│   │   ├── tracking/
│   │   ├── association/
│   │   ├── gates/
│   │   ├── recovery/
│   │   ├── segmentation/
│   │   ├── catalog/
│   │   └── validation/
│   └── utils/
├── configs/
├── data/
├── docs/
├── scripts/
├── tests/
└── validation/
    └── frozen/
```

The checkout also contains local caches and results under `data/` and
`runs/`, the virtual environment, and the user's untracked `logs/` and
`cme_pipeline/ablation_comparison.py`.

## Compatibility modules

All 25 module aliases imported successfully and resolved to the implementation
module. The list below uses module names without their `.py` suffix.

| Existing path | Modules | Retention reason |
| --- | --- | --- |
| `cme_pipeline/` | `p16_qc_tracking_input`, `p16_spatial_diagnostics`, `standard_plan` | Historical P16 tools and plan module entry point |
| `scripts/` | `fetch_cactus_monthly`, `fetch_mvcc`, `fetch_seeds_details`, `fetch_seeds_monthly`, `parse_cactus_monthly`, `parse_mvcc`, `parse_seeds_details`, `parse_seeds_monthly` | Standalone catalog acquisition and parsing commands |
| `scripts/` | `catalog_subset_validation`, `inter_catalog_agreement`, `inter_catalog_front_profile`, `inter_catalog_global_frames`, `inter_catalog_global_masks`, `inter_catalog_ours`, `inter_catalog_spatial_agreement`, `standard_period_validation`, `validate_cactus`, `validate_mvcc`, `validate_seeds` | Historical catalog evaluation imports and standalone commands where provided |
| `scripts/` | `visualize_cactus_overlay`, `visualize_mvcc_overlay`, `visualize_seeds_overlay` | Standalone rendering commands and historical imports |

## CLI and dependency checks

Both canonical `plan` examples passed. Executed `run` for Identity,
Gates-to-R1 branching and Catalog-to-Validation branching. The documented
saved-run visualization flow produced 7 Recovery, 7 Segmentation and
1 Catalog figure. The official command help, mask-linkage help and annual
driver help also passed. The annual evaluation was outside this replay.

An AST import inventory over tracked Python source found no direct imports
of Numba, psutil, scikit-image, SunPy or OpenCV. They are candidates for a
separate dependency cleanup and were retained in this audit. urllib3 also
has no direct source import but is a transitive dependency of Requests.
The dependency manifest was preserved.

## Verification

- `pytest -q -rs --tb=short` reported 392 passed, 3 historical skips,
  10 warnings and 12 subtests passed in 18.20 seconds.
- `pip check`, `compileall` and `git diff --check` passed.
- Protected file hashes matched the pre-refactor inventory, including
  canonical YAMLs, Calibration, DATA, frozen references and tracked catalog
  data. Existing local research files matched the saved path, size and
  modification-time inventory. No research branch ref was updated.
- The 2024 control completed through Validation for Identity and R1.
  It has 42 WARMUP pairs and zero eligible evaluation pairs, so Tracking
  and Validation report `NO_ELIGIBLE_OBSERVATIONS`. The union masks
  have shape `(42, 256, 256)` and sum to zero. The empty event tables and
  all registered CSVs parsed successfully. SEEDS and CACTus were available,
  MVCC was outside coverage, and SEEDS–CACTus scored three event matches.
- At eligible anchors, a genuine zero-track result uses the standard
  observed-empty scoring policy. The new test verifies that an available
  reference event is scored against empty pipeline output. Unavailable
  input, inconsistent saved artifacts and actual computation failures
  retain their existing failure or coverage handling.
- The independent 2010-12-12 Identity and R1 reruns matched the checkpoint
  for 14 NPY arrays, 4 NPZ files and 53 CSV tables. Array comparison included
  shape, dtype and values. Table comparison normalized equivalent run
  paths. The 97 RD pairs, 22 tracks, 11 admitted families, 22,715 Identity
  pixels and 51,175 R1 pixels reproduced. The 13 Validation CSVs were
  rechecked after finalizing the empty Validation schemas.

## F13 naming and dependency verification

The comparison baseline is `d12a639`. The name migration adds
`cme_pipeline/stages/filtering/`; `cme_pipeline/stages/gates/` contains
historical import aliases. The [migration guide](ALGORITHM_NAMING_MIGRATION.md)
supersedes the method names and Stage 05 paths in the earlier inventory.

A new Python 3.12 environment was installed from `requirements-dev.txt`
after removing Numba, psutil, scikit-image, SunPy, OpenCV and the direct
urllib3 requirement. Tracked imports, dynamic import sites, CLI and research
scripts were checked. Requests installs urllib3 transitively. The existing
environment's dependencies were preserved.

- The two canonical plans and the legacy `--until gates` alias passed.
  The effective canonical YAML settings matched the checkpoint after
  translating names. The new CLI and saved run metadata use `filtering`
  and `05_filtering/`.
- The 2010-12-12 Identity runs through Validation and ownership-based
  runs through Catalog matched the checkpoint for 14 NPY arrays,
  4 NPZ files and 53 CSV tables. Array comparison checked shape, dtype and
  values. Table comparison normalized equivalent root and stage paths.
  The benchmark reproduced 97 RD pairs, 22 tracks, 11 admitted families,
  22,715 Identity pixels and 51,175 ownership-based pixels.
- Legacy YAMLs also completed. A saved F12 `05_gates/` run was reused
  through the legacy alias, and a new `05_filtering/` run was reused
  through both CLI stage spellings. The historical and canonical reference
  selections produced identical recovery and segmentation union arrays.
  The optimized implementation produced the same two arrays on this input.
  Reference selection is recorded in the effective configuration.
- The 2024 control continued to report `NO_ELIGIBLE_OBSERVATIONS` with
  zero eligible pairs and completed Validation. The synthetic regression
  with an eligible frame and zero tracks verified `NO_TRACKS` independently.
- Saved-run rendering produced 7 Filtering, 7 Recovery and 1 Catalog
  figure. External catalog validation completed in the new environment.
- Full pytest in the new environment reported 403 passed, 3 historical
  skips, 10 warnings and 12 subtests passed. `pip check`, `compileall`
  and `git diff --check` passed. Protected asset hashes and local research
  file inventories matched; the Main, RET and Seed refs stayed unchanged.

## F14-A2 interface cleanup verification

The v2.0.0 candidate removes 15 unused Stage aliases and the historical
`cme_pipeline.stages.gates` package initializer. The external catalog
commands and supported research entry points remain. See the
[migration guide](ALGORITHM_NAMING_MIGRATION.md) for all 14 retired CLI
subcommands and their current workflows.

The 2010-12-12 canonical Identity run completed through Validation and
the ownership-based branch completed through Catalog. Against `9304380`,
14 NPY arrays, 4 NPZ artifacts and 53 CSV tables matched exactly after
normalizing equivalent run paths in the CSVs. Reuse also completed from
both a historical `05_gates` parent and a Recovery parent with the
`apply_after_gates` suffix. Newly written Recovery metadata uses
`apply_after_filtering`. Old and new YAMLs resolve the same scientific
parameters, including the implicit consecutive size-qualified persistence
criterion.

Pytest reported 404 passed, 3 historical skips, 10 warnings and
12 subtests passed. `pip check`, `compileall`, and the complete
`git diff --check` against Main passed.
