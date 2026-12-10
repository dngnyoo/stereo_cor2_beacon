# E12 data preparation

The canonical workflow evaluates an inclusive UTC date interval and reads up
to two additional warmup days by default. Run from the repository root and
use a copy of the canonical configuration for date or input changes.

## Input modes

| Input mode | Settings |
| --- | --- |
| Download and cache | `experiment.source: download` and `input.raw_root` |
| Existing local archive | `experiment.source: local` and `input.raw_dir` |
| Audited E12 manifest | `input.e12_archive_csv` and `input.e12_phase_csv` |

The automatic modes expect `science/YYYYMMDD/` and `beacon/YYYYMMDD/` in
the raw archive. The E12 selector audits eligible COR2-A d7 observations,
applies source and cadence rules, and records accepted and rejected inputs.
Use the audited mode with the original E12 CSVs when their exact observation
selection and cadence phases are required. Choose one input mode per run.

Preprocessing applies the E12 calibration and writes the WCS-aligned
running difference in DN/s, validity masks, and a pair manifest. It uses the
verified `Calibration/cor2A_mask.fts` by default. Retain raw FITS, calibration,
the configuration snapshot, and the registered acquisition artifacts together
for later verification.

See [Quick Start](QUICK_START.md) for runnable commands and
[asset layout](docs/ASSET_LAYOUT.md) for the tracked 2024 fixtures and shared
worktree dependencies.

## Historical data preparation

The pre-E12 preparation report and earlier C0/E1 commands are archived at
`1589fc3:DATA_PREPARATION.md`. Historical old-mask outputs have their own
calibration provenance. Reproduction requires the original inputs and a
compatible historical revision. See [frozen references](validation/frozen/README.md).
