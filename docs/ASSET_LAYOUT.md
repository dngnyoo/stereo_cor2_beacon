# Calibration and frozen reference assets

- `Calibration/*.fts`: official instrument calibration FITS and masks.
- `Calibration/backgrounds/monthly_min/a/YYYYMM/`: monthly CMAD background images for legacy preprocessing.
- `validation/frozen/20101212/`: historical frozen regression reference inputs; not current COR2-A general-date outputs.
- `data/raw/cor2/`: shared raw observational FITS.
- `runs/`: generated experiments.

**Important:** Currently tracked monthly background FITS are **zero-byte placeholders**. Restore genuine FITS before using CMAD background correction. Preprocessing filters placeholders and otherwise proceeds *without* background subtraction; do not treat those results as CMAD-corrected.

Legacy preprocessing functions accept the background **base** directory `Calibration/backgrounds`, then select `monthly_min/{a,b}/YYYYMM/` beneath it.

## Shared worktree dependencies

The checkpoint tracks 385 FITS files under `DATA/` (1,105.48 MiB) and
20 calibration files under `Calibration/` (72.98 MiB). The local Catalog,
Integration, and Validation worktrees link to both directories in this
checkout. The 2024-05-10 FITS inventory covers the historic Science and
Science sequence layouts. The E12 download workflow uses `data/raw/cor2/`.
Production calibration and regression tests resolve `Calibration/cor2A_mask.fts`;
the background directory is also covered by the asset layout regression.
The historical checkpoint and release tags retain these assets. Current main no longer tracks `DATA/`; keep existing local copies and symlink targets intact before updating older checkouts. New observations use `data/raw/cor2/`. Calibration and frozen reference assets remain tracked. Use a shallow clone for lightweight installation.
