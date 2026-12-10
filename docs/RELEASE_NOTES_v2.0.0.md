# E12 v2.0.0 release notes

Draft for the Main merge. The version is reserved for the approved release.

## Pipeline and interfaces

- The standard E12 CLI runs all nine stages and can branch from a verified
  parent. Each completed stage registers artifacts, hashes and lineage.
- Stage 05 is Filtering. New runs write `05_filtering/`; readers still
  resolve historical `05_gates/` results. The Recovery implementation
  metadata suffix is now `apply_after_filtering`.
- Default recovery is Identity. `configs/recovery.yaml` selects optimized
  `ownership_based` recovery, with the reference implementation retained
  for regression. The default Recovery output directory changes from
  `runs/cor2_demo_r1/` to `runs/cor2_demo_recovery/`.
- The standard CLI is `run`, with `run-standard` retained as an alias.
  Fourteen legacy research subcommands were retired. Old internal Stage
  import wrappers were also removed. [Migration guide](ALGORITHM_NAMING_MIGRATION.md)
  lists replacements, supported aliases and historical checkout options.
- Empty Tracking results now produce parseable artifacts through Validation.
  Eligible data with no track and unavailable evaluation observations are
  reported separately. External reference coverage is retained.

## Verification

The 2010-12-12 release benchmark reproduced 97 RD pairs, 22 tracks,
11 admitted families, 22,715 Identity pixels and 51,175 ownership-based
recovery pixels. Registered scientific arrays and catalog tables were
compared against the verified E12 outputs. The 2024-05-10 control
completed with zero eligible evaluation observations. It supplies coverage
evidence for that case. Tests separately cover eligible observations with
zero tracks. See the [repository audit](E12_FINAL_REPOSITORY_AUDIT.md).

Install from `requirements.txt` in a Python 3.12 environment. For the
regression suite install `requirements-dev.txt`. The tracked calibration,
observation fixtures and frozen scientific reference data retain their
original contents.
