# Documentation index

## Canonical E12 workflow

| Document | Purpose |
| --- | --- |
| [Repository README](../README.md) | Overview, methods, verification scope and limitations |
| [Quick Start](../QUICK_START.md) | Installation, execution, visualization and explicit parent reuse |
| [Configuration guide](E12_CONFIGURATION.md) | Canonical Identity and optimized R1 parameters |
| [Run artifacts and reuse](E12_RUN_ARTIFACTS.md) | Nine-stage contracts, output formats and provenance |
| [Mask observation linkage](E12_MASK_LINKAGE.md) | Mask, RD, FITS headers, WCS and downstream modeling |
| [Release verification](E12_RELEASE_VERIFICATION.md) | Independent installation and reproducibility evidence |

Use configs/default.yaml or configs/recovery_r1.yaml with `python -m cme_pipeline run`. The canonical period workflow is distinct from the historical frozen benchmark and run-data adapters.

## Historical research and implementation references

- Legacy C0/E1 README (archived at `1589fc3`)
- Legacy C0/E1 Quick Start (archived at `1589fc3`)
- Integrated C0/E1 pipeline (archived at `1589fc3`)
- [Legacy raw data and run layout](RUN_DATA_LAYOUT.md)
- [Legacy modular architecture](../cme_pipeline/README.md)
- [Tracking architecture](../cme_pipeline/TRACKING_ARCHITECTURE.md)
- [A5b-NR2 integration report](A5B_NR2_MAIN_INTEGRATION_REPORT.md)

Historical documents describe their original experiments, algorithms and validation conditions. Their defaults, stage ordering, paths and numeric results are not necessarily those of E12. Consult the current configuration and stage metadata for canonical runs. Research references remain preserved; this index does not certify every experimental workflow.
