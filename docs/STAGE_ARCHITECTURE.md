# E12 stage architecture

The `run` CLI resolves configuration and invokes the unified runner under
`cme_pipeline/orchestration/`. The runner orders stages and resolves
completed parents using the contracts and lineage utilities under
`cme_pipeline/core/`. Stage adapters load registered inputs, invoke the
scientific implementation, and register the resulting artifacts.

| Stage package | Input and scientific operation | Primary result |
| --- | --- | --- |
| `preprocessing` | Audited or acquired FITS, calibration, cadence and North-up running differences | RD arrays, masks, WCS and manifest |
| `detection` | RD, valid pixels and observation status; detection and spatial QC | Patch activations, labels, scores and QC |
| `tracking` | QC-filtered detections and geometry; score_weighted allocation | Track state tables and ownership masks |
| `association` | Track states and ownership; Identity family association | Family membership and decisions |
| `filtering` | Families, tracks and geometry; Birth, Size and Persistence Filters | Admitted families and qualified pairs |
| `recovery` | Admitted support and RD; Identity or optimized ownership-based recovery | Recovered family patch support |
| `segmentation` | Recovered support, RD and valid pixels; island-first segmentation | Family and union pixel masks, observation linkage |
| `catalog` | Segmentation, pair timing and geometry; event and kinematic measurements | Event, frame and kinematics tables |
| `validation` | Saved catalog outputs and external references; coverage and agreement scoring | Match, coverage and evaluation tables |

The Diagnostics package renders persisted data. Catalog acquisition,
parsing and evaluation implementations live under Stage 09. The
`scripts/` entry points provide standalone catalog tools and the annual
evaluation workflow.

See [run artifacts](E12_RUN_ARTIFACTS.md) for contracts, lineage and
verification. The original implementation and migration notes remain
available at `1589fc3:docs/STAGE_ARCHITECTURE.md`.
