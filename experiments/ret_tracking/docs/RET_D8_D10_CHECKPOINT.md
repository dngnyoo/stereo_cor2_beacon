# RET D8–D10 preservation checkpoint

This checkpoint adds the historical source, regression tests and reports to the RET branch at parent 60441c3847c2d63893c1a6c1cbd00eb21448bfee. The checked-in source reproduces the listed experiments when used with their local input archives and main renderer dependency a56e40cf1257cc1b9405b6afaa928c0196bd449f. Historical outputs were generated before this commit from the corresponding workspace source. D8/D9 retain their original filename conventions and D10 the staged per-date entry point.

| Experiment | Local immutable run | Commands and settings |
|---|---|---|
| D8 | ret_d8_spatiotemporal_evidence_volume/v02 | [D8 report](../../../D8_REPORT.md) |
| D9 | ret_d9_spatiotemporal_ridge_tracking/v01 | [D9 report](../../../D9_REPORT.md) |
| D10 | ret_d10_motion_supported_angular_evidence/v04 | [D10 report](../../../D10_REPORT.md) |

The SHA-256 inventory uses repository-relative paths and covers 248 files under the three final run directories. Empty date-start markers are excluded. Verify from the worktree root with:

    sha256sum --quiet -c experiments/ret_tracking/docs/RET_D8_D10_ARTIFACTS.sha256

All 248 checksums were verified. CLI help was checked against the reproduction commands. The combined selected D5–D10 regression returned 16 passed. The original full experimental calculations are retained locally and were not rerun for this checkpoint. Raw data, generated arrays, figures and archives are kept in their local directories.
