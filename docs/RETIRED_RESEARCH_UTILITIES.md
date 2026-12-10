# Retired research utilities

The following standalone research drivers are preserved in Git history at commit `5f8b5a8` (before their removal from the E12 distribution).

- `scripts/monthly_baseline_audit.py`: historical d7-only daily runs, two-day warmup, three external catalogs, per-stage completion timing and process resource measurements. `scripts/run_e12_annual.py` is the supported E12 annual evaluation driver, not a numerically or operationally equivalent replacement for this historical daily timing experiment.
- `scripts/compare_a5b_post_birth_gate.py`: comparison of legacy/revised A5b ownership after the birth gate, using historical saved C3/A5b artifacts. The separate `scripts/compare_a5b_birth_regression.py` remains available and tested; it is not a replacement for the post-gate comparison.

To recover a retired source file, use `git show 5f8b5a8:scripts/<filename>.py`. Historical execution may require a compatible earlier pipeline revision and original input/output artifacts. Existing research results are not modified by this cleanup.
