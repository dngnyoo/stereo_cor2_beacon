# RET D7 preservation manifest

- Parent source revision `fdebb6719693cdcd7d5ebabe8d4c53ff3cfac46a` on `experiment/ret`. This manifest, its SHA-256 inventory, and the experimental sources are stored together in the preservation commit.
- Protected main dependency `a56e40cf1257cc1b9405b6afaa928c0196bd449f`, read-only. Python `/home/aababc/stereo_cor2_clean/.venv/bin/python`.
- Canonical completed run `experiments/ret_tracking/results/ret_d7_motion_aware_gaussian_fitting/v03/`. Runtime 53.32 seconds and peak RSS 486.90 MiB. Failed v01 and intermediate v02 remain local.
- Inputs include D2-I positive projection, mask, primary I1 ownership, D6-B angular sums, D6-H height models, D2-J sparse q archives, ST0 calibration and the original saved RD/QC/detected patches. D7 uses 2010 through Pair 44 with warm-up and local windows in the two 2024 sequences.
- Parameters include absolute heights 10/30, T0 independent fit, T1 previous-state initialization, T2 angular continuity weights 0.1/1, T3 cell-wise outward motion diagnostics only, and the causal two-observation proxy. T1 and T2(0.1) remain research configurations.
- SHA-256 and byte sizes of research sources and local archived inputs/outputs are in `RET_D7_CHECKPOINT_SHA256.csv`. Source entries reflect the preservation contents, and generated archive entries remain local. The manifest and checksum file do not hash themselves.

```bash
cd /home/aababc/stereo_cor2_ret
export PYTHONPATH=/home/aababc/stereo_cor2_clean:/home/aababc/stereo_cor2_ret
export OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 MPLCONFIGDIR=/tmp/e1-mpl
p=/home/aababc/stereo_cor2_clean/.venv/bin/python
"$p" experiments/ret_tracking/run_d7_motion_aware_gaussian.py --run-id repro01
env -u PYTHONPATH "$p" -m pytest -q -p no:cacheprovider \
  tests/test_d7_sequential_gaussian.py tests/test_d6h_height_gaussian.py \
  tests/test_d6_angular_tracker.py tests/test_d5_angular_profile_fitting.py
```
