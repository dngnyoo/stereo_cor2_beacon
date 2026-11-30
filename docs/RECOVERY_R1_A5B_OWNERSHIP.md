# R1 Recovery (`signed_dynamic_pa_a5b_ownership`) — Architecture and Validation Reference

**Status**: **Approved Recovery Research Baseline** for subsequent Recovery research (`experiment/recovery`).  
**Backward Compatibility**: The canonical R0 method (`signed_dynamic_pa`) remains the default across existing baseline configurations (`configs/20101212_full.yaml`, `StandardConfig`, `PipelineConfig`).  
**Preserved Alternatives**: R2 (leading-front PA) and R3 (leading-front parallel corridor) remain experimental alternatives in [experiments/recovery_research/](file:///home/aababc/stereo_cor2_recovery/experiments/recovery_research) and are **not** promoted into production.

---

## 1. Method Identifier and Configuration

- **Method identifier**: `signed_dynamic_pa_a5b_ownership`
- **Registered Stage Class**: `A5bOwnershipPARecoveryStage` (`cme_pipeline/stages/recovery/v03_a5b_ownership_recovery.py`, registered in `cme_pipeline/stages/registry.py`)
- **Reusable Configuration**: [configs/20101212_r1_a5b_ownership.yaml](file:///home/aababc/stereo_cor2_recovery/configs/20101212_r1_a5b_ownership.yaml)

Supported `recovery:` configuration keys for `signed_dynamic_pa_a5b_ownership`:

| Parameter | Type / Default | Description |
|---|---|---|
| `method` | `"signed_dynamic_pa_a5b_ownership"` | Selects R1 A5b ownership-aware Recovery. |
| `inner_radius_px` | `float` (mandatory in standard runs, e.g. `16.326`) | Physical occulter inner radius in pixels. |
| `radial_window_px` | `float` (`13.35`) | Option B radial gate window beyond expected leading front. |
| `pa_margin_deg` | `float` (`5.0`) | Angular margin on full-mask dynamic PA corridor. |
| `gaussian_sigma` | `float` (`1.0`) | Preprocessing smoother sigma (`1.0` supported). |
| `min_pa_width_deg` | `float` (optional; falls back to A5b tracking `min_pa_width_deg = 8.0`) | Effective A5b minimum PA width denominator floor. |

---

## 2. Algorithm and Mathematical Ownership Rule

R1 preserves **all** R0 Recovery geometry and signal acceptance conditions:
- Full-mask dynamic PA corridor with `pa_margin_deg = 5.0` degrees.
- Option B radial gate `[occulter_inner_radius_px, exp_rf + radial_window_px]`.
- Local median / MAD normalization inside the sector.
- P04 absolute local Z-score 95th percentile `> T24_p04`, `frac_val >= 0.5`, and signed global Z-score block mean `> 0.0`.
- 8-connected binary propagation from original Track seeds.

R1 changes **only** ownership handling and finalized history updates:

1. **Immutable Original Ownership Protection**: Original A5b `track_ownership_masks` (`0` = unowned, `tid > 0` = original owner) are immutable. Both admitted and non-admitted original owners are protected.
2. **Pre-Propagation Foreign Exclusion**: For each eligible admitted Track `tid` in frame `f`, patches with `(orig_own > 0) & (orig_own != tid)` are excluded *before* 8-connected propagation so foreign cores cannot be recovered or act as morphological bridges. Original seeds `(orig_own == tid)` are always preserved.
3. **Simultaneous Frame-Level Proposals**: All eligible admitted Tracks construct candidate masks and provisional propagated masks independently within frame `f` (no first-come-first-served ordering).
4. **A5b Competitive Allocation**: Any unowned patch `(r, c)` claimed provisionally by 2 or more Tracks is assigned to the claimant `i` minimizing:
   $$d_i^*(p) = \frac{d_{\mathrm{circ}}(\mathrm{PA}_p, \mathrm{CPA}_i)}{\max(\Delta\mathrm{PA}_i, \Delta\mathrm{PA}_{\min})}$$
   where $\mathrm{CPA}_i$ is Track $i$'s Step-3 causal `tracked_cpa` from its prior `OBSERVED` frame (or birth `tracked_cpa` on first observation), $\Delta\mathrm{PA}_i$ is the minimal circular enclosing arc span of Track $i$'s prior `OBSERVED` original ownership mask (falling back to $\Delta\mathrm{PA}_{\min}$ on first observation), and $\Delta\mathrm{PA}_{\min}$ is the effective A5b minimum PA width (`8.0` degrees by default). Exact ties break deterministically by smaller `track_id`.
5. **Post-Allocation Connectivity Verification**: After competitive allocation, each Track retains only patches that remain 8-connected to at least one of its own original seeds; disconnected recovered fragments are removed and never reassigned.
6. **Finalized History & Shared Map**: Dynamic PA history is updated strictly from finalized verified masks. All Family masks (`rec_<family_id>`) are derived directly from the globally finalized `shared_ownership_masks` without per-family Recovery calls.

---

## 3. Input / Output Contracts and R0 vs R1 Differences

- **Backward-Compatible Stage Contracts** (`cme_pipeline/core/stage.py`):
  - `RecoveryOutput`: adds optional `recovered_track_ownership_masks: Optional[np.ndarray] = None`.
  - `SizeGateOutput`: adds optional `recovered_track_ownership_masks: Optional[np.ndarray] = None`, `recovered_track_masks: Dict[int, np.ndarray]`, and `recovery_diagnostics: Dict[str, Any]`.
- **Standard Recovery Run Artifacts** (`cme_pipeline/standard_recovery_parent.py` & `v02_apply_after_gates.py`):
  - Retains `recovered_patch_masks` (`(N,64,64)` bool), `family_recovered_patch_masks` (`rec_<fid>`), and `recovery_metrics` (`recovery_summary.json`).
  - For R1, additionally records `recovered_track_ownership` (`(N,64,64)` int32), `track_recovered_patch_masks` (`T<id>`), `recovery_contested_patches.csv`, and `recovery_track_frame_diagnostics.csv`, with stage implementation `"signed_dynamic_pa_a5b_ownership:apply_after_gates"`.
- **R0 vs R1 Behavioral Summary**:
  - R0 evaluates Tracks sequentially/independently, ignores foreign original owners (`101` violations on `2010-12-12`), permits overlapping multi-family recovery (`238` patches on `2010-12-12`), and updates dynamic PA history with unpartitioned masks.
  - R1 guarantees `0` foreign original violations, `0` duplicate final ownership, `0` inter-family overlap, and `0` disconnected newly recovered components, while preserving downstream Segmentation (`island_first`), Catalog (`event_kinematics`), and SEEDS validation contracts unchanged.

---

## 4. Validated `2010-12-12` Benchmark Results (Evaluation Frames)

Reusing frozen upstream Stages 01–05 (`/home/aababc/stereo_cor2_catalog/runs/20101212_external_e2e_001/stage_runs/05_gates`):

| Metric | R0 (`signed_dynamic_pa`) | R1 (`signed_dynamic_pa_a5b_ownership`) |
|---|---:|---:|
| Original seed patches | 2,197 | 2,197 |
| Unique final mask patches | 3,622 | 3,607 |
| Unique newly added patches | 1,425 | 1,410 |
| Foreign ownership violations | 101 | 0 |
| Duplicate final ownership | 238 | 0 |
| Inter-family overlap | 238 | 0 |
| Contested provisional patches | 238 | 28 |
| Connectivity-pruned patches | 0 | 1 |
| Total ROI area (patches across 38 obs) | 14,071 | 13,324 |
| Downstream segmented pixels | 37,675 | 37,462 |
| SEEDS matched events (post-hoc) | 4 | 4 |

Production R1 matches the validated R1 research output **bit-for-bit** across per-track final masks, final ownership maps, union masks, family masks, dynamic PA history diagnostics, downstream segmentation masks, and catalog tables.

---

## 5. Reproduction Commands and Provenance

```bash
cd ~/stereo_cor2_recovery

# Run production R1 integration & parity tests + standard pipeline tests
~/stereo_cor2_clean/.venv/bin/python -m pytest \
  tests/test_r1_ownership_recovery.py \
  tests/test_standard_recovery_parent.py \
  tests/test_standard_segmentation_parent.py \
  tests/test_standard_catalog_parent.py \
  tests/test_standard_seeds_validation_parent.py \
  tests/test_standard_full_orchestrator.py \
  tests/test_gate_recovery_separation.py \
  tests/test_standalone_recovery.py \
  experiments/recovery_research/tests/test_recovery_research.py -v

# Execute standard R1 Recovery from a completed Gates run
~/stereo_cor2_clean/.venv/bin/python -m cme_pipeline run-standard \
  --config configs/20101212_r1_a5b_ownership.yaml \
  --input-run <GATES_RUN> \
  --until recovery \
  --run-name <RUN_NAME>
```

- **Git Provenance**: Worktree `~/stereo_cor2_recovery`, branch `experiment/recovery`, branched from baseline `e1bce5f`.

---

## 6. Remaining Limitations

- **Cross-date generalization has not yet been established**: R1 has been validated quantitatively on `2010-12-12` (and synthetic unit/invariant fixtures), not yet across additional dates (e.g. `2024-05-03`, `2024-05-10`, `2024-05-31`).
- **Pixel-level segmentation accuracy has not yet been established**: External catalog validation (`SEEDS`) evaluates angular sector overlap only; pixel-level CME mask accuracy against independent pixel ground truth is not established.
- **Unchanged R0 search-sector caveats**: R1 intentionally preserves R0's full-mask dynamic PA corridor (`5 deg` margin) and Option B radial gate (`13.35 px`) without leading-front restriction or parallel corridors.
