# E12 algorithm naming migration

Use `configs/default.yaml` for Identity recovery and `configs/recovery.yaml`
for ownership-based recovery. The latter selects the optimized implementation.

| Stage | Historical method | Canonical method |
| --- | --- | --- |
| Preprocessing | `dual_archive_rd` | `preprocessing` |
| Detection | `d4` | `detection` |
| Tracking | `a5b` | `distance_based` |
| Tracking | `a5b_nr2` | `score_weighted` |
| Association | `identity` | `identity` |
| Filtering | `consecutive_size_qualified` | `filtering` |
| Recovery | `identity` | `identity` |
| Recovery | `signed_dynamic_pa` | `pa_based` |
| Recovery | `signed_dynamic_pa_a5b_ownership` | `ownership_based` with `implementation: reference` |
| Recovery | `signed_dynamic_pa_a5b_ownership_optimized` | `ownership_based` (optimized default) |
| Segmentation | `island_first` | `segmentation` |
| Catalog | `event_kinematics` | `catalog` |
| Validation | `external_catalogs` | `validation` |

The Stage 05 config key and CLI stage ID are `filtering`. The artifact
directory in new runs is `05_filtering/`. The Birth, Size and Persistence
Filters preserve their scientific criteria. `filtering.persistence.method`
still selects the consecutive size-qualified criterion. Tracking's outward
gate is a separate constraint and retains its existing parameter names.

Existing YAMLs and CLI stage arguments continue to accept `gates`. Use one
Stage 05 config section per YAML. The loader recognizes both the old and
the new recovery config filename. Historical method strings continue to
select the same implementation, including the two ownership variants.
New YAMLs may explicitly select the reference implementation for
regression comparisons.

Saved runs retain their original directories and registered hashes.
The readers resolve either `05_gates/` or `05_filtering/` through verified
lineage. Registered data keys and scientific table schemas remain stable.
New run metadata records canonical method names. Historical labels in
scientific diagnostics and internal fingerprint inputs remain available
for reproducibility. Old Python module paths forward to the renamed
implementations.

## CLI migration from v1.0.0-e12

Use `python -m cme_pipeline` before the commands in the replacement column.
The examples assume a configured YAML and saved runs where appropriate.
For exact historical workflows that rely on the removed research CLI,
use a separate checkout of `v1.0.0-e12` with its original inputs.

| Removed subcommand | Current workflow |
| --- | --- |
| `prepare-data` | `run --config FILE --until preprocessing` |
| `detect-data` | `run --config FILE --until detection` for canonical Detection. Use the historical release for retired detector experiments. |
| `track-data` | `run --config FILE --input-run RUN --input-stage detection --until tracking` |
| `run-gates` | `run --config FILE --input-run RUN --input-stage association --until filtering` |
| `run-recovery` | `run --config configs/recovery.yaml --input-run RUN --input-stage filtering --until recovery` |
| `run-data` | `run --config FILE` for canonical E12. The former C0/E1 experiment remains reproducible from its historical checkout and inputs. |
| `visualize-rd` | `visualize --run-root RUN --stages preprocessing` |
| `visualize-detection` | `visualize --run-root RUN --stages detection` |
| `visualize-tracking` | `visualize --run-root RUN --stages tracking` |
| `visualize-family-stages` | `visualize --run-root RUN --stages filtering recovery segmentation` |
| `compare-gates` | Run both configurations into separate roots. Inspect their Filtering and Recovery artifacts. For the supported ownership-recovery ablation, use `python -m scripts.run_r1_ablation --help`. |
| `compare-tracking` | Render both saved Tracking stages and compare the registered states and ownership. The former standalone comparison has no direct CLI replacement. |
| `compare-detection` | Render both saved Detection stages and compare their QC, scores and masks. The former standalone comparison has no direct CLI replacement. |
| `status` | Inspect `runs/<name>/run_manifest.json` and the stage `metadata.json` files. |

The old `run-standard` spelling remains an alias for `run`. The canonical
Recovery config now defaults to `runs/cor2_demo_recovery/` instead of
`runs/cor2_demo_r1/`. Existing directories stay in place. Set
`--run-name` explicitly if a script expects a particular output name.
The consecutive size-qualified persistence criterion is the only
supported canonical Filtering criterion. New YAMLs omit its nested
`persistence.method` selector. Existing YAMLs may keep
`consecutive_size_qualified`; both forms produce the same effective settings.

The v2.0.0 cleanup removes the old internal Stage Python file aliases
and the `cme_pipeline.stages.gates` package. Import current algorithms
from `cme_pipeline.stages`; Stage 05 modules live under `filtering`.
The standalone external catalog commands and supported research drivers
under `scripts/` remain available.
