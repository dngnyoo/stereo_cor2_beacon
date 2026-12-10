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
