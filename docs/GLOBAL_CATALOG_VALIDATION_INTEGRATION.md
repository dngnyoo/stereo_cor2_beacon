# Global catalog validation integration
Status: integration branch, not yet approved for main.

Primary: frame-global union angular and projected sector area IoU on eligible RD anchors.
Profile-to-profile is an additional metric using 1-degree bins; no raw-mask-to-proxy
score is a primary metric. One empty side scores zero, both empty is excluded.
Missing observations are distinct from empty reports. Report-union assumes no report
on a covered date means empty; verified-only requires observation evidence.
CACTus uses a padded liftoff interval, not observed CME visibility.
Gottingen supplies onset and PA only, so event time/PA is separate; multi-PA sensitivity
uses the closest reported PA and is not a definitive identity match.
External references never alter upstream scientific output.

Pilot: 20101212, 31 eligible RD anchors, mixed archive input, 60-second alignment,
2.7–15 solar radii, assumed center-relative height, CORSET gap 10 degrees.
Frozen analytic angular/sector means: Ours–SEEDS .3466778453/.2267058633;
Ours–MVCC .2089571680/.1766463390; SEEDS–MVCC .3300735880/.2609081830.
Profile Ours–MVCC .1080770249. Preserve these as regression targets for legacy inputs.
The standard Stage 09 adapter is opt-in; old matched-event metrics remain unchanged.
Daily summaries cannot be averaged unweighted for period means; pool scored frames.
Period cross-day coverage and profile diagnostics still require validation.

## Frozen downstream regression
The general baseline_rule_b run has 63 frames and is not the 32-frame frozen replay.
Use a separate replay run; never replace the baseline arrays. The reference arrays
are restored from the original historical archive, with SHA-256 pinned in the test.
On the integration worktree, a fresh downstream replay named frozen_replay_integration_001
was reported bit-exact against the historical arrays (5174 patches, 50665 pixels).
Run the regression suite with COR2_FROZEN_REPLAY_RUN=runs/frozen_replay_integration_001.
This verifies downstream replay from saved detection and recomputed E1 states,
not independent fresh acquisition/detection/tracking. The replay runner now reports
checks against historical reference arrays rather than the mutable general baseline.

## Opt-in global profile evaluation
Under validation, set global_frames: {}, mvcc_assume_ht_rsun_deg: true,
and global_profiles: {bin_degrees: [1, 2, 4, 8], max_gap_deg: 10, band_rsun: 0.5, edge_height_origin: center}.
Uses verified segmentation ancestry and catalog radius, existing global RD anchor alignment,
and sibling normalized mvcc_leading_edges.csv (exact event/time identity; source hash recorded).
Outputs global_profile_scores.csv and summary.global_profiles. Missing edges are unavailable,
not empty observations. No interpolation of missing own bins; MVCC interpolation limited by max gap.
Full-envelope raster IoU, shared-support IoU, band IoU and signed MVCC-minus-Ours radial errors
are distinct diagnostics, not pixel ground truth. Existing Stage 09 behavior unchanged when disabled.
312 tests passed at prior checkpoint 735e058; new profile tests and real Stage 09 run pending.

## Optional Stage 09 time/PA and global visualization
Set validation.event_time_pa: {gottingen_csv: /absolute/path/to/normalized.csv, tolerance_min: 120, max_pa_deg: 30, gottingen_display_tolerance_sec: 1800}.
Göttingen is supplementary, not a member of validation.catalogs (which selects existing angular evaluators).
All ten catalog pairs have time/PA status rows; Göttingen strict and multi-PA sensitivity are separate.
No evaluable Göttingen references yield null agreement, not zero. Outside coverage is unavailable.
Visualize sample/all produces global angular RD panels, separate angular/sector/profile score time series,
and strict event time/PA agreement. Göttingen PA is displayed once at nearest eligible anchor.
No spatial score for Göttingen. No cross-day matching in daily mode. Phase A targeted tests: 45 passed.
Phase B tests and real stage runs pending.

## Period evaluation
Run python -m scripts.standard_period_validation --start YYYYMMDD --end YYYYMMDD --validation-run <daily Stage09 roots> --output <new directory>.
Alternatively --search-root discovers Stage09 metadata recursively; duplicate dates fail rather than silently choosing a run.
Requires completed daily external validation with event_time_pa and global_frames enabled for own eligible coverage.
Verifies Stage09 outputs, Stage08 output identities and external source hashes. Rejects incompatible frame/profile policies.
Period event assignment is recomputed across common available onset days; daily own IDs are namespaced, not stitched.
Daily frame metrics are aggregated as saved (no cross-midnight frame realignment). Separate frame/day weighting and matched-only event statistics.
Outputs availability, daily/monthly/period event summaries, period pairs, long frame scores and daily/monthly/period frame summaries.
Phase B targeted tests: 47 passed. Period implementation tests and actual runs pending.
