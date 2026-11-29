# Global catalog validation integration
Status: integration approved by researcher; validated code checkpoint 25195fb.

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
Period evaluation and profile diagnostics validated on the pilot dates; cross-day frame realignment is not implemented.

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
312 tests passed at prior checkpoint 735e058; Phase A targeted tests: 45 passed.

## Optional Stage 09 time/PA and global visualization
Set validation.event_time_pa: {gottingen_csv: /absolute/path/to/normalized.csv, tolerance_min: 120, max_pa_deg: 30, gottingen_display_tolerance_sec: 1800}.
Göttingen is supplementary, not a member of validation.catalogs (which selects existing angular evaluators).
All ten catalog pairs have time/PA status rows; Göttingen strict and multi-PA sensitivity are separate.
No evaluable Göttingen references yield null agreement, not zero. Outside coverage is unavailable.
Visualize sample/all produces global angular RD panels, separate angular/sector/profile score time series,
and strict event time/PA agreement. Göttingen PA is displayed once at nearest eligible anchor.
No spatial score for Göttingen. No cross-day matching in daily mode. Phase A targeted tests: 45 passed.
Phase B targeted tests: 47 passed; real Stage 09 runs completed.

## Period evaluation
Run python -m scripts.standard_period_validation --start YYYYMMDD --end YYYYMMDD --validation-run <daily Stage09 roots> --output <new directory>.
Alternatively --search-root discovers Stage09 metadata recursively; duplicate dates fail rather than silently choosing a run.
Requires completed daily external validation with event_time_pa and global_frames enabled for own eligible coverage.
Verifies Stage09 outputs, Stage08 output identities and external source hashes. Rejects incompatible frame/profile policies.
Period event assignment is recomputed across common available onset days; daily own IDs are namespaced, not stitched.
Daily frame metrics are aggregated as saved (no cross-midnight frame realignment). Separate frame/day weighting and matched-only event statistics.
Outputs availability, daily/monthly/period event summaries, period pairs, long frame scores and daily/monthly/period frame summaries.
Phase C targeted tests: 50 passed; period evaluation completed for two May 2024 dates.

## Final validation record (2026-11-29)
Researcher-reported local execution at code checkpoint 25195fb:
- Full pytest suite: 319 passed, 12 subtests passed, 122 warnings, 326.11 s.
- The 122 NumPy All-NaN slice warnings in tracking integration were already present at the earlier 312-test checkpoint.
- Three independent Stage 09 runs completed using existing Stage 08 inputs; registered output hashes verified. Researcher reviewed visualizations and found them acceptable.
- No upstream algorithm files changed in the integration diff against c3de6e3 (33 files before this documentation-only update).

| UTC date | Eligible RD anchors | Ours/SEEDS angular | Ours/SEEDS sector | Ours/CACTus angular proxy | Ours/MVCC angular | Ours/MVCC sector |
|---|---:|---:|---:|---:|---:|---:|
| 2010-12-12 | 31 | .394643 | .273667 | .262993 | .154825 | .125567 |
| 2024-05-03 | 43 | .121327 | .048065 | .142742 | N/A | N/A |
| 2024-05-10 | 31 | .361402 | .209792 | .456060 | N/A | N/A |

2010 external-reference-only results reproduce the earlier independent pilot: SEEDS/MVCC angular .3300735880 and sector .2609081830; SEEDS/CACTus angular .2116785047; CACTus/MVCC angular .1824754902. Own results are not a same-input regression against the legacy pilot: catalog inputs and solar-radius scale differ (8.440511 versus 8.163 px). 2010 Ours/MVCC profile at 1 degree: region IoU .138097 (25 frames), common-PA region IoU .674197 (12 frames), radial MAE 1.475529 Rsun, signed MVCC-minus-Ours bias -1.074799 Rsun (12 frames). These are agreement measures, not ground-truth accuracy.

May 2024 period evaluation used only May 3 and May 10 (2/31 requested days, 74 anchors). Ours/SEEDS angular frame-weighted .216004, day-weighted .241364 (71 scored frames); sector .111844/.128928 (71); Ours/CACTus angular proxy .266304/.299401 (71); SEEDS/CACTus .321825/.321961 (53). MVCC and Göttingen were outside coverage; no common coverage is not zero agreement.

## Run and reproduce
Preserve the existing Stage 08 config snapshot, replace only its validation section with the desired external_catalogs settings (including the optional sections above), and use a fresh run name:

```bash
python -m cme_pipeline run-standard --config <yaml> --input-run <stage08-root> --until validation --visualize all --run-name <new-name>
python -m scripts.standard_period_validation --start 20240501 --end 20240531 --validation-run <may03-stage09-root> <may10-stage09-root> --output <new-directory>
````

Locate outputs via 09_validation/metadata.json (evaluation_metrics points to the actual summary); verify via cme_pipeline.core.run_layout.verify_stage. Local data, historical frozen arrays and run artifacts are not included in this code integration.

Remaining limitations: no cross-day own-family stitching, no cross-midnight frame realignment, no CPE-specific compatibility validation, no independently established MVCC HT units, no pixel ground truth, and no same-input Ours comparison against the earlier legacy pilot. Sector/profile time-series visualization is available; dedicated spatial overlay of both proxy representations remains a possible follow-up. Event matches and frame/global metrics use different denominators. Daily/monthly event matching is independently recomputed and is not additive. Frozen bit-exact evidence covers downstream replay only.
