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
