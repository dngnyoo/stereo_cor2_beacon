# P16 visualization control

Standard pipeline off now suppresses P16 overview and grids while retaining the
same metrics CSV and QC computation. Diagnostic renders overview and up to six
grids (including the focus pair if present); all renders every grid.
Standalone P16 CLI retains its historical default all, with --visualize off
available. The standard full orchestrator forwards the effective detection
visualization mode separately from its internal runner's off mode.
No numerical metric, threshold, tracking, or other scientific operator changed.
P16 plots remain inside Stage 02 when enabled; their time is not separately
instrumented. Existing outputs are not overwritten.
