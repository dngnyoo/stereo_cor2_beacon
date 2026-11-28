# Monthly baseline visualization V1

Read-only postprocessing. Run from repository root with the shared venv.
Use --batch pointing to the monthly audit result, --output outside it,
--date YYYYMMDD or --all-days, optionally --external and --monthly.
Only fully completed Stage 09 runs are accepted. No overwrites of daily or
monthly output directories. For repeated monthly snapshots choose a new output.
Six panels share the evaluation-date RD and family colors. D4 panel shows
QC-filtered detection with raw contours; gates show admitted ownership
(not only size-qualified frames); Recovery dashed outlines indicate family-added
support. Magenta outlines indicate overlap. External rendering reuses the
existing verified reference renderer and produces separate per-catalog GIFs,
not a joint three-panel GIF. Reference cache must remain unchanged.
Monthly charts do not deduplicate events across dates or pool catalog metrics.
Daily track counts describe observed pairs, not validated physical lifetimes.
