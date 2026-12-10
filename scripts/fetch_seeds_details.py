"""Compatibility entry point for cme_pipeline.stages.validation.fetch_seeds_details."""
import sys

if __package__ in (None, ""):
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cme_pipeline.stages.validation import fetch_seeds_details as implementation

if __name__ == "__main__":
    raise SystemExit(implementation.main())
else:
    sys.modules[__name__] = implementation
