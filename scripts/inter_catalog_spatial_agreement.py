"""Compatibility entry point for cme_pipeline.stages.validation.inter_catalog_spatial_agreement."""
import sys

if __package__ in (None, ""):
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cme_pipeline.stages.validation import inter_catalog_spatial_agreement as implementation

if __name__ == "__main__":
    implementation.main()
else:
    sys.modules[__name__] = implementation
