"""Historical module entry point for p16_spatial_diagnostics."""
import sys

from cme_pipeline.stages.detection import p16_spatial_diagnostics as implementation

if __name__ == "__main__":
    implementation.main()
else:
    sys.modules[__name__] = implementation
