"""Historical module entry point for p16_qc_tracking_input."""
import sys

from cme_pipeline.stages.detection import p16_qc_tracking_input as implementation

if __name__ == "__main__":
    implementation.main()
else:
    sys.modules[__name__] = implementation
