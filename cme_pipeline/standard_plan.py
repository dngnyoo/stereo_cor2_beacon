"""Historical module entry point for standard_plan."""
import sys

from cme_pipeline.orchestration import standard_plan as implementation

if __name__ == "__main__":
    implementation.main()
else:
    sys.modules[__name__] = implementation
