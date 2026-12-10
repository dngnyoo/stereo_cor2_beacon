"""Historical Python import alias."""
import sys
from cme_pipeline.stages.association import identity as implementation

sys.modules[__name__] = implementation
