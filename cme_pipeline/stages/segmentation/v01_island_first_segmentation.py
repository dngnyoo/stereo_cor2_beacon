"""Historical Python import alias."""
import sys
from cme_pipeline.stages.segmentation import segmentation as implementation

sys.modules[__name__] = implementation
