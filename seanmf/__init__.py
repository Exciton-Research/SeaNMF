"""SeaNMF topic modeling, from plain text to interpretable topics."""

from .api import SeaNMF
from .model import NMF, SeaNMFL1

__version__ = "0.2.0"
__all__ = ["SeaNMF", "SeaNMFL1", "NMF"]
