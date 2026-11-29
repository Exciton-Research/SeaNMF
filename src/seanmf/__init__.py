"""SeaNMF topic modeling, from plain text to interpretable topics."""

import logging

from ._version import __version__
from .api import SeaNMF
from .model import NMF, SeaNMFL1

logging.getLogger(__name__).addHandler(logging.NullHandler())

__all__ = ["SeaNMF", "SeaNMFL1", "NMF", "__version__"]
