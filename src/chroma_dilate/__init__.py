"""Cut sprites from a flat colour screen, with clean colour carried under and past the soft edge."""

from .dilate import dilate_rgb
from .matte import Options, cut, cut_all
from .measure import edge_error, flicker, tint
from .screen import NoScreenError, Screen, find_screen
from .sheet import qa_sheet

__version__ = "0.1.0"
__all__ = [
    "NoScreenError",
    "Options",
    "Screen",
    "__version__",
    "cut",
    "cut_all",
    "dilate_rgb",
    "edge_error",
    "find_screen",
    "flicker",
    "qa_sheet",
    "tint",
]
