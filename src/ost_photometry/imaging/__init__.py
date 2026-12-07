"""Colour images from the per-filter stacks (RGB, LRGB, SHO, HOO, custom mixes).

The stacks of one target share one pixel grid (both pipelines register all
filters onto one reference). :func:`compose` mixes them into R / G / B,
neutralises the sky, optionally removes banding and gradients and balances
the colours on the stars, stretches and writes TIFF / PNG / JPEG
(:mod:`.export`).
"""

from .banding import BANDING_DIRECTIONS, banding_strength, remove_banding
from .composite import ColorResult, ColorSettings, compose, load_channels
from .discovery import stacks_from_directory, stacks_from_summary
from .export import write_images
from .filters import canonical_filter
from .palettes import PALETTES, Palette, resolve_palette
from .scnr import SCNR_METHODS, remove_green_noise

__all__ = [
    "BANDING_DIRECTIONS",
    "PALETTES",
    "SCNR_METHODS",
    "ColorResult",
    "ColorSettings",
    "Palette",
    "banding_strength",
    "canonical_filter",
    "compose",
    "load_channels",
    "remove_banding",
    "remove_green_noise",
    "resolve_palette",
    "stacks_from_directory",
    "stacks_from_summary",
    "write_images",
]
