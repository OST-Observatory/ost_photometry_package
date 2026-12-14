"""Mix, balance and stretch the stacks of one target into a colour image.

Order of the steps (each optional except mixing and stretching):

1. crop to the field all filters cover, replacement of isolated cold
   pixels (``cosmetic_correction``), banding removal per filter
   (``remove_banding``: horizontal / vertical stripes, Siril "Canon
   Banding Reduction"), gradient removal per filter (``remove_gradient``,
   default ``"auto"``: thin-plate spline as Siril's RBF background
   extraction, smoothing chosen by cross-validation),
2. mixing of the filters into R / G / B (and the luminance),
3. background neutralisation (default): the sky is zero in every channel,
4. white balance: star-based (``star_color_calibration``, broadband only)
   or manual ``channel_factors``,
5. stretch, linked (one for all channels, keeps broadband colours) or per
   channel (narrowband),
6. luminance (LRGB or any palette with ``luminance``): a weighted mix of
   filters (and ``"RGB"``, the colour channels), each scaled to the same sky
   noise; stretched, it replaces the CIELAB lightness by
   ``luminance_weight`` (1 = fully, 0 = not),
7. saturation (CIELAB chroma) and clipping to 0 ... 1,
8. green noise removal (SCNR, Siril "Remove Green Noise"), optional; with
   background neutralisation red and blue of the sky are brought back to
   its green level afterwards (SCNR clips the positive green noise).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
from astropy.io import fits

from ..core.pixel_masks import fill_masked_pixels
from .background import (
    cosmetic_correction,
    fit_gradient,
    neutralize_background,
    sky_level,
)
from .banding import banding_strengths, line_noise, remove_banding, visible_banding
from .color_calibration import star_white_balance
from .filters import canonical_filter
from .palettes import CHANNELS, Palette, resolve_palette
from .stretch import apply_stretch, stretch_parameters


@dataclass
class ColorSettings:
    """Parameters of :func:`compose` (defaults: neutral sky, auto stretch)."""

    palette: str = "auto"
    custom_mix: dict[str, dict[str, float]] | None = None
    #: Filter (``"Clear"``) or weighted mix (``{"Clear": 0.7, "Ha": 0.3}``,
    #: ``"RGB"`` = the colour channels) for the luminance; any palette
    luminance: str | dict[str, float] | None = None
    #: Share of the luminance in the final lightness (0 ... 1)
    luminance_weight: float = 1.0
    neutralize_background: bool = True
    crop_to_common_field: bool = True
    cosmetic_correction: bool = True
    #: Stripes to remove: ``"horizontal"`` (along the rows, as displayed),
    #: ``"vertical"``, ``"both"`` or ``None`` (off); see :mod:`.banding`
    remove_banding: str | None = None
    #: ``"auto"``: removed per filter where at least
    #: :data:`AUTO_GRADIENT_SKY_FRACTION` of the sky tiles are free of
    #: objects; ``True``: always; ``False``: off. See
    #: :func:`.background.remove_gradient`
    remove_gradient: bool | str = "auto"
    #: ``"rbf"`` (thin-plate spline), ``"polynomial"`` or ``"background2d"``
    gradient_method: str = "rbf"
    #: Polynomial degree (``"auto"``: cross-validated); for ``remove_banding``
    #: the degree of the kept trend along the lines (2 for ``"auto"``)
    gradient_degree: int | str = "auto"
    #: Thin-plate-spline smoothing (``"auto"``: cross-validated)
    gradient_smoothing: float | str = "auto"
    gradient_box: int | None = None
    star_color_calibration: bool = False
    channel_factors: dict[str, float] | None = None
    stretch: str = "auto"
    linked_stretch: bool | None = None
    target_background: float = 0.25
    shadows_sigma: float = 2.8
    highlight_percentile: float = 99.995
    saturation: float = 1.0
    #: SCNR method (``average_neutral``, ``maximum_neutral``, ``maximum_mask``,
    #: ``additive_mask``) or ``None`` (off); see :mod:`.scnr`
    green_noise_removal: str | None = None
    green_noise_amount: float = 1.0
    green_noise_preserve_lightness: bool = True


#: With ``remove_gradient="auto"`` the gradient of a filter is removed only
#: when at least this fraction of the sky tiles is free of objects (an
#: object filling the field leaves the model too little to stand on).
AUTO_GRADIENT_SKY_FRACTION = 0.3


@dataclass
class ColorResult:
    """RGB image (rows as in the FITS files, 0 ... 1) and a processing log."""

    rgb: np.ndarray
    palette: Palette
    header: fits.Header
    log: dict[str, object] = field(default_factory=dict)


@dataclass
class _Channel:
    data: np.ndarray
    header: fits.Header
    path: str
    valid: np.ndarray


#: Pixels whose uncertainty (``UNCERT``) exceeds this multiple of the median
#: are poorly covered (fewer than about a quarter of the frames: edges of a
#: dithered or drifting series) and count as outside for the crop.
_POOR_COVERAGE_FACTOR = 2.0


def _poorly_covered(uncert: np.ndarray, bad: np.ndarray) -> np.ndarray:
    values = np.asarray(uncert, dtype=np.float32)
    good = np.isfinite(values) & ~bad & (values > 0)
    if not good.any():
        return np.zeros(values.shape, dtype=bool)
    sample = values[good][:: max(1, int(good.sum()) // 1_000_000)]
    with np.errstate(invalid="ignore"):
        return values > _POOR_COVERAGE_FACTOR * float(np.median(sample))


def load_channels(stacks: Mapping[str, str | Path]) -> dict[str, _Channel]:
    """Read the stacks (``{filter: path}``) keyed by canonical filter name.

    Masked pixels (defects, rejected in every frame) get the median of their
    neighbours; what remains (outside the field of the frames) gets the sky
    level. ``valid`` keeps the original coverage for the crop to the common
    field; with an ``UNCERT`` extension, pixels of a poor coverage (more than
    twice the median uncertainty) count as not covered. All stacks must
    share one grid.
    """
    out: dict[str, _Channel] = {}
    shape = None
    for name, path in stacks.items():
        with fits.open(path) as hdul:
            data = np.asarray(hdul[0].data, dtype=np.float32)
            header = hdul[0].header.copy()
            mask = np.asarray(hdul["MASK"].data, dtype=bool) if "MASK" in hdul else None
            uncert = np.asarray(hdul["UNCERT"].data) if "UNCERT" in hdul else None
        bad = ~np.isfinite(data)
        if mask is not None and mask.shape == data.shape:
            bad |= mask
        valid = ~bad
        if uncert is not None and uncert.shape == data.shape:
            valid &= ~_poorly_covered(uncert, bad)
            del uncert
        if bad.any():
            data = np.asarray(fill_masked_pixels(data, bad, fit_sources=False), dtype=np.float32)
            rest = ~np.isfinite(data)
            if rest.any():
                level, _std = sky_level(data, rest)
                data = np.where(rest, np.float32(level), data)
        if shape is not None and data.shape != shape:
            raise ValueError(
                f"{path}: shape {data.shape} differs from {shape}; the stacks of one "
                "colour image must share one pixel grid (register all filters together)"
            )
        shape = data.shape
        key = canonical_filter(header.get("FILTER", name) or name)
        out[key] = _Channel(data, header, str(path), valid)
    return out


def common_field(valid: np.ndarray, min_fraction: float = 0.9) -> tuple[slice, slice]:
    """Rows / columns to keep: edges are trimmed while less than
    ``min_fraction`` of a border row / column is covered by every filter."""
    r0, r1, c0, c1 = 0, valid.shape[0], 0, valid.shape[1]
    changed = True
    while changed and r1 - r0 > 2 and c1 - c0 > 2:
        changed = False
        sub = valid[r0:r1, c0:c1]
        if sub[0].mean() < min_fraction:
            r0, changed = r0 + 1, True
        if sub[-1].mean() < min_fraction:
            r1, changed = r1 - 1, True
        if sub[:, 0].mean() < min_fraction:
            c0, changed = c0 + 1, True
        if sub[:, -1].mean() < min_fraction:
            c1, changed = c1 - 1, True
    return slice(r0, r1), slice(c0, c1)


def sky_colour_spread(image: np.ndarray, tiles: int = 4) -> float:
    """Largest channel difference of the median sky over ``tiles x tiles``
    tiles of a stretched image (0 = grey everywhere)."""
    h, w, _ = image.shape
    spread = 0.0
    for i in range(tiles):
        for j in range(tiles):
            tile = image[i * h // tiles:(i + 1) * h // tiles, j * w // tiles:(j + 1) * w // tiles]
            median = np.median(tile.reshape(-1, 3), axis=0)
            spread = max(spread, float(median.max() - median.min()))
    return spread


def _mix(weights: Mapping[str, float], filters: Mapping[str, np.ndarray]) -> np.ndarray:
    total = sum(float(w) for w in weights.values())
    mixed = sum(np.float32(w) * filters[f] for f, w in weights.items())
    return (mixed / np.float32(total if total else 1.0)).astype(np.float32)


def _luminance(mix: Mapping[str, float], data: Mapping[str, np.ndarray],
               rgb: Mapping[str, np.ndarray]) -> np.ndarray:
    """Weighted sum of the luminance components, each sky-subtracted and
    divided by its sky noise first (filters differ in flux by orders of
    magnitude; the weights are shares of the signal-to-noise). ``"RGB"`` is
    the mean of the mixed colour channels."""
    from .palettes import RGB_LUMINANCE

    total = None
    for name, weight in mix.items():
        values = (sum(rgb[ch] for ch in CHANNELS) / np.float32(3.0) if name == RGB_LUMINANCE
                  else data[name])
        level, noise = sky_level(values)
        part = (values - np.float32(level)) / np.float32(max(noise, 1e-12))
        total = part * np.float32(weight) if total is None else total + part * np.float32(weight)
    return total / np.float32(sum(mix.values()))


def _fwhm(channels: Mapping[str, _Channel]) -> float:
    values = [float(c.header.get("FWHMMED", np.nan)) for c in channels.values()]
    values = [v for v in values if np.isfinite(v) and v > 0]
    return float(np.median(values)) if values else 4.0


def _saturation(palette: Palette, channels: Mapping[str, _Channel]) -> dict[str, float] | None:
    """Saturation of each output channel in the data units (e-/s): the lowest
    ``SATLEVEL / EXPTIME`` of its filters (header of the stacks)."""
    out = {}
    for ch, weights in palette.mix.items():
        limits = []
        for f in weights:
            header = channels[f].header
            sat, exptime = header.get("SATLEVEL"), header.get("EXPTIME")
            if sat is None or not exptime:
                return None
            limits.append(float(sat) / float(exptime))
        out[ch] = min(limits)
    return out


def compose(stacks: Mapping[str, str | Path], settings: ColorSettings | None = None
            ) -> ColorResult:
    """Colour image from the stacks of one target (``{filter: path}``)."""
    settings = settings or ColorSettings()
    channels = load_channels(stacks)
    palette = resolve_palette(settings.palette, channels, custom_mix=settings.custom_mix,
                              luminance=settings.luminance)
    log: dict[str, object] = {"settings": asdict(settings), "palette": palette.name,
                              "mix": {k: dict(v) for k, v in palette.mix.items()},
                              "luminance": dict(palette.luminance) if palette.luminance else None,
                              "files": {k: c.path for k, c in channels.items()
                                        if k in palette.filters()}}
    data = {k: channels[k].data for k in palette.filters()}
    if settings.crop_to_common_field:
        valid = np.logical_and.reduce([channels[k].valid for k in palette.filters()])
        rows, cols = common_field(valid)
        if (rows.stop - rows.start, cols.stop - cols.start) != valid.shape:
            data = {k: v[rows, cols] for k, v in data.items()}
            log["crop"] = {"rows": [rows.start, rows.stop], "columns": [cols.start, cols.stop]}
    if settings.cosmetic_correction:
        fixed = {k: cosmetic_correction(v) for k, v in data.items()}
        data = {k: v for k, (v, _n) in fixed.items()}
        log["cold_pixels_replaced"] = {k: n for k, (_v, n) in fixed.items()}
    hints = []
    banding_degree = 2 if settings.gradient_degree == "auto" else settings.gradient_degree
    if settings.remove_banding:
        removed = {}
        for k, v in data.items():
            noise = line_noise(v)
            data[k], model = remove_banding(v, direction=settings.remove_banding,
                                            degree=banding_degree)
            removed[k] = round(float(np.std(model)) / noise, 3)
        # amplitude of the subtracted stripes in units of the sky noise
        log["banding"] = {"direction": settings.remove_banding, "removed": removed}
    corrected = {"horizontal": ("horizontal", "both"), "vertical": ("vertical", "both")}
    visible = banding_strengths(
        data, [line for line, done in corrected.items() if settings.remove_banding not in done],
        banding_degree)
    if visible:
        log["banding_strength"] = {line: {k: round(v, 3) for k, v in scales.items()}
                                   for line, scales in visible.items()}
    strong = {line: [f"{scale} {scales[scale]:.2f}" for scale in visible_banding(scales)]
              for line, scales in visible.items()}
    strong = {line: found for line, found in strong.items() if found}
    if strong:
        direction = next(iter(strong)) if len(strong) == 1 else "both"
        found = "; ".join(f"{line} {', '.join(v)}" for line, v in strong.items())
        hints.append(f"banding ({found} x the sky noise); "
                     f"remove_banding={direction!r} removes it")
    if settings.remove_gradient not in (True, False, "auto"):
        raise ValueError("remove_gradient must be True, False or 'auto', "
                         f"got {settings.remove_gradient!r}")
    if settings.remove_gradient:
        gradients, skipped = {}, []
        for k, v in data.items():
            fit = fit_gradient(v, method=settings.gradient_method,
                               degree=settings.gradient_degree,
                               smoothing=settings.gradient_smoothing, box=settings.gradient_box)
            found = fit.model is not None and fit.degree != 0
            apply = found and (settings.remove_gradient is True
                               or fit.sky_fraction >= AUTO_GRADIENT_SKY_FRACTION)
            if apply:
                data[k] = (v - fit.model).astype(np.float32)
            elif found:
                skipped.append(k)
            gradients[k] = {**fit.summary(), "removed": apply}
        # amplitude: 1st to 99th percentile of the model in sky noise units
        log["gradient"] = gradients
        if skipped:
            hints.append(f"gradient not removed in {', '.join(skipped)}: objects cover more "
                         f"than {1 - AUTO_GRADIENT_SKY_FRACTION:.0%} of the sky tiles; "
                         "remove_gradient=True removes it anyway")
    rgb = {ch: _mix(palette.mix[ch], data) for ch in CHANNELS}
    if settings.neutralize_background:
        rgb, levels = neutralize_background(rgb)
        log["sky_levels"] = levels
    lum = _luminance(palette.luminance, data, rgb) if palette.luminance else None
    if lum is not None and not 0.0 <= float(settings.luminance_weight) <= 1.0:
        raise ValueError(f"luminance_weight must be between 0 and 1, got {settings.luminance_weight!r}")

    factors = {ch: 1.0 for ch in CHANNELS}
    if settings.channel_factors:
        factors.update({str(k): float(v) for k, v in settings.channel_factors.items()})
    elif settings.star_color_calibration:
        if palette.broadband:
            factors, n_stars = star_white_balance(
                rgb, fwhm=_fwhm(channels), saturation=_saturation(palette, channels))
            log["calibration_stars"] = n_stars
        else:
            log["note"] = "star colour calibration skipped for a narrowband palette"
    rgb = {ch: rgb[ch] * np.float32(factors[ch]) for ch in CHANNELS}
    log["channel_factors"] = factors

    linked = palette.linked_stretch if settings.linked_stretch is None else settings.linked_stretch
    kwargs = {"method": settings.stretch, "target_background": settings.target_background,
              "shadows_sigma": settings.shadows_sigma,
              "highlight_percentile": settings.highlight_percentile}
    if linked:
        params = stretch_parameters(sum(rgb.values()) / np.float32(3.0), **kwargs)
        stretched = {ch: apply_stretch(rgb[ch], params) for ch in CHANNELS}
        log["stretch"] = {"linked": True, **params}
    else:
        per = {ch: stretch_parameters(rgb[ch], **kwargs) for ch in CHANNELS}
        stretched = {ch: apply_stretch(rgb[ch], per[ch]) for ch in CHANNELS}
        log["stretch"] = {"linked": False, **{ch: p for ch, p in per.items()}}
    image = np.stack([stretched[ch] for ch in CHANNELS], axis=-1)

    if lum is not None or settings.saturation != 1.0:
        from skimage.color import lab2rgb, rgb2lab

        lab = rgb2lab(image)
        if lum is not None:
            lum_params = stretch_parameters(lum, **kwargs)
            w = np.float32(settings.luminance_weight)
            lab[..., 0] = w * 100.0 * apply_stretch(lum, lum_params) + (1 - w) * lab[..., 0]
            log["luminance_stretch"] = lum_params
            log["luminance_weight"] = float(w)
        if settings.saturation != 1.0:
            lab[..., 1:] *= float(settings.saturation)
        import warnings

        with warnings.catch_warnings():
            # out-of-gamut colours are clipped below anyway
            warnings.simplefilter("ignore", UserWarning)
            image = lab2rgb(lab).astype(np.float32)
    image = np.clip(image, 0.0, 1.0)
    if settings.green_noise_removal:
        from .scnr import remove_green_noise

        image = remove_green_noise(
            image, method=settings.green_noise_removal, amount=settings.green_noise_amount,
            preserve_lightness=settings.green_noise_preserve_lightness,
        )
        log["green_noise_removal"] = {
            "method": settings.green_noise_removal, "amount": settings.green_noise_amount,
            "preserve_lightness": settings.green_noise_preserve_lightness,
        }
        if settings.neutralize_background:
            # SCNR clips the positive green noise of the sky (magenta cast):
            # red and blue back to the green sky level
            dark = image.mean(axis=-1) <= np.percentile(image.mean(axis=-1), 50)
            sky = np.median(image[dark], axis=0)
            shift = np.maximum(sky - sky[1], 0.0).astype(np.float32)
            shift[1] = 0.0
            image = np.clip(image - shift, 0.0, 1.0)
            log["green_noise_removal"]["sky_shift"] = [round(float(v), 4) for v in shift]
    spread = sky_colour_spread(image)
    log["sky_colour_spread"] = round(spread, 3)
    if spread > 0.08 and not settings.remove_gradient:
        hints.append(f"the sky colour varies by {spread:.2f} across the field; "
                     "remove_gradient=True usually fixes such colour gradients")
    if hints:
        log["hint"] = "; ".join(hints)
    first = channels[next(iter(palette.filters()))].header
    return ColorResult(image, palette, first, log)


__all__ = ["ColorResult", "ColorSettings", "compose", "load_channels"]
