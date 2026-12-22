"""FITS time/WCS header hygiene (MJD-OBS, datfix warnings) and cosmic flags."""

from __future__ import annotations

import math
import warnings
from collections.abc import Mapping, MutableMapping
from pathlib import Path
from typing import Any, Literal

import numpy as np
from astropy.io import fits
from astropy.time import Time
from astropy.wcs import WCS, FITSFixedWarning

_DATFIX_FILTER_INSTALLED = False

CosmicHandling = Literal["interpolated", "masked", "clipped"]
CosmicRayRemovalMode = Literal["auto", "always", "never"]

#: Read noise per pixel (e-) of a reduced image, for the data times
#: ``EXPTIME`` when the image is in e-/s; written by the reduction.
READ_NOISE_KEY = "RDNOISE"

#: Lowest value of a saturated pixel, in the same units as ``RDNOISE``.
SATURATION_KEY = "SATLEVEL"

# Canonical + legacy keys that mean cosmics were already identified.
_COSMIC_IDENTIFIED_KEYS = ("CRIDENT", "cosmics_rm", "cosmics_msk", "cosmic_mas")


def _header_truthy(value: Any) -> bool:
    if value is True or value == 1:
        return True
    if isinstance(value, str) and value.strip().lower() in {"t", "true", "yes", "1"}:
        return True
    return False


def cosmics_identified(header: Mapping[str, Any] | fits.Header) -> bool:
    """Return True if cosmics were identified (masked and/or interpolated).

    Recognizes ``CRIDENT``, ``cosmics_rm``, ``cosmics_msk``, and legacy
    ``cosmic_mas``.
    """
    for key in _COSMIC_IDENTIFIED_KEYS:
        if key in header and _header_truthy(header.get(key)):
            return True
    return False


def clear_cosmics_identified(header: MutableMapping[str, Any] | fits.Header) -> None:
    """Remove all cosmic-ray identification keywords."""
    for key in (*_COSMIC_IDENTIFIED_KEYS, "CRCLIP"):
        if key in header:
            del header[key]


def mark_cosmics_identified(
    header: MutableMapping[str, Any] | fits.Header,
    *,
    handling: CosmicHandling,
) -> None:
    """Set cosmic-ray identification keywords on a FITS header / CCD meta.

    Always sets ``CRIDENT=True``. Additionally sets ``cosmics_rm`` when
    cosmics were interpolated out, ``cosmics_msk`` when only masked, or
    ``CRCLIP`` when the sigma clipping of a stack rejected them.
    """
    header["CRIDENT"] = True
    if handling == "interpolated":
        header["cosmics_rm"] = True
    elif handling == "masked":
        header["cosmics_msk"] = True
    elif handling == "clipped":
        header["CRCLIP"] = (True, "Cosmic rays rejected by the stack's sigma clipping")
    else:
        raise ValueError(f"Unknown cosmic handling {handling!r}")


#: Frame-quality keywords written by ``reduce.quality`` (all <= 8 characters).
FRAME_WEIGHT_KEY = "FRMWGHT"
FRAME_REJECTED_KEY = "QCREJ"
FRAME_REJECT_REASON_KEY = "QCREASON"
FRAME_REFERENCE_KEY = "QCREF"


def mark_frame_rejected(
    header: MutableMapping[str, Any] | fits.Header,
    *,
    reason: str,
) -> None:
    """Flag a frame as rejected by the quality selection (``QCREJ`` / ``QCREASON``)."""
    header[FRAME_REJECTED_KEY] = True
    header[FRAME_REJECT_REASON_KEY] = str(reason)[:68]


def frame_rejected(header: Mapping[str, Any] | fits.Header) -> bool:
    """True if the frame carries the quality-rejection flag."""
    return FRAME_REJECTED_KEY in header and _header_truthy(header.get(FRAME_REJECTED_KEY))


def set_frame_weight(
    header: MutableMapping[str, Any] | fits.Header,
    weight: float,
) -> None:
    """Store the relative stack weight of a frame (``FRMWGHT``)."""
    value = float(weight)
    if not math.isfinite(value) or value < 0.0:
        raise ValueError(f"frame weight must be finite and >= 0, got {weight!r}")
    header[FRAME_WEIGHT_KEY] = value


def frame_weight(header: Mapping[str, Any] | fits.Header) -> float | None:
    """Relative stack weight from ``FRMWGHT``, or ``None`` if absent / unusable."""
    value = header.get(FRAME_WEIGHT_KEY)
    if value is None:
        return None
    try:
        weight = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(weight) or weight < 0.0:
        return None
    return weight


def normalize_cosmic_ray_removal(
    value: bool | CosmicRayRemovalMode | str,
) -> CosmicRayRemovalMode:
    """Map bool aliases and strings to ``auto`` / ``always`` / ``never``."""
    if value is True or value == "always":
        return "always"
    if value is False or value == "never":
        return "never"
    if value == "auto":
        return "auto"
    raise ValueError(
        f"cosmic_ray_removal must be 'auto', 'always', 'never', or bool; got {value!r}"
    )


def ignore_wcs_datfix_warnings() -> None:
    """Ignore informational WCS ``datfix`` messages (DATE-OBS / MJD-OBS)."""
    global _DATFIX_FILTER_INSTALLED
    if _DATFIX_FILTER_INSTALLED:
        return
    warnings.filterwarnings(
        "ignore",
        message=r".*'datfix' made the change.*",
        category=FITSFixedWarning,
    )
    _DATFIX_FILTER_INSTALLED = True


def ensure_mjd_obs_in_header(header: fits.Header) -> fits.Header:
    """Set ``MJD-OBS`` from ``DATE-OBS`` or ``JD`` when it is missing.

    Astropy WCS otherwise emits ``FITSFixedWarning`` (``datfix``) for the
    same conversion. The header is updated in place and returned.
    """
    if _finite_mjd_obs(header) is not None:
        return header
    mjd = _mjd_obs_from_header(header)
    if mjd is not None:
        header["MJD-OBS"] = (float(mjd), "MJD of observation start")
    return header


def wcs_from_header(header: fits.Header) -> WCS:
    """Build a WCS after filling ``MJD-OBS`` so ``datfix`` has nothing to do."""
    ensure_mjd_obs_in_header(header)
    return WCS(header)


_WCS_TIME_STRINGS = ("dateobs", "dateavg", "datebeg", "dateend")
_WCS_TIME_FLOATS = ("mjdobs", "mjdavg", "mjdbeg", "mjdend", "tstart", "tstop", "xposure", "telapse")


def wcs_without_observation_time(wcs: WCS | None) -> WCS | None:
    """Copy of ``wcs`` without the observation time (``DATE-OBS``, ``MJD-OBS``, ...).

    A WCS read from a header carries that frame's time, and
    ``CCDData.to_hdu`` writes it back over the image header. Registration
    puts the reference WCS on every aligned frame, so each frame got the
    reference's ``DATE-OBS`` / ``MJD-OBS`` (all epochs of a light curve at
    one time). Use this copy whenever one frame's WCS goes onto another.
    """
    if wcs is None:
        return None
    out = wcs.deepcopy()
    for attr in _WCS_TIME_STRINGS:
        setattr(out.wcs, attr, "")
    for attr in _WCS_TIME_FLOATS:
        setattr(out.wcs, attr, float("nan"))
    return out


def _finite_mjd_obs(header: fits.Header) -> float | None:
    value = header.get("MJD-OBS")
    if value is None:
        return None
    try:
        mjd = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(mjd):
        return None
    return mjd


def _mjd_obs_from_header(header: fits.Header) -> float | None:
    date_obs = header.get("DATE-OBS")
    if date_obs:
        for kwargs in ({"format": "fits"}, {}):
            try:
                return float(Time(date_obs, **kwargs).mjd)
            except Exception:  # noqa: BLE001 — DATE-OBS can be instrument-specific
                continue
    jd = header.get("JD")
    if jd is None:
        return None
    try:
        return float(jd) - 2400000.5
    except (TypeError, ValueError):
        return None


ignore_wcs_datfix_warnings()


def update_path(path: str | Path) -> Path:
    """The file to open for an in-place header update: the target of a
    symbolic link. astropy rewrites a file whose header grows; through a link
    that leaves a full copy in place of the link (the archive pipeline links
    the reduced frames into the stack directories).
    """
    return Path(path).resolve()


def celestial_pixel_scale(header: Mapping[str, object] | fits.Header) -> float | None:
    """Pixel scale (arcsec/pixel) of the header's celestial WCS, else ``None``."""
    if not isinstance(header, fits.Header):
        return None
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            wcs = wcs_from_header(header.copy())
        if not wcs.has_celestial:
            return None
        from astropy.wcs.utils import proj_plane_pixel_scales

        value = float(np.mean(np.abs(proj_plane_pixel_scales(wcs.celestial)) * 3600.0))
    except Exception:  # noqa: BLE001 — a malformed WCS counts as none
        return None
    return value if np.isfinite(value) and value > 0.0 else None


def pixel_scale_from_header(header: Mapping[str, object] | fits.Header) -> float | None:
    """Pixel scale in arcsec/pixel from a celestial WCS or header geometry.

    Order: :func:`celestial_pixel_scale`, else
    ``206.265 * XPIXSZ[µm] / FOCALLEN[mm]`` (``PIXSIZE1`` as fallback for the
    pixel size). ``None`` when neither is available; no default focal length
    is assumed so that FWHM values in arcsec are never silently wrong.
    """
    value = celestial_pixel_scale(header)
    if value is not None:
        return value
    focal = _finite_positive(header.get("FOCALLEN"))
    pixel = _finite_positive(header.get("XPIXSZ"))
    if pixel is None:
        pixel = _finite_positive(header.get("PIXSIZE1"))
    if focal is None or pixel is None:
        return None
    return 206.265 * pixel / focal


def _finite_positive(value: object) -> float | None:
    try:
        number = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None
    if not np.isfinite(number) or number <= 0.0:
        return None
    return number
