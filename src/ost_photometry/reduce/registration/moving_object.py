"""Stacks on a moving solar system object (planet, moon, minor planet, comet).

The frames are first aligned on the stars. Each aligned frame is then
shifted by the object's motion between its mid-exposure and a common
reference time (the mean mid-exposure of all frames, the same for every
filter, so the object lies on the same pixel in every filter stack). The
object and its moons come out sharp, the stars trail.

Positions: planets and the Moon from astropy (no network); minor planets
and comets from JPL Horizons (astroquery; needs the network). When the
ephemeris cannot be had the object stack is skipped with a warning, the
star stack stays.
"""

from __future__ import annotations

import math
import re
import warnings
from collections.abc import Sequence
from pathlib import Path

import astropy.units as u
import numpy as np
from astropy.coordinates import Angle, EarthLocation, solar_system_ephemeris
from astropy.io import fits
from astropy.nddata import CCDData, StdDevUncertainty
from astropy.time import Time
from skimage.transform import SimilarityTransform, warp

from ... import terminal_output
from ...core.pixel_masks import fill_masked_pixels, resample_mask, resample_uncertainty
from ...fits_headers import wcs_from_header
from ...image import header_jd_start_mid
from ..storage import cast_like

#: The OST, Potsdam (when the frames carry no SITELAT / SITELONG).
OST_LOCATION = EarthLocation(lat=52.409184 * u.deg, lon=12.973185 * u.deg, height=39 * u.m)

#: Bodies astropy computes without the network.
MAJOR_BODIES = tuple(b for b in solar_system_ephemeris.bodies
                     if b not in ("earth", "sun", "earth-moon-barycenter"))

#: Comet designations (C/2023 A3, 12P/Pons-Brooks, 2P): Horizons needs the
#: closest apparition of a periodic comet.
_COMET = re.compile(r"^\s*(\d+[PD]|[PCDXI]/)", re.IGNORECASE)

#: Horizons time steps: at most this many per query (interpolated in between).
_HORIZONS_MAX_STEPS = 400

#: Header keywords of the object-aligned frames and stacks.
MOVING_OBJECT_KEY = "MOVOBJ"
MOVING_REFERENCE_KEY = "MOVREFJD"


def major_body(name: object) -> str | None:
    """The astropy body for a target name ("Uranus" -> "uranus"), else ``None``."""
    key = re.sub(r"[^a-z]", "", str(name or "").lower())
    return key if key in MAJOR_BODIES else None


def site_location(header: fits.Header | None) -> EarthLocation:
    """Observatory from SITELAT / SITELONG (/ SITEELEV), else the OST."""
    if header is None:
        return OST_LOCATION
    try:
        lat = Angle(str(header["SITELAT"]).strip(), unit=u.deg)
        lon = Angle(str(header["SITELONG"]).strip(), unit=u.deg)
        height = float(header.get("SITEELEV", 0.0) or 0.0)
        return EarthLocation(lat=lat, lon=lon, height=height * u.m)
    except (KeyError, TypeError, ValueError):
        return OST_LOCATION


def _astropy_positions(body: str, times: Time, location: EarthLocation):
    from astropy.coordinates import get_body

    position = get_body(body, times, location)
    return np.asarray(position.ra.deg, dtype=float), np.asarray(position.dec.deg, dtype=float)


def parse_horizons_table(text: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``(jd, ra, dec)`` (degrees) of a Horizons observer table with
    ``QUANTITIES='1'`` (CSV, angles in degrees).

    Read by hand: the solar / lunar presence flags take two CSV fields when
    empty but one when set (``s``, ``m``), which shifts the columns (and
    astroquery's table for periodic comets). The JD is the second field, RA
    and Dec the last two. Raises ``ValueError`` with Horizons' message when
    there is no table (unknown or ambiguous name).
    """
    lines = text.splitlines()
    try:
        start = next(i for i, line in enumerate(lines) if line.strip() == "$$SOE")
        end = next(i for i, line in enumerate(lines) if line.strip() == "$$EOE")
    except StopIteration:
        message = [line.strip() for line in lines if line.strip() and not line.startswith("*")
                   and not line.startswith("API ")]
        raise ValueError(" ".join(message[:3])[:200] or "no ephemeris table") from None
    values = []
    for line in lines[start + 1:end]:
        fields = [field.strip() for field in line.split(",")]
        while fields and not fields[-1]:
            fields.pop()
        if len(fields) >= 4:
            values.append((float(fields[1]), float(fields[-2]), float(fields[-1])))
    if not values:
        raise ValueError("empty ephemeris table")
    array = np.array(values)
    return array[:, 0], array[:, 1], array[:, 2]


def _horizons_positions(designation: str, times: Time, location: EarthLocation):
    """Topocentric astrometric RA / Dec from JPL Horizons, interpolated to ``times``."""
    from astroquery.jplhorizons import Horizons

    span_min = max((times.max() - times.min()).to_value(u.min), 1.0)
    step_min = max(1, math.ceil(span_min / _HORIZONS_MAX_STEPS))
    start = (times.min() - 2 * step_min * u.min).iso[:16]
    stop = (times.max() + 2 * step_min * u.min).iso[:16]
    site = {"lon": round(float(location.lon.deg), 6), "lat": round(float(location.lat.deg), 6),
            "elevation": round(float(location.height.to_value(u.km)), 4)}
    comet = bool(_COMET.match(designation))
    designation = designation.strip()
    periodic = re.match(r"^(\d+[PD])/", designation, re.IGNORECASE)
    if periodic:
        designation = periodic.group(1)  # "2P/Encke": Horizons knows "2P"
    query = Horizons(id=designation, location=site,
                     epochs={"start": start, "stop": stop, "step": f"{step_min}m"},
                     id_type="designation" if comet else None)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        #   no cache: a broken answer (Horizons busy) would come back every run
        response = query.ephemerides_async(
            quantities="1", cache=False,
            **({"closest_apparition": True, "no_fragments": True} if comet else {}),
        )
    response.raise_for_status()
    jd, ra_deg, dec = parse_horizons_table(response.text)
    ra = np.unwrap(np.radians(ra_deg))
    ra_t = np.degrees(np.interp(times.jd, jd, ra)) % 360.0
    return ra_t, np.interp(times.jd, jd, dec)


def ephemeris_positions(name: str, times: Time, location: EarthLocation = OST_LOCATION,
                        *, indent: int = 2):
    """``(ra, dec)`` in degrees of ``name`` at ``times`` as seen from
    ``location``; ``None`` (with a warning) when no ephemeris is available
    (no network, Horizons down, unknown name). Never raises."""
    body = major_body(name)
    try:
        if body is not None:
            return _astropy_positions(body, times, location)
        return _horizons_positions(str(name), times, location)
    except Exception as exc:  # noqa: BLE001 — a missing ephemeris must not stop the run
        source = "astropy" if body is not None else "JPL Horizons"
        lines = [line.strip() for line in str(exc).splitlines() if line.strip()]
        terminal_output.print_to_terminal(
            f"No ephemeris for {name!r} from {source} ({lines[-1] if lines else type(exc).__name__}): "
            "no stack on the moving object, the star stack is written as usual.",
            indent=indent,
            style_name="WARNING",
        )
        return None


def _mid_jd(header: fits.Header) -> float:
    try:
        _start, mid = header_jd_start_mid(header)
        return float(mid)
    except (KeyError, TypeError, ValueError):
        return float("nan")


def object_offsets(
    paths: Sequence[str | Path],
    name: str,
    *,
    indent: int = 2,
) -> tuple[dict[str, tuple[float, float]], float] | None:
    """Pixel shifts ``(dx, dy)`` per aligned frame that put ``name`` where it is
    at the reference time (the mean mid-exposure), and that time (JD).

    The frames share the reference pixel grid and its WCS (aligned on the
    stars). ``None`` when the ephemeris or the WCS is missing.
    """
    headers = {str(p): fits.getheader(p) for p in paths}
    if not headers:
        return None
    jds = {p: _mid_jd(h) for p, h in headers.items()}
    usable = [p for p, jd in jds.items() if math.isfinite(jd)]
    first = headers[next(iter(headers))]
    grid = wcs_from_header(first).celestial
    if not usable or not grid.has_celestial:
        terminal_output.print_to_terminal(
            f"No observation times or no WCS of the aligned frames: no stack on {name!r}.",
            indent=indent, style_name="WARNING",
        )
        return None
    reference_jd = float(np.mean([jds[p] for p in usable]))
    times = Time([reference_jd] + [jds[p] for p in usable], format="jd", scale="utc")
    positions = ephemeris_positions(name, times, site_location(first), indent=indent)
    if positions is None:
        return None
    #   motion relative to the stars: the WCS maps the apparent positions,
    #   aberration and the like are common to stars and object over a night
    x, y = grid.all_world2pix(positions[0], positions[1], 0)
    offsets = {p: (float(x[0] - x[i + 1]), float(y[0] - y[i + 1])) for i, p in enumerate(usable)}
    return offsets, reference_jd


def translate_ccd(ccd: CCDData, dx: float, dy: float) -> CCDData:
    """``ccd`` shifted by ``(dx, dy)`` pixels: data bicubic (masked pixels
    filled first), uncertainty linear, mask nearest; uncovered pixels are NaN
    and masked."""
    shift = SimilarityTransform(translation=(-dx, -dy))  # output -> input
    shape = np.shape(ccd.data)
    source_mask = None if ccd.mask is None else np.asarray(ccd.mask, dtype=bool)
    data = warp(fill_masked_pixels(np.asarray(ccd.data, dtype=float), source_mask), shift,
                output_shape=shape, order=3, mode="constant", cval=np.nan, preserve_range=True)

    def linear(values: np.ndarray) -> np.ndarray:
        return warp(values, shift, output_shape=shape, order=1, mode="constant", cval=np.nan,
                    preserve_range=True)

    def nearest(values: np.ndarray) -> np.ndarray:
        return warp(values, shift, output_shape=shape, order=0, mode="constant", cval=0.0,
                    preserve_range=True)

    uncertainty = None
    if ccd.uncertainty is not None:
        uncertainty = StdDevUncertainty(resample_uncertainty(
            np.asarray(ccd.uncertainty.array, dtype=float), source_mask, linear, area_ratio=1.0))
    mask = ~np.isfinite(data)
    if uncertainty is not None:
        mask |= ~np.isfinite(uncertainty.array)
    warped_mask = resample_mask(source_mask, nearest)
    if warped_mask is not None:
        mask |= warped_mask
    return CCDData(data, mask=mask, uncertainty=uncertainty, meta=ccd.meta.copy(), unit=ccd.unit,
                   wcs=ccd.wcs)


def align_on_moving_object(
    aligned_dir: str | Path,
    files: Sequence[str],
    out_dir: str | Path,
    name: str,
    *,
    indent: int = 2,
) -> list[str]:
    """Write the frames ``files`` of ``aligned_dir`` (aligned on the stars),
    shifted onto ``name``, to ``out_dir``. Returns the names written (empty
    without an ephemeris)."""
    aligned_dir, out_dir = Path(aligned_dir), Path(out_dir)
    paths = [aligned_dir / f for f in files if (aligned_dir / f).is_file()]
    result = object_offsets(paths, name, indent=indent)
    if result is None:
        return []
    offsets, reference_jd = result
    out_dir.mkdir(parents=True, exist_ok=True)
    largest = max((math.hypot(*o) for o in offsets.values()), default=0.0)
    terminal_output.print_to_terminal(
        f"Stack on {name}: {len(offsets)} frame(s) shifted by up to {largest:.1f} px onto the "
        f"position at JD {reference_jd:.5f}",
        indent=indent,
    )
    written = []
    for path, (dx, dy) in offsets.items():
        ccd = CCDData.read(path)
        moved = translate_ccd(ccd, dx, dy)
        moved.meta[MOVING_OBJECT_KEY] = (str(name)[:68], "Frame shifted onto this moving object")
        moved.meta[MOVING_REFERENCE_KEY] = (round(reference_jd, 6), "JD of the object position")
        moved.meta["MOVDX"] = (round(dx, 3), "Shift onto the moving object [px]")
        moved.meta["MOVDY"] = (round(dy, 3), "Shift onto the moving object [px]")
        cast_like(moved, ccd)
        moved.write(out_dir / Path(path).name, overwrite=True)
        written.append(Path(path).name)
    return written


__all__ = [
    "MAJOR_BODIES",
    "MOVING_OBJECT_KEY",
    "MOVING_REFERENCE_KEY",
    "OST_LOCATION",
    "align_on_moving_object",
    "ephemeris_positions",
    "major_body",
    "object_offsets",
    "parse_horizons_table",
    "site_location",
    "translate_ccd",
]
