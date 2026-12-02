"""Stacks on a moving solar system object (planet, moon, minor planet, comet).

The frames are first aligned on the stars. Each aligned frame is then
shifted by the object's motion between its mid-exposure and a common
reference time (the mean mid-exposure of all frames, the same for every
filter, so the object lies on the same pixel in every filter stack). The
object and its moons come out sharp, the stars trail.

Positions: JPL Horizons (astroquery; needs the network), astrometric like
the star catalogues behind the WCS. Planets and the Moon fall back to
astropy's built-in ephemeris offline. When no ephemeris can be had the
object stack is skipped with a warning, the star stack stays.

The composite (:func:`composite_stack`) takes the object and its moons from
the object stack and the stars and sky from the star stack.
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
from astropy.stats import sigma_clipped_stats
from astropy.time import Time
from astropy.wcs import WCS
from scipy import ndimage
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

#: Horizons ids of the planets (centres, not system barycentres) and the Moon.
_HORIZONS_IDS = {"mercury": "199", "venus": "299", "moon": "301", "mars": "499",
                 "jupiter": "599", "saturn": "699", "uranus": "799", "neptune": "899",
                 "pluto": "999"}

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
    """Topocentric astrometric RA / Dec from astropy's built-in ephemeris
    (offline; a few arcsec off for the outer planets)."""
    from astropy.coordinates import ICRS, SphericalRepresentation, get_body

    #   get_body is GCRS: light time and annual aberration (up to 20"), which
    #   the catalogue WCS of the stars does not have. Astrometric = the
    #   barycentric position of the body minus that of the observer.
    target = get_body(body, times, location).transform_to(ICRS()).cartesian
    observer = location.get_gcrs(times).transform_to(ICRS()).cartesian
    direction = (target - observer).represent_as(SphericalRepresentation)
    return (np.asarray(direction.lon.deg, dtype=float),
            np.asarray(direction.lat.deg, dtype=float))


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
    """``(ra, dec)`` in degrees (astrometric, as the star catalogues) of
    ``name`` at ``times`` as seen from ``location``; ``None`` (with a
    warning) when no ephemeris is available (no network, Horizons down,
    unknown name). Never raises.

    JPL Horizons first; planets and the Moon fall back to astropy's built-in
    ephemeris (offline, a few arcsec off: good for the stacks, which only
    need the motion; the composite looks for the object around it).
    """
    body = major_body(name)
    designation = _HORIZONS_IDS.get(body, body) if body is not None else str(name)
    try:
        return _horizons_positions(designation, times, location)
    except Exception as exc:  # noqa: BLE001 — a missing ephemeris must not stop the run
        lines = [line.strip() for line in str(exc).splitlines() if line.strip()]
        reason = lines[-1] if lines else type(exc).__name__
    if body is not None:
        try:
            positions = _astropy_positions(body, times, location)
        except Exception as exc:  # noqa: BLE001
            lines = [line.strip() for line in str(exc).splitlines() if line.strip()]
            reason += f"; astropy: {lines[-1] if lines else type(exc).__name__}"
        else:
            terminal_output.print_to_terminal(
                f"JPL Horizons not reachable ({reason}): positions of {name} from astropy "
                "(offline, a few arcsec off; the stack on the object is not affected).",
                indent=indent,
            )
            return positions
    terminal_output.print_to_terminal(
        f"No ephemeris for {name!r} from JPL Horizons ({reason}): "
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
    grid: WCS | None = None,
    indent: int = 2,
) -> tuple[dict[str, tuple[float, float]], float, tuple[float, float]] | None:
    """Pixel shifts ``(dx, dy)`` per aligned frame that put ``name`` where it is
    at the reference time (the mean mid-exposure), that time (JD) and the
    object's pixel position (0-based) then.

    The frames share the reference pixel grid and its WCS (aligned on the
    stars): ``grid`` or that of the first frame. ``None`` when the ephemeris
    or the WCS is missing.
    """
    headers = {str(p): fits.getheader(p) for p in paths}
    if not headers:
        return None
    jds = {p: _mid_jd(h) for p, h in headers.items()}
    usable = [p for p, jd in jds.items() if math.isfinite(jd)]
    first = headers[next(iter(headers))]
    grid = (wcs_from_header(first) if grid is None else grid).celestial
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
    return offsets, reference_jd, (float(x[0]), float(y[0]))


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
    grid: WCS | None = None,
    indent: int = 2,
) -> list[str]:
    """Write the frames ``files`` of ``aligned_dir`` (aligned on the stars),
    shifted onto ``name``, to ``out_dir``. Returns the names written (empty
    without an ephemeris). ``grid``: the WCS of the common pixel grid when
    the frames carry none."""
    aligned_dir, out_dir = Path(aligned_dir), Path(out_dir)
    paths = [aligned_dir / f for f in files if (aligned_dir / f).is_file()]
    result = object_offsets(paths, name, grid=grid, indent=indent)
    if result is None:
        return []
    offsets, reference_jd, (px, py) = result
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
        moved.meta["MOVPX"] = (round(px + 1.0, 3), "Object x at MOVREFJD [FITS px]")
        moved.meta["MOVPY"] = (round(py + 1.0, 3), "Object y at MOVREFJD [FITS px]")
        cast_like(moved, ccd)
        moved.write(out_dir / Path(path).name, overwrite=True)
        written.append(Path(path).name)
    return written


#: Object stack keywords: the object at the reference time and at the first
#: and last mid-exposure, on the star-aligned grid (FITS pixels, 1-based).
TRACK_KEYS = ("MOVPX", "MOVPY", "MOVX1", "MOVY1", "MOVX2", "MOVY2")

#: Composite keyword (object from the object stack, the rest from the star stack).
COMPOSITE_KEY = "COMPOSIT"


def object_track(paths: Sequence[str | Path]) -> dict[str, tuple[float, str]] | None:
    """Header cards of the object's track from the shifted frames ``paths``
    (:data:`TRACK_KEYS` and the reference JD), ``None`` without track data."""
    entries = []
    reference_jd = None
    for path in paths:
        header = fits.getheader(path)
        try:
            entries.append((_mid_jd(header), float(header["MOVPX"]), float(header["MOVPY"]),
                            float(header["MOVDX"]), float(header["MOVDY"])))
        except (KeyError, TypeError, ValueError):
            continue
        reference_jd = header.get(MOVING_REFERENCE_KEY, reference_jd)
    entries = sorted(e for e in entries if math.isfinite(e[0]))
    if not entries:
        return None
    _jd, px, py, _dx, _dy = entries[0]
    first, last = entries[0], entries[-1]
    cards = {
        "MOVPX": (px, "Object x at MOVREFJD [FITS px]"),
        "MOVPY": (py, "Object y at MOVREFJD [FITS px]"),
        #   a frame shifted by d shows the object at p_ref - d on the star grid
        "MOVX1": (round(px - first[3], 3), "Object x at the first frame"),
        "MOVY1": (round(py - first[4], 3), "Object y at the first frame"),
        "MOVX2": (round(px - last[3], 3), "Object x at the last frame"),
        "MOVY2": (round(py - last[4], 3), "Object y at the last frame"),
    }
    if reference_jd is not None:
        cards[MOVING_REFERENCE_KEY] = (reference_jd, "JD of the object position")
    return cards


def mark_object_stack(path: str | Path, name: str,
                      track: dict[str, tuple[float, str]] | None) -> None:
    """Write the object name and its track into the object stack ``path``
    (the per-frame shifts of the first frame are removed)."""
    with fits.open(path, mode="update") as hdul:
        header = hdul[0].header
        header[MOVING_OBJECT_KEY] = (str(name)[:68], "Stacked on this moving object")
        for key in ("MOVDX", "MOVDY"):
            header.remove(key, ignore_missing=True, remove_all=True)
        for key, card in (track or {}).items():
            header[key] = card
        hdul.flush()


def _read_stack(path: str | Path) -> CCDData:
    try:
        return CCDData.read(path)
    except ValueError:  # no BUNIT
        return CCDData.read(path, unit="adu")


def _disk(radius: float) -> np.ndarray:
    r = max(int(math.ceil(radius)), 1)
    yy, xx = np.mgrid[-r:r + 1, -r:r + 1]
    return xx**2 + yy**2 <= radius**2


def _track_kernel(start: tuple[float, float], end: tuple[float, float]) -> np.ndarray:
    """Structuring element of the segment ``start`` - ``end`` (pixel offsets
    from the centre, x / y), which also holds the centre."""
    r = int(math.ceil(max(abs(v) for v in (*start, *end)))) + 1
    kernel = np.zeros((2 * r + 1, 2 * r + 1), dtype=bool)
    n = 2 * int(math.ceil(math.hypot(end[0] - start[0], end[1] - start[1]))) + 2
    t = np.linspace(0.0, 1.0, n)
    kernel[np.rint(start[1] + t * (end[1] - start[1])).astype(int) + r,
           np.rint(start[0] + t * (end[0] - start[0])).astype(int) + r] = True
    kernel[r, r] = True
    return kernel


def _max_over_offsets(data: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    """``out[q] = max(data[q + k])`` over the offsets ``k`` of ``kernel``
    (centred); outside the image ``-inf``."""
    r = kernel.shape[0] // 2
    out = np.full(data.shape, -np.inf, dtype=np.float32)
    ny, nx = data.shape
    for dy, dx in np.argwhere(kernel) - r:
        dst = (slice(max(-dy, 0), ny - max(dy, 0)), slice(max(-dx, 0), nx - max(dx, 0)))
        src = (slice(max(dy, 0), ny + min(dy, 0)), slice(max(dx, 0), nx + min(dx, 0)))
        np.maximum(out[dst], data[src], out=out[dst])
    return out


def _background(data: np.ndarray) -> tuple[float, float]:
    """Sky level and noise (sigma-clipped, on a sub-sample of large images)."""
    step = max(1, int(math.sqrt(data.size / 2.0e6)))
    sample = data[::step, ::step]
    _mean, median, std = sigma_clipped_stats(sample[np.isfinite(sample)], sigma=3.0, maxiters=5)
    return float(median), float(std)


def _slice(box: tuple[slice, slice], pad: int, shape: tuple[int, ...]) -> tuple[slice, slice]:
    return tuple(slice(max(b.start - pad, 0), min(b.stop + pad, n))
                 for b, n in zip(box, shape, strict=True))


def composite_region(
    star: np.ndarray,
    obj: np.ndarray,
    track: Sequence[float],
    fwhm: float,
    *,
    detection_sigma: float = 5.0,
    sharpness: float = 1.3,
) -> tuple[np.ndarray, int]:
    """Pixels to take from the object stack and the number of co-moving
    sources found.

    ``track`` = (px, py, x1, y1, x2, y2), 0-based: the object at the
    reference time and at the first / last frame on the star grid. The
    sources of the object stack that are brighter there than anywhere along
    the track in the star stack (the target, its moons) are taken with the
    trail they leave in the star stack, plus a margin of one FWHM. A star
    is sharp somewhere along its track in the star stack and stays out,
    also when the frames of one filter are not centred on the reference
    time (then it is displaced in the object stack, not only trailed).
    Sources closer than the track length plus 2 FWHM to the edge or to
    uncovered pixels are left out (fewer frames there). The target itself (the brightest source within
    ``max(4 FWHM, 15 px)`` of the predicted position, else that position) is
    always taken.
    """
    px, py, x1, y1, x2, y2 = (float(v) for v in track)
    sigma = max(fwhm, 1.0) / 2.3548
    smooth_obj = ndimage.gaussian_filter(np.nan_to_num(obj).astype(np.float32), sigma)
    smooth_star = ndimage.gaussian_filter(np.nan_to_num(star).astype(np.float32), sigma)
    sky_obj, noise_obj = _background(smooth_obj)
    sky_star, _noise_star = _background(smooth_star)
    labels, n_labels = ndimage.label(smooth_obj > sky_obj + 3.0 * noise_obj)
    boxes = ndimage.find_objects(labels)
    index = np.arange(1, n_labels + 1)
    kernel = _track_kernel((x1 - px, y1 - py), (x2 - px, y2 - py))
    if n_labels:
        peak_obj = ndimage.maximum(smooth_obj, labels, index) - sky_obj
        #   a fixed star at s lies in the object stack at s + (p_ref - p_t):
        #   look for it in the star stack along the track from each pixel of
        #   the source (in one filter the frames need not be centred on the
        #   reference time, its stars are then displaced, not only trailed)
        star_on_track = _max_over_offsets(smooth_star, kernel)
        peak_star = ndimage.maximum(star_on_track, labels, index) - sky_star
        del star_on_track
        #   not near the edge or uncovered pixels: there the object stack has
        #   fewer frames (the shift), more noise and edge artefacts
        covered = np.pad(np.isfinite(obj) & np.isfinite(star), 1, constant_values=False)
        distance = ndimage.distance_transform_edt(covered)[1:-1, 1:-1]
        band = kernel.shape[0] // 2 + 2.0 * max(fwhm, 1.0)
        peaks = ndimage.maximum_position(smooth_obj, labels, index)
        inner = np.array([distance[y, x] > band for y, x in peaks], dtype=bool)
        del distance
        comoving = (inner & (peak_obj > detection_sigma * noise_obj)
                    & (peak_obj > sharpness * peak_star))
    else:
        comoving = np.zeros(0, dtype=bool)
    iy, ix = int(round(py)), int(round(px))
    inside = 0 <= iy < obj.shape[0] and 0 <= ix < obj.shape[1]
    if inside and n_labels:
        #   the target: the brightest source near the predicted position
        #   (the offline ephemeris of the planets is a few arcsec off)
        search = max(4.0 * fwhm, 15.0)
        box = _slice((slice(iy, iy + 1), slice(ix, ix + 1)), int(math.ceil(search)), obj.shape)
        yy, xx = np.mgrid[box]
        near = labels[box][(xx - px) ** 2 + (yy - py) ** 2 <= search**2]
        candidates = np.unique(near[near > 0])
        if candidates.size:
            target = int(candidates[np.argmax(peak_obj[candidates - 1])])
            comoving[target - 1] = True
            target_box = boxes[target - 1]
            local = np.where(labels[target_box] == target, smooth_obj[target_box], -np.inf)
            ty, tx = np.unravel_index(np.argmax(local), local.shape)
            iy, ix = int(ty + target_box[0].start), int(tx + target_box[1].start)
    margin = _disk(max(fwhm, 1.0))
    pad = kernel.shape[0] // 2 + margin.shape[0] // 2 + 2
    region = np.zeros(obj.shape, dtype=bool)
    for label in index[comoving]:
        box = _slice(boxes[label - 1], pad, obj.shape)
        footprint = labels[box] == label
        region[box] |= ndimage.binary_dilation(
            ndimage.binary_dilation(footprint, structure=kernel), structure=margin)
    if inside:  # the target, also when too faint to be detected
        r = int(math.ceil(2.0 * max(fwhm, 1.0)))
        box = _slice((slice(iy, iy + 1), slice(ix, ix + 1)), r + pad, obj.shape)
        local = np.zeros(region[box].shape, dtype=bool)
        local[iy - box[0].start, ix - box[1].start] = True
        local = ndimage.binary_dilation(local, structure=_disk(2.0 * max(fwhm, 1.0)))
        region[box] |= ndimage.binary_dilation(local, structure=kernel)
    return region, int(np.count_nonzero(comoving))


def _header_fwhm(*headers: fits.Header) -> float:
    for header in headers:
        for key in ("FWHMMED", "FWHM"):
            try:
                value = float(header[key])
            except (KeyError, TypeError, ValueError):
                continue
            if math.isfinite(value) and value > 0:
                return value
    return 4.0


def composite_stack(
    star_path: str | Path,
    object_path: str | Path,
    out_path: str | Path,
    *,
    detection_sigma: float = 5.0,
    sharpness: float = 1.3,
    indent: int = 2,
) -> Path | None:
    """Composite of a moving object: the object (and its moons) from the
    stack on the object, stars and sky from the star stack.

    Both stacks share the star-aligned grid. The object stack must carry
    the track (:data:`TRACK_KEYS`). The seam is
    feathered over about one FWHM and the sky of the object stack matched to
    the star stack around it. Returns the written path or ``None`` (warning).
    """
    star, obj = _read_stack(star_path), _read_stack(object_path)
    try:
        track = [float(obj.header[k]) - 1.0 for k in TRACK_KEYS]
    except (KeyError, TypeError, ValueError):
        terminal_output.print_to_terminal(
            f"{Path(object_path).name}: no object track in the header (stacked with an "
            "older ost_photometry); stack again for a composite.",
            indent=indent, style_name="WARNING",
        )
        return None
    if np.shape(star.data) != np.shape(obj.data):
        terminal_output.print_to_terminal(
            f"{Path(object_path).name}: star and object stack differ in size, no composite.",
            indent=indent, style_name="WARNING",
        )
        return None
    fwhm = _header_fwhm(obj.header, star.header)
    star_data = np.asarray(star.data, dtype=np.float32)
    obj_data = np.asarray(obj.data, dtype=np.float32)
    region, n_sources = composite_region(star_data, obj_data, track, fwhm,
                                         detection_sigma=detection_sigma, sharpness=sharpness)
    data = np.array(star_data, copy=True)
    uncertainty = (None if star.uncertainty is None
                   else np.array(star.uncertainty.array, dtype=np.float32, copy=True))
    mask = None if star.mask is None else np.array(star.mask, dtype=bool, copy=True)
    offset = 0.0
    box = ndimage.find_objects(region.astype(np.int8))
    if box and box[0] is not None:
        feather = max(fwhm, 1.0)
        box = _slice(box[0], int(math.ceil(6.0 * feather)) + 2, region.shape)
        core = region[box]
        wide = ndimage.binary_dilation(core, structure=_disk(2.0 * feather))
        weight = ndimage.gaussian_filter(wide.astype(np.float32), feather)
        weight[core] = 1.0
        o, s = obj_data[box], star_data[box]
        o_ok = np.isfinite(o) if obj.mask is None else np.isfinite(o) & ~np.asarray(obj.mask)[box]
        weight[~o_ok] = 0.0
        weight[o_ok & ~np.isfinite(s)] = 1.0
        #   sky of the object stack matched to the star stack around the seam
        ring = ndimage.binary_dilation(wide, structure=_disk(3.0 * feather)) & ~wide & o_ok
        ring &= np.isfinite(s)
        sources = ndimage.gaussian_filter(np.nan_to_num(o), feather / 2.3548)
        sky, noise = _background(sources)
        ring &= sources < sky + 3.0 * noise
        if np.count_nonzero(ring) >= 25:
            offset = float(np.median(o[ring] - s[ring]))
        else:
            offset = _background(obj_data)[0] - _background(star_data)[0]
        data[box] = np.where(weight > 0, weight * (np.nan_to_num(o) - offset)
                             + (1.0 - weight) * np.nan_to_num(s), s)
        if uncertainty is not None and obj.uncertainty is not None:
            uo = np.asarray(obj.uncertainty.array, dtype=np.float32)[box]
            uncertainty[box] = np.where(weight > 0, weight * np.nan_to_num(uo)
                                        + (1.0 - weight) * uncertainty[box], uncertainty[box])
        if mask is not None and obj.mask is not None:
            mask[box] = np.where(weight > 0.5, np.asarray(obj.mask, dtype=bool)[box], mask[box])
    header = star.header.copy()
    for key in (MOVING_OBJECT_KEY, MOVING_REFERENCE_KEY, *TRACK_KEYS):
        if key in obj.header:
            header[key] = (obj.header[key], obj.header.comments[key])
    header[COMPOSITE_KEY] = (True, "Object: object stack, stars: star stack")
    header["COMPOBJ"] = (Path(object_path).name[:60], "Object stack used")
    header["COMPOFF"] = (round(offset, 6), "Sky offset taken off the object stack")
    header["COMPNSRC"] = (n_sources, "Co-moving sources from the object stack")
    header["COMPAREA"] = (int(np.count_nonzero(region)), "Pixels from the object stack")
    result = CCDData(data, unit=star.unit, meta=header, mask=mask, wcs=star.wcs,
                     uncertainty=None if uncertainty is None else StdDevUncertainty(uncertainty))
    cast_like(result, star)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    result.write(out_path, overwrite=True)
    return out_path


__all__ = [
    "COMPOSITE_KEY",
    "MAJOR_BODIES",
    "MOVING_OBJECT_KEY",
    "MOVING_REFERENCE_KEY",
    "OST_LOCATION",
    "TRACK_KEYS",
    "align_on_moving_object",
    "composite_region",
    "composite_stack",
    "ephemeris_positions",
    "major_body",
    "mark_object_stack",
    "object_offsets",
    "object_track",
    "parse_horizons_table",
    "site_location",
    "translate_ccd",
]
