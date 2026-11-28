"""WCS (World Coordinate System) determination utilities."""

from __future__ import annotations

import math
import shlex
import shutil
import subprocess
import tempfile
import time
from pathlib import Path
from typing import TYPE_CHECKING

import astropy.units as u
import numpy as np
from astropy import wcs
from astropy.coordinates import SkyCoord
from astropy.io import fits

from . import checks, style, terminal_output
from .fits_headers import update_path, wcs_from_header
from .output_layout import work_dir

if TYPE_CHECKING:
    from .image import Image  # noqa: F401

_ASTAP_UINT16_MAX = 60000

#: Seconds before an ASTAP run is aborted (a frame without a solution can
#: otherwise search for many minutes).
ASTAP_TIMEOUT_SECONDS = 300

#: Search radius in degrees when no pointing hint is available (blind solve).
ASTAP_BLIND_RADIUS_DEG = 180.0


def _astap_field_of_view_degrees(image: Image) -> float:
    """Return the image height in degrees for ASTAP's ``-fov`` option."""
    if image.field_of_view_y is not None:
        return image.field_of_view_y / 60.0

    if image.field_of_view_x is not None:
        terminal_output.print_to_terminal(
            "WARNING: field_of_view_y not available; using field_of_view_x "
            "for ASTAP.",
            style_name="WARNING",
            indent=2,
        )
        return image.field_of_view_x / 60.0

    raise RuntimeError(
        f"{style.Bcolors.FAIL}Field of view could not be determined for "
        f"ASTAP -> EXIT{style.Bcolors.ENDC}"
    )


def _needs_astap_preprocessing(data: np.ndarray, bitpix: int) -> bool:
    """Return whether the FITS data should be converted for ASTAP."""
    if bitpix in (-32, -64):
        return True
    if np.issubdtype(data.dtype, np.floating):
        return True
    if not np.all(np.isfinite(data)):
        return True
    return bool(np.any(data < 0))


#: Stretch of the ASTAP copy: asinh with this softening (in sky σ), sky
#: noise down to this many σ below the sky kept, top at this ADU.
_ASTAP_STRETCH_SIGMA = 3.0
_ASTAP_STRETCH_FLOOR_SIGMA = 5.0
_ASTAP_COPY_TOP = 60000.0


#: Stretches of the ASTAP copy, tried in this order (see :func:`_solve_with_astap`).
ASTAP_STRETCHES = ("linear", "asinh")


def _scale_image_for_astap(
    data: np.ndarray, mask: np.ndarray | None = None, stretch: str = "linear"
) -> np.ndarray:
    """Convert image data to unsigned 16-bit values suitable for ASTAP.

    ``linear``: from the sky (5th percentile) to the brightest star. Deep
    stacks (dynamic range > 10⁵ σ) end up with the sky noise at 1-2 ADU and
    ASTAP finds no stars ("will use mean value 2 as background").

    ``asinh``: asinh stretch in units of the sky noise: the noise spans
    hundreds of ADU and the brightest star still fits below 65535; the sky
    sits on a pedestal, so negative noise is not cut off. It solves the deep
    stacks but not every stack in poor seeing (NGC 7789, FWHM 11 px), which
    the linear copy solves; hence both are tried, linear first.

    Both are monotonic, so the brightness order of the stars (ASTAP's quads)
    is kept and no core is clipped. Masked pixels (``mask`` True) are set to
    the sky, and the top of the scale is the brightest *extended* signal
    (:func:`_robust_peak`): a single hot pixel (e.g. a dead flat pixel at
    10⁹) would otherwise set it.
    """
    if stretch == "linear":
        return _scale_linear_for_astap(data, mask)
    if stretch != "asinh":
        raise ValueError(f"unknown ASTAP stretch {stretch!r}")
    clean = np.nan_to_num(np.asarray(data, dtype=np.float64))
    clean = np.where(np.isfinite(clean), clean, 0.0)
    good = np.ones(clean.shape, dtype=bool)
    if mask is not None and np.shape(mask) == clean.shape:
        good = ~np.asarray(mask, dtype=bool)
    values = clean[good]
    if values.size == 0:
        raise RuntimeError(
            f"{style.Bcolors.FAIL}Image contains no usable pixels; "
            f"ASTAP preprocessing failed -> EXIT{style.Bcolors.ENDC}"
        )
    sample = values[:: max(1, values.size // 1_000_000)]
    sky = float(np.median(sample))
    sigma = 1.4826 * float(np.median(np.abs(sample - sky)))
    clean = np.where(good, clean, sky)
    peak = _robust_peak(clean - sky)
    if not np.isfinite(sigma) or sigma <= 0:
        sigma = peak / 1000.0 if peak > 0 else 0.0
    if peak <= 0 or sigma <= 0:
        raise RuntimeError(
            f"{style.Bcolors.FAIL}Image contains no usable signal after "
            f"ASTAP preprocessing -> EXIT{style.Bcolors.ENDC}"
        )
    soft = _ASTAP_STRETCH_SIGMA * sigma
    low = np.arcsinh(-_ASTAP_STRETCH_FLOOR_SIGMA * sigma / soft)
    high = np.arcsinh(peak / soft)
    stretched = (np.arcsinh((clean - sky) / soft) - low) / (high - low) * _ASTAP_COPY_TOP
    return np.clip(stretched, 0.0, _ASTAP_COPY_TOP).astype(np.uint16)


def _scale_linear_for_astap(data: np.ndarray, mask: np.ndarray | None) -> np.ndarray:
    """Linear 16-bit copy (see :func:`_scale_image_for_astap`)."""
    clean = np.nan_to_num(np.asarray(data, dtype=np.float64))
    clean = np.where(np.isfinite(clean), clean, 0.0)
    good = np.ones(clean.shape, dtype=bool)
    if mask is not None and np.shape(mask) == clean.shape:
        good = ~np.asarray(mask, dtype=bool)
    positive = clean[good & (clean > 0)]
    if positive.size == 0:
        raise RuntimeError(
            f"{style.Bcolors.FAIL}Image contains no positive pixels; "
            f"ASTAP preprocessing failed -> EXIT{style.Bcolors.ENDC}"
        )
    background = float(np.percentile(positive, 5)) if positive.size > 10 else 0.0
    clean = np.where(good, clean, background)
    scaled = np.clip(clean - background, 0, None)
    maximum = _robust_peak(scaled)
    if maximum <= 0:
        maximum = float(scaled.max())
    if maximum <= 0:
        raise RuntimeError(
            f"{style.Bcolors.FAIL}Image contains no usable signal after "
            f"ASTAP preprocessing -> EXIT{style.Bcolors.ENDC}"
        )
    scaled = np.minimum(scaled, maximum)
    return (scaled / maximum * _ASTAP_UINT16_MAX).astype(np.uint16)


def _robust_peak(data: np.ndarray, n_brightest: int = 2000) -> float:
    """Largest 3×3 median among the brightest pixels.

    A single hot pixel has a low 3×3 median, a star core a high one, so the
    result is the peak of the brightest real source.
    """
    flat = data.ravel()
    n = min(int(n_brightest), flat.size)
    if n == 0:
        return 0.0
    idx = np.argpartition(flat, flat.size - n)[flat.size - n:]
    ys, xs = np.unravel_index(idx, data.shape)
    padded = np.pad(data, 1, mode="edge")
    windows = np.stack([padded[ys + dy, xs + dx] for dy in range(3) for dx in range(3)])
    return float(np.median(windows, axis=0).max())


def _prepare_astap_fits(source_path: Path, working_dir: Path, stretch: str = "linear") -> tuple[Path, bool]:
    """
    Return an ASTAP-compatible FITS path.

    Calibrated or stacked images are written as a temporary unsigned 16-bit
    copy when required. The boolean indicates whether a temporary file was
    created and should be removed afterwards.
    """
    checks.check_output_directories(working_dir)

    with fits.open(source_path) as hdul:
        data = hdul[0].data
        if data is None:
            raise RuntimeError(
                f"{style.Bcolors.FAIL}FITS file contains no image data: "
                f"{source_path}{style.Bcolors.ENDC}"
            )

        bitpix = int(hdul[0].header.get("BITPIX", 0))
        if not _needs_astap_preprocessing(data, bitpix):
            return source_path, False

        header = hdul[0].header.copy()
        _strip_wcs_keywords(header)
        mask = hdul["MASK"].data if "MASK" in hdul else None
        astap_data = _scale_image_for_astap(data, mask, stretch)

    for keyword in ("BZERO", "BSCALE", "BLANK"):
        if keyword in header:
            del header[keyword]

    header["BITPIX"] = 16
    header.add_history(
        "Temporary unsigned 16-bit copy for ASTAP plate solving.",
        before=0,
    )

    temp_file = tempfile.NamedTemporaryFile(
        prefix=f"{source_path.stem}_astap_",
        suffix=".fit",
        dir=working_dir,
        delete=False,
    )
    temp_path = Path(temp_file.name)
    temp_file.close()
    fits.writeto(temp_path, astap_data, header, overwrite=True)
    return temp_path, True


_WCS_KEYWORDS_SINGLE = frozenset(
    {
        "RADESYS",
        "EQUINOX",
        "LONPOLE",
        "LATPOLE",
        "WCSAXES",
        "WCSNAME",
        "A_ORDER",
        "B_ORDER",
        "AP_ORDER",
        "BP_ORDER",
    }
)

_WCS_KEYWORD_PREFIXES = (
    "CTYPE",
    "CRVAL",
    "CRPIX",
    "CDELT",
    "CROTA",
    "CUNIT",
    "PC",
    "CD",
    "PV",
    "A_",
    "B_",
    "AP_",
    "BP_",
)


def _is_wcs_header_keyword(keyword: str) -> bool:
    """Return whether a FITS keyword belongs to the celestial WCS."""
    key = keyword.upper()
    if key in _WCS_KEYWORDS_SINGLE:
        return True
    return any(key.startswith(prefix) for prefix in _WCS_KEYWORD_PREFIXES)


def _strip_wcs_keywords(header: fits.Header) -> None:
    """Remove existing WCS keywords before writing a new solution."""
    remove_keys = [key for key in header if _is_wcs_header_keyword(key)]
    for key in remove_keys:
        del header[key]


def _collect_wcs_header_cards(header: fits.Header) -> fits.Header:
    """Return the WCS cards from ``header`` in their original order."""
    cards = [card for card in header.cards if _is_wcs_header_keyword(card.keyword)]
    return fits.Header(cards)


def wcs_maps_distinct_sky_positions(
    wcs_obj: wcs.WCS,
    shape_xy: tuple[int, int],
    min_corner_separation_arcsec: float = 30.0,
) -> bool:
    """Return whether opposite image corners map to distinct sky positions."""
    nx, ny = shape_xy
    if nx < 2 or ny < 2:
        return False

    try:
        corner_a = SkyCoord.from_pixel(0, 0, wcs_obj)
        corner_b = SkyCoord.from_pixel(nx - 1, ny - 1, wcs_obj)
    except Exception:
        return False

    return corner_a.separation(corner_b).arcsec > min_corner_separation_arcsec


_wcs_maps_distinct_sky_positions = wcs_maps_distinct_sky_positions


def _apply_wcs_to_fits(
    target_path: Path,
    solved_wcs: wcs.WCS,
    solved_header: fits.Header | None = None,
    image_shape: tuple[int, int] | None = None,
) -> wcs.WCS:
    """Write an ASTAP WCS solution to ``target_path`` and reload it."""
    if solved_header is not None:
        wcs_header = _collect_wcs_header_cards(solved_header)
    else:
        wcs_header = solved_wcs.to_header(relax=True)

    target_path = update_path(target_path)
    with fits.open(target_path, mode="update") as hdul:
        if image_shape is None and hdul[0].data is not None:
            ny, nx = hdul[0].data.shape
            image_shape = (nx, ny)
        _strip_wcs_keywords(hdul[0].header)
        hdul[0].header.update(wcs_header)
        hdul.flush()

    with fits.open(target_path) as hdul:
        reloaded_wcs = wcs_from_header(hdul[0].header)
        if image_shape is None and hdul[0].data is not None:
            ny, nx = hdul[0].data.shape
            image_shape = (nx, ny)

    if image_shape is not None and not wcs_maps_distinct_sky_positions(
        reloaded_wcs,
        image_shape,
    ):
        raise RuntimeError(
            f"{style.Bcolors.FAIL}WCS written to {target_path} is invalid: "
            f"image corners map to the same sky position."
            f"{style.Bcolors.ENDC}"
        )

    return reloaded_wcs


def persist_wcs_to_fits(image: Image) -> wcs.WCS:
    """Write the in-memory WCS of ``image`` to its FITS file."""
    if image.wcs is None:
        raise RuntimeError(
            f"{style.Bcolors.FAIL}No WCS available for image "
            f"{image.path}{style.Bcolors.ENDC}"
        )

    nx, ny = _image_shape_xy(image)
    derived_wcs = _apply_wcs_to_fits(
        Path(image.path),
        image.wcs,
        image_shape=(nx, ny),
    )
    image.wcs = derived_wcs
    sync_image_coordinates_from_wcs(image, derived_wcs)
    return derived_wcs


def sync_image_coordinates_from_wcs(image: Image, derived_wcs: wcs.WCS) -> None:
    """Align the image sky center and pixel scale with the solved WCS."""
    image.coordinates_image_center = SkyCoord(
        ra=derived_wcs.wcs.crval[0] * u.deg,
        dec=derived_wcs.wcs.crval[1] * u.deg,
        frame="icrs",
    )
    if derived_wcs.has_celestial:
        from astropy.wcs.utils import proj_plane_pixel_scales

        scale = float(np.mean(np.abs(proj_plane_pixel_scales(derived_wcs.celestial)) * 3600.0))
        if np.isfinite(scale) and scale > 0.0:
            image.pixel_scale = scale


def _sync_image_coordinates_from_wcs(image: Image, derived_wcs: wcs.WCS) -> None:
    sync_image_coordinates_from_wcs(image, derived_wcs)


def _image_shape_xy(image: Image) -> tuple[int, int]:
    """``(NAXIS1, NAXIS2)`` of the image file, independent of ``get_shape``.

    ``Image.get_shape`` returns the numpy order for an open CCD but the
    header order otherwise; reading the header avoids the ambiguity.
    """
    header = image.get_header()
    return int(header.get("NAXIS1", 0)), int(header.get("NAXIS2", 0))


def _header_has_pointing(header: fits.Header) -> bool:
    """True if the header carries a real pointing (not a default placeholder)."""
    return bool(str(header.get("OBJCTRA", "")).strip()) and bool(
        str(header.get("OBJCTDEC", "")).strip()
    )


def _degrees(value: object, unit) -> float | None:
    """A header angle in degrees: a number (already degrees) or sexagesimal
    text in ``unit`` (hours for RA)."""
    text = str(value).strip()
    if not text:
        return None
    try:
        number = float(text)
    except ValueError:
        try:
            from astropy.coordinates import Angle

            number = float(Angle(text, unit=unit).deg)
        except (ValueError, TypeError):
            return None
    return number if math.isfinite(number) else None


def pointing_from_header(header: fits.Header) -> tuple[float, float] | None:
    """Pointing (RA, Dec in degrees) from ``OBJCTRA``/``OBJCTDEC``, else
    ``RA``/``DEC`` (degrees or sexagesimal), else the centre of a celestial
    WCS (``CRVAL1``/``CRVAL2``). ``None`` without any."""
    for ra_key, dec_key in (("OBJCTRA", "OBJCTDEC"), ("RA", "DEC")):
        if ra_key in header and dec_key in header:
            if ra_key == "OBJCTRA" and not _header_has_pointing(header):
                continue
            ra = _degrees(header[ra_key], u.hourangle)
            dec = _degrees(header[dec_key], u.deg)
            if ra is not None and dec is not None and -90.0 <= dec <= 90.0:
                return ra % 360.0, dec
    if str(header.get("CTYPE1", "")).upper().startswith("RA") and "CRVAL1" in header:
        ra = _degrees(header["CRVAL1"], u.deg)
        dec = _degrees(header.get("CRVAL2", ""), u.deg)
        if ra is not None and dec is not None and -90.0 <= dec <= 90.0:
            return ra % 360.0, dec
    return None


def _astap_search_hint_arguments(image: Image) -> list[str]:
    """Return optional ASTAP search-center arguments from the image header
    (:func:`pointing_from_header`).

    ``Image`` falls back to RA = Dec = 0 when ``OBJCTRA``/``OBJCTDEC`` are
    missing; passing that placeholder to ASTAP with a 3 degree radius makes
    the solve fail. Without a real pointing no hint is returned and the
    caller widens the search radius instead.
    """
    pointing = pointing_from_header(image.get_header())
    if pointing is None:
        return []
    return astap_pointing_arguments(*pointing)


def astap_pointing_arguments(ra_deg: float | None, dec_deg: float | None) -> list[str]:
    """ASTAP ``-ra`` (hours) / ``-spd`` (south pole distance) arguments."""
    if ra_deg is None or dec_deg is None:
        return []
    if not (math.isfinite(ra_deg) and math.isfinite(dec_deg)):
        return []
    return [
        "-ra",
        f"{(ra_deg % 360.0) / 15.0:.10g}",
        "-spd",
        f"{dec_deg + 90.0:.10g}",
    ]


def astap_command(
    path: str | Path,
    *,
    fov_deg: float | None,
    ra_deg: float | None = None,
    dec_deg: float | None = None,
    radius_deg: float = 3.0,
    update: bool = True,
) -> list[str]:
    """Build the ``astap_cli`` command line.

    Without a pointing hint the search radius is widened to
    :data:`ASTAP_BLIND_RADIUS_DEG` (blind solve). ``fov_deg=None`` or ``0``
    lets ASTAP take the field of view from the header.
    """
    hint = astap_pointing_arguments(ra_deg, dec_deg)
    radius = float(radius_deg) if hint else ASTAP_BLIND_RADIUS_DEG
    fov = 0.0 if fov_deg is None or not math.isfinite(fov_deg) else float(fov_deg)
    cmd = [
        "astap_cli",
        "-f",
        str(path),
        "-r",
        f"{radius:.10g}",
        "-fov",
        f"{fov:.10g}",
        *hint,
    ]
    if update:
        cmd.append("-update")
    return cmd


def _run_astap(cmd: list[str], timeout: float | None) -> subprocess.CompletedProcess:
    """Run ASTAP; a timeout is reported like an unsolved frame."""
    try:
        return subprocess.run(
            cmd,
            shell=False,
            text=True,
            capture_output=True,
            timeout=timeout,
        )
    except subprocess.TimeoutExpired as exc:
        return subprocess.CompletedProcess(
            cmd,
            returncode=-1,
            stdout=(exc.stdout or "") if isinstance(exc.stdout, str) else "",
            stderr=f"ASTAP timed out after {timeout} s",
        )


def _astap_solved(result: subprocess.CompletedProcess) -> bool:
    return result.returncode == 0 and "Solution found:" in (result.stdout or "")


#: ``-s`` (number of image stars) for the retries after a failed solve.
ASTAP_FALLBACK_MAX_STARS = (100, 50)


#: A solution whose two axes differ by more than this in scale (fraction)
#: or rotation (degrees) is a wrong match of few stars, not a solution.
ASTAP_MAX_AXIS_SCALE_DIFFERENCE = 2e-3
ASTAP_MAX_AXIS_ROTATION_DIFFERENCE = 0.1


def _astap_solution_plausible(fits_path: str) -> bool:
    """Both axes of the solution in ``fits_path`` agree in scale and rotation."""
    try:
        header = fits.getheader(fits_path)
        c1, c2 = abs(float(header["CDELT1"])), abs(float(header["CDELT2"]))
        r1, r2 = float(header["CROTA1"]), float(header["CROTA2"])
    except (KeyError, TypeError, ValueError, OSError):
        return True  # nothing to check: keep ASTAP's verdict
    rotation = abs((r1 - r2 + 180.0) % 360.0 - 180.0)
    scale = abs(c1 - c2) / max(c1, c2) if max(c1, c2) > 0 else 0.0
    return scale <= ASTAP_MAX_AXIS_SCALE_DIFFERENCE and rotation <= ASTAP_MAX_AXIS_ROTATION_DIFFERENCE


def _run_astap_solve(cmd: list[str], timeout: float | None) -> subprocess.CompletedProcess:
    """Run an ASTAP solve; when it fails, retry with fewer, brighter stars.

    A deep stack holds many stars fainter than ASTAP's database (D80): with
    the default 500 image stars most quads are built from them and none
    match ("No solution found"), while the 100 brightest solve at once
    (NGC 7789 stacks of 20-50 frames). Every solution must pass
    :func:`_astap_solution_plausible`: with 50 stars ASTAP accepted a skewed
    match (axes 0.6 % apart in scale, 0.3° in rotation) that put stars of
    the two filters 10 px apart at the image edges. A solve that never
    passes is reported as not solved.
    """
    path = cmd[cmd.index("-f") + 1] if "-f" in cmd else None

    def _ok(result: subprocess.CompletedProcess) -> bool:
        return _astap_solved(result) and (path is None or _astap_solution_plausible(path))

    attempts = [cmd] if "-s" in cmd else [cmd, *([*cmd, "-s", str(n)] for n in ASTAP_FALLBACK_MAX_STARS)]
    result = None
    for attempt in attempts:
        result = _run_astap(attempt, timeout)
        if _ok(result):
            return result
    if result is not None and _astap_solved(result):
        return subprocess.CompletedProcess(
            result.args, 1, stdout=(result.stdout or "") + "\nSolution rejected: axes differ in scale or rotation.",
            stderr=result.stderr,
        )
    return result


#: Files ASTAP writes next to the image it solves: ``-update`` keeps the
#: original as ``.bak`` (a full copy), plus ``.ini`` and ``.wcs``.
ASTAP_SIDE_FILE_SUFFIXES = (".bak", ".ini", ".wcs")


def _remove_astap_side_files(path: Path, *, since: float | None = None) -> None:
    """Delete ASTAP's side files of ``path``; with ``since`` only those
    written after that time (an image solved in place: never older files of
    the same name)."""
    for suffix in ASTAP_SIDE_FILE_SUFFIXES:
        side = path.with_suffix(suffix)
        try:
            if since is None or side.stat().st_mtime >= since - 1.0:
                side.unlink()
        except FileNotFoundError:
            continue


def _solve_with_astap(
    source_path: Path,
    working_dir: Path,
    build_cmd,
    timeout: float | None,
) -> tuple[subprocess.CompletedProcess | None, Path | None, bool, list[str]]:
    """Solve ``source_path``, trying the copy stretches of
    :data:`ASTAP_STRETCHES` in turn (each with the star-count fallback and
    the plausibility check of :func:`_run_astap_solve`).

    ``build_cmd(path)`` returns the ASTAP command for a prepared file. A
    file ASTAP can read directly (raw 16-bit) is solved once, in place.
    Returns ``(result, solved path or None, path is temporary, last
    command)``; a temporary copy that did not solve is removed.
    """
    result, cmd = None, []
    #   in place (raw 16-bit): ASTAP rewrites the file; through a link that
    #   would leave a copy in place of the link
    source_path = update_path(source_path)
    for stretch in ASTAP_STRETCHES:
        path, is_temporary = _prepare_astap_fits(source_path, working_dir, stretch)
        if not is_temporary:
            with fits.open(path, mode="update") as hdul:
                _strip_wcs_keywords(hdul[0].header)
                hdul.flush()
        cmd = build_cmd(path)
        started = time.time()
        result = _run_astap_solve(cmd, timeout)
        _remove_astap_side_files(path, since=None if is_temporary else started)
        if _astap_solved(result):
            return result, path, is_temporary, cmd
        if not is_temporary:
            break
        path.unlink(missing_ok=True)
    return result, None, False, cmd


def solve_astap_copy(
    path: str | Path,
    *,
    work_dir: str | Path,
    fov_deg: float | None = None,
    ra_deg: float | None = None,
    dec_deg: float | None = None,
    radius_deg: float = 3.0,
    timeout: float | None = ASTAP_TIMEOUT_SECONDS,
) -> wcs.WCS | None:
    """Plate-solve ``path`` with ASTAP without touching the file.

    ASTAP runs on a private copy in a temporary directory below
    ``work_dir`` (16-bit converted when needed); the copy and ASTAP's
    ``.ini``/``.wcs`` side files are removed afterwards. Returns the
    celestial WCS, or ``None`` when no solution was found (including
    timeouts and degenerate solutions).
    """
    source = Path(path)
    base = Path(work_dir)
    base.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="astap_", dir=base) as tmp:
        tmp_dir = Path(tmp)
        try:
            _prepared, is_temporary = _prepare_astap_fits(source, tmp_dir)
        except RuntimeError:
            return None
        if is_temporary:
            _prepared.unlink(missing_ok=True)
            source_for_solve = source
        else:
            #   raw 16-bit: solve a private copy, never the file itself
            source_for_solve = tmp_dir / source.name
            shutil.copyfile(source, source_for_solve)
        try:
            result, prepared, _temp, _cmd = _solve_with_astap(
                source_for_solve,
                tmp_dir,
                lambda path: astap_command(
                    path, fov_deg=fov_deg, ra_deg=ra_deg, dec_deg=dec_deg,
                    radius_deg=radius_deg, update=True,
                ),
                timeout,
            )
        except RuntimeError:
            return None
        if prepared is None:
            return None
        with fits.open(prepared) as hdul:
            header = hdul[0].header
            nx = int(header.get("NAXIS1", 0))
            ny = int(header.get("NAXIS2", 0))
            solved = wcs_from_header(header.copy())
    if not solved.has_celestial or not wcs_maps_distinct_sky_positions(solved, (nx, ny)):
        return None
    return solved.celestial


def cd_matrix(wcs_obj: wcs.WCS) -> np.ndarray:
    """2x2 CD matrix (degrees per pixel) of a celestial WCS."""
    celestial = wcs_obj.celestial
    if celestial.wcs.has_cd():
        return np.asarray(celestial.wcs.cd, dtype=float)
    return np.asarray(celestial.wcs.get_pc(), dtype=float) * np.asarray(
        celestial.wcs.cdelt, dtype=float
    )[:, None]


def position_angle_from_cd(cd: np.ndarray) -> tuple[float, str, float]:
    """Camera orientation from a CD matrix.

    Returns ``(pa_deg, parity, scale_arcsec)``: the position angle of the
    image +y axis measured from north through east (0-360), ``"normal"``
    (sky as seen on the sky, det < 0) or ``"flipped"``, and the mean pixel
    scale. A meridian flip changes ``pa_deg`` by 180 degrees; compare
    orientations modulo 180 to ignore it.
    """
    cd = np.asarray(cd, dtype=float).reshape(2, 2)
    det = float(cd[0, 0] * cd[1, 1] - cd[0, 1] * cd[1, 0])
    scale = math.sqrt(abs(det)) * 3600.0
    pa = math.degrees(math.atan2(cd[0, 1], cd[1, 1])) % 360.0
    parity = "normal" if det < 0 else "flipped"
    return pa, parity, scale


def position_angle_from_wcs(wcs_obj: wcs.WCS) -> tuple[float, str, float]:
    """Camera orientation of a celestial WCS; see :func:`position_angle_from_cd`."""
    return position_angle_from_cd(cd_matrix(wcs_obj))


def orientation_difference_mod180(pa_a: float, pa_b: float) -> float:
    """Smallest absolute difference of two orientations modulo 180 degrees."""
    diff = (float(pa_a) - float(pa_b)) % 180.0
    return min(diff, 180.0 - diff)


def find_wcs_astrometry(
    image: Image,
    cosmic_rays_removed: bool = False,
    path_cosmic_cleaned_image: str | None = None,
    indent: int = 2,
    wcs_working_dir: str | None = None,
) -> wcs.WCS:
    """
    Find WCS (using astrometry.net)

    Parameters
    ----------
    image
        An image class with all image specific properties

    cosmic_rays_removed
        If True the function assumes that the cosmic ray reduction
        function was run before this function
        Default is ``False``.

    path_cosmic_cleaned_image
        Path to the image in case 'cosmic_rays_removed' is True
        Default is ``None``.

    indent
        Indentation for the console output lines
        Default is ``2``.

    wcs_working_dir
        Path to the working directory, where intermediate data will be
        saved. If `None`, ``work/wcs_images`` will be created in the
        output directory.
        Default is ``None``.

    Returns
    -------
    derived_wcs
        WCS information
    """
    from .utilities import get_basename, random_string_generator

    terminal_output.print_to_terminal(
        "Searching for a WCS solution (pixel to ra/dec conversion)",
        indent=indent,
    )

    #   Define WCS dir
    if wcs_working_dir is None:
        wcs_working_dir = work_dir(image.out_path, "wcs_images")
    else:
        wcs_working_dir = checks.check_pathlib_path(wcs_working_dir)
        wcs_working_dir = wcs_working_dir / random_string_generator(7)
        checks.check_output_directories(wcs_working_dir)

    #   Check output directories
    checks.check_output_directories(image.out_path, wcs_working_dir)

    #   RA & DEC
    coordinates = image.coordinates_image_center
    ra = coordinates.ra.deg
    dec = coordinates.dec.deg

    #   Select file depending on whether cosmics were rm or not
    if cosmic_rays_removed:
        wcs_file = path_cosmic_cleaned_image
    else:
        wcs_file = image.path

    #   Get image base name
    basename = get_basename(wcs_file)

    #   Compose file name
    filename = basename + ".new"
    filepath = Path(wcs_working_dir / filename)

    #   Invoke solve-field without shell=True so paths with spaces, plus signs,
    #   or odd quoting never need manual escaping or optional quotes.
    pixel_scale = image.pixel_scale
    pixel_scale_low = pixel_scale - 0.1
    pixel_scale_up = pixel_scale + 0.1
    cmd = [
        "solve-field",
        "--overwrite",
        "--scale-units",
        "arcsecperpix",
        "--scale-low",
        str(pixel_scale_low),
        "--scale-high",
        str(pixel_scale_up),
        "--ra",
        str(ra),
        "--dec",
        str(dec),
        "--radius",
        "1.0",
        "--dir",
        str(wcs_working_dir),
        "--resort",
        str(wcs_file),
        "--fits-image",
        "-z",
        "2",
    ]

    command_result = subprocess.run(
        cmd,
        shell=False,
        text=True,
        capture_output=True,
    )

    return_code = command_result.returncode
    fits_created = command_result.stdout.find("Creating new FITS file")
    if return_code != 0 or fits_created == -1:
        raise RuntimeError(
            f"{style.Bcolors.FAIL} \nNo wcs solution could be found for "
            f"the images!\n {style.Bcolors.ENDC}{style.Bcolors.BOLD}"
            f"The command was:\n {shlex.join(cmd)} \nDetailed error output:\n"
            f"{style.Bcolors.ENDC}{command_result.stdout}{command_result.stderr}"
            f"{style.Bcolors.FAIL}Exit{style.Bcolors.ENDC}"
        )

    terminal_output.print_to_terminal(
        "WCS solution found :)",
        indent=indent,
        style_name="OKGREEN",
    )

    #   Get image hdu list
    hdu_list = fits.open(filepath)

    #   Extract the WCS
    derived_wcs = wcs_from_header(hdu_list[0].header)

    image.wcs = derived_wcs
    _sync_image_coordinates_from_wcs(image, derived_wcs)
    return derived_wcs


def find_wcs_twirl(
    image: Image,
    object_pixel_position_x: np.ndarray | None = None,
    object_pixel_position_y: np.ndarray = None,
    indent: int = 2,
) -> wcs.WCS:
    """
    Calculate WCS information from star positions
    -> use twirl library

    Parameters:
    -----------
    image
        The image class with all image specific properties

    object_pixel_position_x
        Pixel coordinates of the objects
        Default is ``None``.

    object_pixel_position_y
        Pixel coordinates of the objects
        Default is ``None``.

    indent
        Indentation for the console output lines
        Default is ``2``.

    Returns
    -------
    derived_wcs
        WCS information
    """
    import twirl

    terminal_output.print_to_terminal(
        "Searching for a WCS solution (pixel to ra/dec conversion)",
        indent=indent,
    )

    #   Arrange object positions
    object_pixel_position_x = np.array(object_pixel_position_x)
    object_pixel_position_y = np.array(object_pixel_position_y)
    objects = np.column_stack((object_pixel_position_x, object_pixel_position_y))

    #   Limit the number of objects to 50
    if len(objects) > 50:
        n = 50
    else:
        n = len(objects)
    objects = objects[0:n]

    coordinates = image.coordinates_image_center
    field_of_view = image.field_of_view_x
    gaia_twirl = twirl.gaia_radecs(
        [coordinates.ra.deg, coordinates.dec.deg],
        field_of_view / 60,
        limit=300,
    )
    derived_wcs = twirl.compute_wcs(objects, gaia_twirl)
    if derived_wcs is None:
        raise RuntimeError("twirl did not find a WCS match for this image.")

    terminal_output.print_to_terminal(
        "WCS solution found :)",
        indent=indent,
        style_name="OKGREEN",
    )

    image.wcs = derived_wcs
    _sync_image_coordinates_from_wcs(image, derived_wcs)
    return derived_wcs


def find_wcs_astap(image: Image, indent: int = 2) -> wcs.WCS:
    """
    Find WCS (using ASTAP)

    Parameters
    ----------
    image
        The image class with all image specific properties

    indent
        Indentation for the console output lines
        Default is ``2``.

    Returns
    -------
    derived_wcs
        WCS information
    """
    terminal_output.print_to_terminal(
        "Searching for a WCS solution (pixel to ra/dec conversion)"
        f" for image {image.image_id}",
        indent=indent,
    )

    field_of_view = _astap_field_of_view_degrees(image)
    source_path = Path(image.path)
    working_dir = work_dir(image.out_path, "wcs_images")
    nx, ny = _image_shape_xy(image)

    hint = _astap_search_hint_arguments(image)
    if not hint:
        terminal_output.print_to_terminal(
            "No pointing (OBJCTRA/OBJCTDEC, RA/DEC or WCS) in the header; ASTAP solves blind.",
            indent=indent,
            style_name="WARNING",
        )

    def build_cmd(path: Path) -> list[str]:
        return [
            "astap_cli",
            "-f",
            str(path),
            "-r",
            "3" if hint else f"{ASTAP_BLIND_RADIUS_DEG:.10g}",
            "-fov",
            f"{field_of_view:.10g}",
            *hint,
            "-update",
        ]

    command_result, astap_path, is_temporary, cmd = _solve_with_astap(
        source_path, working_dir, build_cmd, ASTAP_TIMEOUT_SECONDS
    )

    try:
        if astap_path is None or not _astap_solved(command_result):
            raise RuntimeError(
                f"{style.Bcolors.FAIL} \nNo wcs solution could be found for "
                f"the images!\n {style.Bcolors.ENDC}{style.Bcolors.BOLD}"
                f"The command was:\n{shlex.join(cmd)} \nDetailed error output:\n"
                f"{style.Bcolors.ENDC}{getattr(command_result, 'stdout', '')}"
                f"{getattr(command_result, 'stderr', '')}"
                f"{style.Bcolors.ENDC}{style.Bcolors.FAIL}Exit{style.Bcolors.ENDC}"
            )

        terminal_output.print_to_terminal(
            "WCS solution found :)",
            indent=indent,
            style_name="OKGREEN",
        )

        with fits.open(astap_path) as solved_hdul:
            solved_header = solved_hdul[0].header
            solved_wcs = wcs_from_header(solved_header)

        derived_wcs = _apply_wcs_to_fits(
            source_path,
            solved_wcs,
            solved_header,
            image_shape=(nx, ny),
        )
    finally:
        if is_temporary and astap_path is not None:
            astap_path.unlink(missing_ok=True)

    image.wcs = derived_wcs
    _sync_image_coordinates_from_wcs(image, derived_wcs)
    return derived_wcs


def check_wcs_exists(
    image: Image, wcs_dir: str | None = None, indent: int = 2
) -> tuple[bool, Path | str]:
    """
    Checks if the image contains already a valid WCS.

    Parameters
    ----------
    image
        The image class with all image specific properties

    wcs_dir
        Path to the working directory, where intermediate data will be
        saved. If `None`, ``work/wcs_images`` will be created in the
        output directory.
        Default is ``None``.

    indent
        Indentation for the console output lines
        Default is ``2``.

    Returns
    -------
    bool
        Is `True` if the image header contains valid WCS information.

    wcs_file
        Path to the image with the WCS
    """
    #   Path to image
    wcs_file = image.path

    #   Get WCS of the original image
    with fits.open(wcs_file) as hdul:
        wcs_original = wcs_from_header(hdul[0].header)
        ny, nx = hdul[0].data.shape

    #   Determine wcs type of original WCS
    wcs_original_type = wcs_original.get_axis_types()[0]["coordinate_type"]

    if wcs_original_type == "celestial":
        if wcs_maps_distinct_sky_positions(wcs_original, (nx, ny)):
            terminal_output.print_to_terminal(
                "Image contains already a valid WCS.",
                indent=indent,
                style_name="OKGREEN",
            )
            return True, wcs_file

        terminal_output.print_to_terminal(
            "Image header contains celestial WCS keywords, but the solution "
            "maps the field to a single sky position. A new WCS will be "
            "determined.",
            indent=indent,
            style_name="WARNING",
        )
        return False, ""
    else:
        #   Check if an image with a WCS in the astronomy.net format exists
        #   in the wcs directory (`wcs_dir`)

        #   Set WCS dir
        if wcs_dir is None:
            wcs_dir = work_dir(image.out_path, "wcs_images")

        #   Get image base name
        basename = Path(image.path).stem

        #   Compose file name
        filename = f"{basename}.new"
        filepath = Path(wcs_dir / filename)

        if filepath.is_file():
            with fits.open(filepath) as hdul:
                wcs_astronomy_net = wcs_from_header(hdul[0].header)
                ny, nx = hdul[0].data.shape

            #   Determine wcs type
            wcs_astronomy_net_type = wcs_astronomy_net.get_axis_types()[0][
                "coordinate_type"
            ]

            if (
                wcs_astronomy_net_type == "celestial"
                and wcs_maps_distinct_sky_positions(wcs_astronomy_net, (nx, ny))
            ):
                terminal_output.print_to_terminal(
                    "Image found in wcs_dir with a valid WCS.",
                    indent=indent,
                    style_name="OKGREEN",
                )
                return True, filepath

        return False, ""


def _load_wcs_from_fits(path: str | Path) -> wcs.WCS:
    """Load a celestial WCS from a FITS file."""
    with fits.open(path) as hdul:
        return wcs_from_header(hdul[0].header)


def find_wcs_for_image(
    image: Image,
    *,
    method: str = "astap",
    cosmics_removed: bool = False,
    image_path_cosmics_removed: str | None = None,
    object_x_coordinates: np.ndarray | None = None,
    object_y_coordinates: np.ndarray | None = None,
    force_wcs_determination: bool = False,
    indent: int = 2,
) -> wcs.WCS:
    """
    Determine or load the WCS for a single image.

    This is the image-level counterpart to :func:`analyze.utilities.find_wcs`,
    which operates on an :class:`~ost_photometry.analyze.models.ImageSeries`.
    """
    cal_wcs, wcs_file = check_wcs_exists(image, indent=indent)
    if not cal_wcs or force_wcs_determination:
        if method == "astrometry":
            return find_wcs_astrometry(
                image,
                cosmic_rays_removed=cosmics_removed,
                path_cosmic_cleaned_image=image_path_cosmics_removed,
                indent=indent,
            )
        if method == "astap":
            return find_wcs_astap(image, indent=indent)
        if method == "twirl":
            if object_x_coordinates is None or object_y_coordinates is None:
                raise RuntimeError(
                    f"{style.Bcolors.FAIL} \nException in find_wcs_for_image(): "
                    f"\n'x' or 'y' is None -> Exit {style.Bcolors.ENDC}"
                )
            return find_wcs_twirl(
                image,
                object_x_coordinates,
                object_y_coordinates,
                indent=indent,
            )
        raise RuntimeError(
            f"{style.Bcolors.FAIL} \nException in find_wcs_for_image(): "
            f"\nWCS method not known -> Supplied method was {method}"
            f"{style.Bcolors.ENDC}"
        )

    return _load_wcs_from_fits(wcs_file)
