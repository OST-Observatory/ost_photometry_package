"""
Bridge: convert Observation/Context data to differential calibration epochs.

observation_to_calibration_epochs(context, config) fills context.calibration_epochs,
context.calibration_epoch_meta, and context.calibration_epochs_skipped.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np
from astropy.table import Table

from ... import terminal_output
from ..post_processing import schema
from .config import PipelineConfig
from .context import AnalysisContext

_log = logging.getLogger(__name__)

_QC_COLUMNS = (
    "is_comparison",
    "qfit",
    "cfit",
    "sharpness",
    "roundness",
    "roundness1",
    "roundness2",
    "flags",
    "fwhm",
    "match_sep_arcsec",
    "match_sep2_arcsec",
    "ra_cat",
    "dec_cat",
)


#: Per-filter measurement quality, written as ``<name>_<filter>`` so that the
#: values of every band survive the merge of an epoch (see
#: ``analyze.photometry_quality``).
PER_FILTER_QC_COLUMNS = (
    "saturated",
    "no_flat",
    "nonpositive_flux",
    "aperture_masked_fraction",
    "flux_err_phot",
    "reduced_chi2",
    "local_bkg",
    "sky_sigma_map",
    "bkg_noise_factor",
    "confusion_bias",
    "aperture_correction",
    "aperture_correction_err",
    "aperture_correction_position",
    "aperture_correction_position_err",
    "neighbour_flux_fraction",
    "blended",
    "centroid_shift",
    # Observables for the light-curve residual diagnostics: pixel position,
    # seeing and sky level of the frame each band was measured on.
    "x_fit",
    "y_fit",
    "fwhm_image",
    "sky_background",
    "x_sensor",
    "y_sensor",
    "pier_flip",
    # 1: the source was not detected on this frame and is measured at its
    # known position (forced photometry of an object of interest)
    "forced",
)


def _copy_per_filter_qc(src: Table, dest: Table, filter_: str) -> None:
    n = len(dest)
    for name in PER_FILTER_QC_COLUMNS:
        if name not in src.colnames:
            continue
        vals = src[name]
        if hasattr(vals, "value"):
            vals = vals.value
        arr = np.asarray(vals)
        if arr.shape[0] != n:
            continue
        dest[f"{name}_{filter_}"] = arr


def _copy_qc_columns(src: Table, dest: Table) -> None:
    """Copy extraction quality / comparison flags onto an epoch-native table."""
    n = len(dest)
    for name in _QC_COLUMNS:
        if name not in src.colnames or name in dest.colnames:
            continue
        vals = src[name]
        if hasattr(vals, "value"):
            vals = vals.value
        arr = np.asarray(vals)
        if arr.shape[0] != n:
            continue
        dest[name] = arr


def _wcs_for_epoch_image(image, series):
    """Sky projection for one exposure: frame WCS, else series reference WCS."""
    if series is not None and getattr(series, "share_pixel_grid", False):
        wcs_obj = getattr(series, "wcs", None)
        if wcs_obj is not None:
            return wcs_obj
    wcs_obj = getattr(image, "wcs", None)
    if wcs_obj is not None:
        return wcs_obj
    return getattr(series, "wcs", None) if series is not None else None


def _photometry_table_from_image(image, filter_: str, wcs_obj) -> Table | None:
    """One band: id, ra, dec, x, y, mag_<f>, err_<f>, flux_<f>, flux_err_<f>. Returns None if unusable."""
    if image.photometry is None:
        return None
    phot = image.photometry
    x = np.asarray(phot["x_fit"])
    y = np.asarray(phot["y_fit"])
    try:
        sky = wcs_obj.pixel_to_world(x, y)
        ra = sky.ra.deg
        dec = sky.dec.deg
    except (ValueError, TypeError, AttributeError) as exc:
        _log.debug("pixel_to_world failed for filter %s: %s", filter_, exc)
        return None

    mag_col = f"mag_{filter_}"
    err_col = f"err_{filter_}"
    n = len(phot)
    tbl = Table()
    tbl["id"] = np.arange(n) if "id" not in phot.colnames else phot["id"]
    tbl["ra"] = ra
    tbl["dec"] = dec
    tbl["x"] = np.asarray(x, dtype=float)
    tbl["y"] = np.asarray(y, dtype=float)
    mag_vals = phot["mags_fit"]
    err_vals = phot["mags_unc"]
    if hasattr(mag_vals, "value"):
        mag_vals = mag_vals.value
    if hasattr(err_vals, "value"):
        err_vals = err_vals.value
    tbl[mag_col] = np.asarray(mag_vals, dtype=float)
    tbl[err_col] = np.asarray(err_vals, dtype=float)

    flux_col = f"flux_{filter_}"
    ferr_col = f"flux_err_{filter_}"
    if "flux_fit" in phot.colnames:
        fv = phot["flux_fit"]
        if hasattr(fv, "value"):
            fv = fv.value
        fe = phot["flux_err"] if "flux_err" in phot.colnames else np.full(n, np.nan)
        if hasattr(fe, "value"):
            fe = fe.value
        tbl[flux_col] = np.asarray(fv, dtype=float)
        tbl[ferr_col] = np.asarray(fe, dtype=float)
    else:
        tbl[flux_col] = np.full(n, np.nan, dtype=float)
        tbl[ferr_col] = np.full(n, np.nan, dtype=float)
    _copy_qc_columns(phot, tbl)
    _copy_per_filter_qc(phot, tbl, filter_)
    return tbl


def _airmass_for_image(image) -> float:
    """Image airmass, NaN when neither the header nor the site gave one."""
    am = getattr(image, "air_mass", None)
    if am is None:
        return float("nan")
    return float(am)


def _jd_for_image(image) -> float | None:
    jd = getattr(image, "jd", None)
    if jd is None:
        return None
    return float(jd)


def _image_pairing_label(image) -> str:
    """Basename for logs (``Image.filename`` / ``Image.path``)."""
    fn = getattr(image, "filename", None)
    if isinstance(fn, str) and fn:
        return fn
    p = getattr(image, "path", None)
    if p is not None:
        return Path(p).name
    return f"image_id={getattr(image, 'image_id', '?')}"


def format_duration_days(days: float | None) -> str:
    """Human duration from a Julian-date difference (days)."""
    if days is None or not np.isfinite(days):
        return "?"
    d = abs(float(days))
    minutes = d * 24.0 * 60.0
    if minutes < 1.0:
        return f"{minutes * 60.0:.0f} s ({d:.5f} d)"
    if minutes < 120.0:
        return f"{minutes:.0f} min ({d:.4f} d)"
    hours = d * 24.0
    if hours < 48.0:
        return f"{hours:.1f} h ({d:.4f} d)"
    return f"{d:.3f} d"


def describe_calibration_epoch_skip(entry: dict) -> str:
    """One-line explanation of a skipped multi-filter pairing attempt."""
    reason = entry.get("reason", "?")
    if reason == "index_unequal_lengths":
        return str(entry.get("message") or entry)
    if reason == "jd_exceeds_tolerance":
        ref = entry.get("reference_filter", "?")
        failed = entry.get("failed_filter", "?")
        iid = entry.get("reference_exposure_image_id", "?")
        delta = format_duration_days(entry.get("best_delta_jd"))
        window = format_duration_days(entry.get("jd_tolerance"))
        return (
            f"Could not pair {ref} image {iid} with {failed}: the closest {failed} "
            f"exposure is {delta} away, but only {window} is allowed "
            f"(exposure_jd_tolerance)."
        )
    if reason == "jd_no_partner":
        ref = entry.get("reference_filter", "?")
        failed = entry.get("failed_filter", "?")
        iid = entry.get("reference_exposure_image_id", "?")
        return (
            f"Could not pair {ref} image {iid} with {failed}: no {failed} exposure "
            "with photometry and a known observation time."
        )
    if reason == "missing_photometry":
        return (
            f"No photometry on {entry.get('filter', '?')} image "
            f"{entry.get('image_id', '?')} (index {entry.get('index', '?')})."
        )
    if reason == "no_wcs":
        return f"No WCS for filter {entry.get('filter', '?')}."
    if reason == "bad_photometry_or_wcs":
        return (
            f"Could not build a photometry table for {entry.get('filter', '?')} "
            f"image {entry.get('image_id', '?')}."
        )
    if reason == "merge_failed":
        return f"Could not merge filter tables: {entry.get('error', '?')}"
    return f"Calibration epoch pairing note: {entry}"


def no_calibration_epochs_message(
    skipped: list[dict] | None,
    *,
    pairing: str,
    jd_tolerance: float,
    filter_list: list[str],
) -> str:
    """User-facing error when no multi-filter calibration epoch was built."""
    bands = "+".join(str(f) for f in filter_list) if filter_list else "the filters"
    lines = [
        f"Cannot calibrate: no {bands} epoch could be built from the extracted images.",
    ]
    if skipped:
        lines.append("Why:")
        lines.extend(f"  - {describe_calibration_epoch_skip(e)}" for e in skipped)
    else:
        lines.append(
            "No pairing notes were recorded. Check that extraction produced "
            "photometry in every filter and that each image series has a WCS."
        )
    jd_skips = [
        e
        for e in (skipped or [])
        if e.get("reason") in ("jd_exceeds_tolerance", "jd_no_partner")
    ]
    if jd_skips and pairing == "jd_nearest":
        window = format_duration_days(jd_tolerance)
        lines.append(
            "Time-window pairing (exposure_pairing='jd_nearest') is for variable-star "
            "series where the filters of one visit are nearly simultaneous. Stacked "
            "cluster images (N2) are often taken many minutes apart; pair them by "
            "file order with exposure_pairing='index' (N2 default), or raise "
            f"exposure_jd_tolerance (currently {jd_tolerance} d = {window})."
        )
    return "\n".join(lines)


def _effective_exposure_pairing(
    context: AnalysisContext,
    config: PipelineConfig,
    *,
    log: bool = False,
) -> str:
    """
    ``index`` when every filter has a single image (typical N2 stacks).

    ``jd_nearest`` + ``exposure_jd_tolerance`` only matters when a filter has
    several exposures that could be mismatched in time (C7).
    """
    pairing = config.exposure_pairing
    filter_list = list(context.filter_list)
    if (
        pairing == "jd_nearest"
        and len(filter_list) >= 2
        and not context.has_multiple_images_per_filter()
    ):
        if log:
            terminal_output.print_to_terminal(
                "One image per filter: pairing B/V (etc.) by file order, not by "
                "time. The ΔJD window is only used when a filter has several exposures.",
                indent=2,
                style_name="INFO",
            )
        return "index"
    return pairing


def _merge_epoch_on_id(
    tables: dict[str, Table],
    ref_filter: str,
    filter_order: list[str],
    airmasses: dict[str, float],
) -> Table:
    """Left-join magnitudes onto reference filter row order by ``id``."""
    base = tables[ref_filter].copy()
    n = len(base)
    base_ids = np.asarray(base["id"], dtype=np.int64)

    for f in filter_order:
        am_col = f"airmass_{f}"
        base[am_col] = np.full(n, airmasses[f], dtype=float)

    for f in filter_order:
        if f == ref_filter:
            continue
        t = tables[f]
        mag_col = f"mag_{f}"
        err_col = f"err_{f}"
        id_to_row = {int(np.asarray(t["id"])[i]): i for i in range(len(t))}
        mag_arr = np.full(n, np.nan, dtype=float)
        err_arr = np.full(n, np.nan, dtype=float)
        for i in range(n):
            j = id_to_row.get(int(base_ids[i]))
            if j is not None:
                mag_arr[i] = float(np.asarray(t[mag_col].ravel())[j])
                err_arr[i] = float(np.asarray(t[err_col].ravel())[j])
        base[mag_col] = mag_arr
        base[err_col] = err_arr

        flux_col = f"flux_{f}"
        ferr_col = f"flux_err_{f}"
        fflux = np.full(n, np.nan, dtype=float)
        ferr = np.full(n, np.nan, dtype=float)
        if flux_col in t.colnames:
            for i in range(n):
                j = id_to_row.get(int(base_ids[i]))
                if j is not None:
                    fflux[i] = float(np.asarray(t[flux_col].ravel())[j])
                    ferr[i] = float(np.asarray(t[ferr_col].ravel())[j])
        base[flux_col] = fflux
        base[ferr_col] = ferr

        for name in PER_FILTER_QC_COLUMNS:
            col = f"{name}_{f}"
            if col not in t.colnames:
                continue
            src = np.asarray(t[col])
            if src.dtype == bool:
                merged = np.zeros(n, dtype=bool)
            else:
                merged = np.full(n, np.nan, dtype=float)
            for i in range(n):
                j = id_to_row.get(int(base_ids[i]))
                if j is not None:
                    merged[i] = src[j]
            base[col] = merged

    ams = [airmasses[f] for f in filter_order]
    base["airmass"] = np.full(n, float(np.mean(ams)), dtype=float)
    return base


def _pairing_index(
    context: AnalysisContext,
    filter_list: list[str],
    skipped: list[dict],
    *,
    debug: bool = False,
) -> list[dict[str, Any]]:
    """
    Build list of pair dicts: {filter: image} per epoch.
    Uses same list index in each series.
    """
    series_by_f = {
        f: context.image_series_dict[f]
        for f in filter_list
        if f in context.image_series_dict
    }
    if len(series_by_f) != len(filter_list):
        return []

    if debug:
        terminal_output.print_to_terminal(
            "Differential exposure pairing [index]: same list index per filter → one epoch",
            style_name="HEADER",
        )

    lengths = [len(s.image_list) for s in series_by_f.values()]
    n_epoch = min(lengths)
    if min(lengths) != max(lengths):
        skipped.append(
            {
                "reason": "index_unequal_lengths",
                "message": (
                    f"Image counts differ across filters {filter_list}: {dict(zip(filter_list, lengths, strict=True))}. "
                    f"Using first {n_epoch} index slots only."
                ),
            }
        )

    pairs: list[dict[str, Any]] = []
    for i in range(n_epoch):
        group: dict[str, Any] = {}
        ok = True
        for f in filter_list:
            s = series_by_f[f]
            if i >= len(s.image_list):
                ok = False
                break
            im = s.image_list[i]
            if im.photometry is None:
                ok = False
                skipped.append(
                    {
                        "reason": "missing_photometry",
                        "index": i,
                        "filter": f,
                        "image_id": getattr(im, "image_id", None),
                    }
                )
                break
            group[f] = im
        if ok and len(group) == len(filter_list):
            pairs.append(group)
            if debug:
                parts: list[str] = []
                for f in filter_list:
                    im = group[f]
                    jd = _jd_for_image(im)
                    jd_s = f"{jd:.6f}" if jd is not None else "?"
                    parts.append(f"{f}={_image_pairing_label(im)} jd={jd_s}")
                terminal_output.print_to_terminal(
                    f"  slot {i}: " + " | ".join(parts),
                    style_name="INFO",
                )
    return pairs


def _warn_pairing_gaps_vs_period(context: AnalysisContext, image_groups: list[dict[str, Any]]) -> None:
    """Warn when the frames of one epoch lie more than 2 % of a known OOI
    period apart: the colour (and colour-term correction) of that variable
    mixes phases. The magnitudes of each filter keep their own times."""
    periods = []
    for obj in context.objects_of_interest or []:
        try:
            period = float(getattr(obj, "period", None))
        except (TypeError, ValueError):
            continue
        if np.isfinite(period) and period > 0:
            periods.append((period, getattr(obj, "name", "")))
    if not periods or not image_groups:
        return
    gaps = []
    for group in image_groups:
        jds = [_jd_for_image(im) for im in group.values() if hasattr(im, "jd")]
        jds = [j for j in jds if j is not None]
        if len(jds) > 1:
            gaps.append(max(jds) - min(jds))
    if not gaps:
        return
    gap = float(np.max(gaps))
    period, name = min(periods)
    if gap > 0.02 * period:
        terminal_output.print_to_terminal(
            f"Exposure pairing: frames of one epoch up to {gap * 1440:.1f} min apart, "
            f"{100 * gap / period:.1f} % of the period of {name} ({period:.4f} d). Its colour "
            "and colour-term correction mix phases; each filter's light curve keeps its own "
            "times.",
            indent=2,
            style_name="WARNING",
        )


def _pairing_jd_nearest(
    context: AnalysisContext,
    filter_list: list[str],
    ref_filter: str,
    jd_tolerance: float,
    skipped: list[dict],
    *,
    debug: bool = False,
) -> list[dict[str, Any]]:
    series_by_f = {
        f: context.image_series_dict[f]
        for f in filter_list
        if f in context.image_series_dict
    }
    if ref_filter not in series_by_f:
        return []

    if debug:
        terminal_output.print_to_terminal(
            f"Differential exposure pairing [jd_nearest]: ref_filter={ref_filter!r}, "
            f"jd_tolerance={jd_tolerance} d",
            style_name="HEADER",
        )

    ref_images = [
        im
        for im in series_by_f[ref_filter].image_list
        if im.photometry is not None and _jd_for_image(im) is not None
    ]
    ref_images.sort(key=lambda im: _jd_for_image(im) or 0.0)

    other_filters = [f for f in filter_list if f != ref_filter]

    # Pool of candidates per filter (jd known, photometry ok)
    pool: dict[str, list] = {}
    for f in other_filters:
        pool[f] = [
            im
            for im in series_by_f[f].image_list
            if im.photometry is not None and _jd_for_image(im) is not None
        ]
        pool[f].sort(key=lambda im: _jd_for_image(im) or 0.0)

    used_idx = {f: set() for f in other_filters}
    pairs: list[dict[str, Any]] = []

    for ref_im in ref_images:
        jd0 = _jd_for_image(ref_im)
        if jd0 is None:
            continue
        group: dict[str, Any] = {ref_filter: ref_im}
        ok = True
        for f in other_filters:
            best_im = None
            best_dj = float("inf")
            best_j = None
            for j, im in enumerate(pool[f]):
                if j in used_idx[f]:
                    continue
                jdi = _jd_for_image(im)
                if jdi is None:
                    continue
                dj = abs(jdi - jd0)
                if dj < best_dj:
                    best_dj = dj
                    best_im = im
                    best_j = j
            if best_im is None or best_dj > jd_tolerance or best_j is None:
                ok = False
                skipped.append(
                    {
                        "reason": "jd_no_partner" if best_im is None else "jd_exceeds_tolerance",
                        "reference_filter": ref_filter,
                        "reference_exposure_image_id": getattr(ref_im, "image_id", None),
                        "reference_jd": jd0,
                        "failed_filter": f,
                        "best_delta_jd": best_dj if best_im is not None else None,
                        "jd_tolerance": jd_tolerance,
                    }
                )
                break
            used_idx[f].add(best_j)
            group[f] = best_im
        if ok:
            pairs.append(group)
            if debug:
                ep_n = len(pairs) - 1
                bits: list[str] = [
                    f"{ref_filter}={_image_pairing_label(ref_im)} jd={jd0:.6f}"
                ]
                for f in other_filters:
                    im = group[f]
                    jdi = _jd_for_image(im)
                    if jdi is not None:
                        bits.append(
                            f"{f}={_image_pairing_label(im)} jd={jdi:.6f} "
                            f"Δjd={abs(jdi - jd0):.6f}"
                        )
                    else:
                        bits.append(f"{f}={_image_pairing_label(im)} jd=?")
                terminal_output.print_to_terminal(
                    f"  epoch_{ep_n:03d}: " + " | ".join(bits),
                    style_name="INFO",
                )

    return pairs


def observation_to_calibration_epochs(
    context: AnalysisContext,
    config: PipelineConfig,
) -> dict[str, Table]:
    """
    Build multi-band calibration epoch tables and store them on ``context``.

    Each epoch is one table with ``mag_<f>``, ``err_<f>``, ``airmass_<f>``,
    mean ``airmass``, aligned rows by correlated ``id`` on the reference filter.

    Parameters
    ----------
    context
        Must have ``image_series_dict``, ``filter_list``, WCS per series.
    config
        Uses ``exposure_pairing``, ``exposure_jd_tolerance``, ``reference_filter``.

    Returns
    -------
    dict[str, Table]
        Same as ``context.calibration_epochs`` after the call.

    Notes
    -----
    ``context.calibration_epoch_meta[epoch_id]`` includes ``jd_by_filter`` (filter
    name → exposure JD) and ``image_id_by_filter`` (filter name → ``Image.image_id``
    for that epoch’s image), plus ``reference_filter``, ``pairing_mode``, ``airmasses``.
    """
    context.calibration_epochs = {}
    context.calibration_epoch_meta = {}
    context.calibration_epochs_skipped = []

    filter_list = list(context.filter_list)
    if not filter_list:
        return {}

    ref_filter = config.reference_filter or filter_list[0]
    if ref_filter not in context.image_series_dict:
        ref_filter = filter_list[0]

    pairing = _effective_exposure_pairing(context, config, log=True)
    skipped = context.calibration_epochs_skipped
    debug_pairing = bool(config.debug_exposure_pairing)

    if pairing == "index":
        image_groups = _pairing_index(
            context, filter_list, skipped, debug=debug_pairing
        )
    else:
        image_groups = _pairing_jd_nearest(
            context,
            filter_list,
            ref_filter,
            config.exposure_jd_tolerance,
            skipped,
            debug=debug_pairing,
        )
        _warn_pairing_gaps_vs_period(context, image_groups)

    epoch_idx = 0
    for group in image_groups:
        tables: dict[str, Table] = {}
        airmasses: dict[str, float] = {}
        # Per paired epoch: exposure time (JD) and pipeline image id per band
        jd_by_filter: dict[str, float | None] = {}
        image_id_by_filter: dict[str, Any] = {}

        failed = False
        for f in filter_list:
            im = group.get(f)
            if im is None:
                failed = True
                break
            series = context.image_series_dict.get(f)
            wcs_obj = _wcs_for_epoch_image(im, series)
            if wcs_obj is None:
                failed = True
                skipped.append({"reason": "no_wcs", "filter": f})
                break
            t = _photometry_table_from_image(im, f, wcs_obj)
            if t is None:
                failed = True
                skipped.append(
                    {"reason": "bad_photometry_or_wcs", "filter": f, "image_id": getattr(im, "image_id", None)}
                )
                break
            tables[f] = t
            airmasses[f] = _airmass_for_image(im)
            jd_by_filter[f] = _jd_for_image(im)
            image_id_by_filter[f] = getattr(im, "image_id", None)

        if failed:
            continue

        try:
            merged = _merge_epoch_on_id(tables, ref_filter, filter_list, airmasses)
        except Exception as exc:
            skipped.append({"reason": "merge_failed", "error": str(exc)})
            continue

        epoch_id = f"epoch_{epoch_idx:03d}"
        epoch_idx += 1

        context.calibration_epochs[epoch_id] = merged
        context.calibration_epoch_meta[epoch_id] = {
            "image_id_by_filter": image_id_by_filter,
            "jd_by_filter": jd_by_filter,
            "reference_filter": ref_filter,
            "pairing_mode": pairing,
            "configured_pairing": config.exposure_pairing,
            "airmasses": airmasses,
        }

    return context.calibration_epochs


def list_exposure_image_groups(
    context: AnalysisContext,
    config: PipelineConfig,
) -> list[dict[str, Any]]:
    """
    Paired multi-filter image groups (same logic as calibration epochs).

    Returns a list of ``{filter_name: Image}`` dicts using the same pairing
    rules as calibration (``index`` / ``jd_nearest``, including the
    one-image-per-filter index fallback). Does **not** mutate
    ``context.calibration_epochs``.
    """
    filter_list = list(context.filter_list)
    if len(filter_list) < 2:
        return []

    ref_filter = config.reference_filter or filter_list[0]
    if ref_filter not in context.image_series_dict:
        ref_filter = filter_list[0]

    skipped: list[dict] = []
    pairing = _effective_exposure_pairing(context, config, log=False)
    if pairing == "index":
        return _pairing_index(context, filter_list, skipped, debug=False)
    return _pairing_jd_nearest(
        context,
        filter_list,
        ref_filter,
        config.exposure_jd_tolerance,
        skipped,
        debug=False,
    )


def exposure_pairing_records_table(
    groups: list[dict[str, Any]],
    *,
    reference_filter: str,
    pairing_mode: str,
) -> Table:
    """
    Tabulate exposure pairs: image ids, JDs, and max |ΔJD| vs the reference filter.

    Columns: ``pair_index``, ``reference_filter``, ``pairing_mode``, ``ref_jd``,
    ``max_abs_delta_jd_day``, ``image_ids``, plus ``jd_<F>`` / ``image_id_<F>``
    per filter present in any group.
    """
    if not groups:
        return Table()
    filters: list[str] = []
    for g in groups:
        for f in g:
            if f not in filters:
                filters.append(f)
    rows: list[dict[str, Any]] = []
    for i, group in enumerate(groups):
        ref_im = group.get(reference_filter)
        jd0 = _jd_for_image(ref_im) if ref_im is not None else None
        max_dj = 0.0
        id_bits: list[str] = []
        row: dict[str, Any] = {
            "pair_index": i,
            "reference_filter": reference_filter,
            "pairing_mode": pairing_mode,
            "ref_jd": jd0 if jd0 is not None else np.nan,
        }
        for f in filters:
            im = group.get(f)
            jdi = _jd_for_image(im) if im is not None else None
            iid = getattr(im, "image_id", None) if im is not None else None
            row[f"jd_{f}"] = jdi if jdi is not None else np.nan
            row[f"image_id_{f}"] = iid if iid is not None else -1
            if iid is not None:
                id_bits.append(f"{f}{iid}")
            if jd0 is not None and jdi is not None:
                max_dj = max(max_dj, abs(jdi - jd0))
        row["max_abs_delta_jd_day"] = max_dj
        row["image_ids"] = "_".join(id_bits)
        rows.append(row)
    return Table(rows)


def instrumental_epoch_native_from_calibration_epochs(
    epochs: dict[str, Table],
    filter_list: list[str],
) -> Table:
    """
    Vstack per-epoch tables from :func:`observation_to_calibration_epochs` into one
    epoch-native table.

    Renames ``mag_<filter>`` / ``err_<filter>`` to ``mag_inst_<filter>`` /
    ``err_inst_<filter>`` (instrumental ``mags_fit`` / ``mags_unc``), and
    ``flux_<filter>`` / ``flux_err_<filter>`` to ``flux_inst_*`` / ``flux_err_inst_*``.
    Calibrated differential output uses ``mag_cal_*`` / ``err_cal_*`` instead.
    """
    from astropy.table import vstack

    if not epochs:
        return Table()
    pieces: list[Table] = []
    for eid in sorted(epochs.keys()):
        t = epochs[eid].copy()
        n = len(t)
        t["epoch_id"] = np.asarray([eid] * n, dtype=str)
        for f in filter_list:
            mc = f"mag_{f}"
            ec = f"err_{f}"
            if mc in t.colnames:
                t.rename_column(mc, f"mag_inst_{f}")
            if ec in t.colnames:
                t.rename_column(ec, f"err_inst_{f}")
            fc = f"flux_{f}"
            fec = f"flux_err_{f}"
            if fc in t.colnames:
                t.rename_column(fc, f"flux_inst_{f}")
            if fec in t.colnames:
                t.rename_column(fec, f"flux_err_inst_{f}")
        pieces.append(t)
    out = vstack(pieces, metadata_conflicts="silent")
    meta = dict(out.meta) if out.meta else {}
    meta["photometry_schema"] = schema.PHOTOMETRY_TABLE_SCHEMA_ID
    meta["photometry_data"] = "instrumental_extracted"
    meta["mag_column_semantics"] = (
        "mag_inst_* / err_inst_* are instrumental (mags_fit / mags_unc); "
        "no photometric zero-point calibration was applied."
    )
    out.meta = meta
    return out


def observation_to_epoch_tables(context: AnalysisContext) -> dict[str, Table]:
    """
    Return ``context.calibration_epochs`` (copy as dict).

    Prefer :func:`observation_to_calibration_epochs` with ``PipelineConfig`` to fill
    the context. If epochs were never built, returns an empty dict.
    """
    return dict(context.calibration_epochs)


def build_legacy_calibration_epoch_meta(
    observation,
    filter_list: list[str],
    tbl_epoch_native: Table,
) -> dict:
    """
    Build ``calibration_epoch_meta``-style dict from legacy ``epoch_*`` ids in a table.

    ``epoch_id`` values like ``epoch_0`` / ``epoch_0_simple`` map to JDs via
    ``ImageSeries.get_observation_time()`` index ``int(tag)`` per filter.
    Each epoch entry stores ``jd_by_filter`` (and ``reference_filter``, ``pairing_mode``).
    """
    if len(tbl_epoch_native) == 0 or "epoch_id" not in tbl_epoch_native.colnames:
        return {}
    meta: dict = {}
    eids = np.unique(np.asarray(tbl_epoch_native["epoch_id"]).astype(str))
    image_series_dict = observation.image_series_dict
    for eid in eids:
        sid = str(eid)
        if sid.endswith("_simple"):
            core = sid[: -len("_simple")]
        else:
            core = sid
        prefix = "epoch_"
        if not core.startswith(prefix):
            continue
        tag = core[len(prefix) :]
        try:
            idx = int(tag)
        except ValueError:
            idx = 0
        jd_by_filter: dict[str, Any] = {}
        for f in filter_list:
            series = image_series_dict.get(f)
            if series is None:
                jd_by_filter[f] = None
                continue
            times = series.get_observation_time()
            times_arr = np.atleast_1d(np.asarray(times, dtype=float))
            if len(times_arr) == 0:
                jd_by_filter[f] = None
            elif idx < len(times_arr):
                jd_by_filter[f] = float(times_arr[idx])
            else:
                jd_by_filter[f] = float(times_arr[-1])
        meta[sid] = {
            "jd_by_filter": jd_by_filter,
            "reference_filter": filter_list[0] if filter_list else None,
            "pairing_mode": "legacy_wide",
        }
    return meta


def populate_legacy_calibration_epoch_meta(context: AnalysisContext) -> None:
    """Fill ``context.calibration_epoch_meta`` for legacy-calibrated epoch-native tables."""
    obs = context._observation
    tbl = context.table_magnitudes
    if obs is None or tbl is None or len(tbl) == 0:
        return
    if "epoch_id" not in tbl.colnames:
        return
    context.calibration_epoch_meta = build_legacy_calibration_epoch_meta(
        obs,
        list(context.filter_list),
        tbl,
    )
