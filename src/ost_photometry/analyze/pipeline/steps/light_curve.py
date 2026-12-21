"""Build ``light_curves.ecsv`` and plot views (OOI, QC, overview)."""

from __future__ import annotations

import numpy as np
from astropy.table import Table, vstack
from astropy.time import Time

from .... import terminal_output
from ....core.parallel import start_plot_process
from ....output_layout import results_dir, tables_dir
from ...calibration_sources.flags import ids_near_positions
from ...ooi_ids import ooi_coordinates, ooi_photometry_id
from ...post_processing.differential_light_curve import relative_flux_light_curves
from ...post_processing.light_curve import (
    CALIBRATOR_STATS_FILENAME,
    build_light_curves_table,
    build_light_curves_table_from_flux,
    calibrator_variability_stats,
    epoch_has_catalog_calibrated_mags,
    ids_excluding,
    is_epoch_native_photometry_table,
    observables_from_photometry_tables,
    plot_from_light_curves_table,
    top_variable_calibrator_ids,
    write_epoch_meta_json,
    write_light_curves_table,
)
from ...post_processing.magnitude_systems import table_magnitude_system
from .. import base
from ..config import PipelineConfig
from ..context import AnalysisContext


def _any_image_series_ready(obs) -> bool:
    for f in getattr(obs, "image_series_dict", {}) or {}:
        series = obs.image_series_dict.get(f)
        if series and getattr(series, "image_list", None) and len(series.image_list) > 0:
            return True
    return False


def _calibration_object_ids_from_table(
    tbl: Table | None,
    filter_: str | None = None,
) -> list[int] | None:
    """Object ``id``s with finite catalog ``mag_std_*`` (epoch-native tables)."""
    if tbl is None or len(tbl) == 0 or "id" not in tbl.colnames:
        return None
    mag_cols: list[str] = []
    if filter_ is not None:
        col = f"mag_std_{filter_}"
        if col in tbl.colnames:
            mag_cols = [col]
    if not mag_cols:
        mag_cols = [c for c in tbl.colnames if c.startswith("mag_std_")]
    if not mag_cols:
        return None
    mask = np.zeros(len(tbl), dtype=bool)
    for col in mag_cols:
        arr = np.asarray(tbl[col], dtype=float)
        mask |= np.isfinite(arr)
    if not np.any(mask):
        return None
    ids = np.asarray(tbl["id"][mask], dtype=int)
    return sorted({int(i) for i in ids})


def _ooi_id_name_pairs(objects_of_interest: list, filter_: str) -> list[tuple[int, str]]:
    pairs: list[tuple[int, str]] = []
    seen: set[int] = set()
    for obj in objects_of_interest:
        oid = ooi_photometry_id(obj, filter_=filter_)
        if oid is None:
            continue
        oid_i = int(oid)
        if oid_i in seen:
            continue
        seen.add(oid_i)
        pairs.append((oid_i, str(getattr(obj, "name", oid_i))))
    return pairs


def _ooi_object(objects_of_interest: list, oid: int, name: str, filter_: str):
    """The object of interest with photometry id ``oid`` or ``name``."""
    return next(
        (
            o
            for o in objects_of_interest or []
            if int(ooi_photometry_id(o, filter_=filter_) or -1) == oid
            or str(getattr(o, "name", "")) == name
        ),
        None,
    )


def _ooi_ephemerides(objects_of_interest: list, filter_: str) -> dict[int, tuple]:
    """``{photometry id: (period d, t0 BJD_TDB, duration d or None)}`` of
    objects with an ephemeris (duration from ``transit_duration`` in hours)."""
    from ...plots.lightcurves import transit_time_bjd_tdb

    out: dict[int, tuple[float, float]] = {}
    for obj in objects_of_interest or []:
        period = _parse_period(getattr(obj, "period", None))
        t0 = getattr(obj, "transit_time", None)
        oid = ooi_photometry_id(obj, filter_=filter_)
        if period is None or t0 in (None, "?") or oid is None:
            continue
        try:
            hours = getattr(obj, "transit_duration", None)
            duration = float(hours) / 24.0 if hours else None
            out[int(oid)] = (float(period), transit_time_bjd_tdb(t0), duration)
        except (TypeError, ValueError):
            continue
    return out


def _log_position_scatter(stats: Table, filter_: str, limit_arcsec: float = 3.0) -> None:
    """Identity QC: calibrators whose sky position wanders between epochs."""
    if "pos_max_arcsec" not in stats.colnames or len(stats) == 0:
        return
    pos = np.asarray(stats["pos_max_arcsec"], dtype=float)
    ids = np.asarray(stats["id"]).astype(int)
    ok = np.isfinite(pos)
    if not np.any(ok):
        return
    bad = ok & (pos > limit_arcsec)
    n_bad = int(np.count_nonzero(bad))
    terminal_output.print_to_terminal(
        f"Track identity QC ({filter_}): {int(np.count_nonzero(ok))} calibrators, "
        f"median position scatter {np.nanmedian(np.asarray(stats['pos_rms_arcsec'], dtype=float)):.2f}\", "
        f"{n_bad} with epochs > {limit_arcsec:.0f}\" off their median position",
        indent=1,
        style_name="INFO" if n_bad == 0 else "WARNING",
    )
    if n_bad:
        order = np.argsort(-np.where(bad, pos, -np.inf))[:8]
        listing = ", ".join(f"id {ids[i]} ({pos[i]:.1f}\")" for i in order if bad[i])
        terminal_output.print_to_terminal(
            f"Several stars share one id (correlation identity error): {listing}",
            indent=2,
            style_name="WARNING",
        )


def _parse_period(raw) -> float | None:
    if raw is None or raw == "?":
        return None
    try:
        val = float(raw)
    except (TypeError, ValueError):
        return None
    return val if val > 0.0 else None


def _series_id_coordinates(image_series, source_ids) -> tuple[np.ndarray | None, np.ndarray | None]:
    """RA/Dec (deg) per source id, reference frame first, then the others.

    Only used for the barycentric correction, where an arcminute of position
    error is ~0.2 s, so the series WCS is good enough for every frame.
    """
    ids = [int(i) for i in source_ids]
    ra = np.full(len(ids), np.nan)
    dec = np.full(len(ids), np.nan)
    index = {sid: k for k, sid in enumerate(ids)}
    images = list(getattr(image_series, "image_list", []))
    ref = int(getattr(image_series, "reference_image_index", 0) or 0)
    if 0 < ref < len(images):
        images.insert(0, images.pop(ref))
    for img in images:
        wcs = getattr(img, "wcs", None) or getattr(image_series, "wcs", None)
        phot = getattr(img, "photometry", None)
        if wcs is None or not getattr(wcs, "has_celestial", False) or phot is None or "id" not in phot.colnames:
            continue
        xcol = "x_fit" if "x_fit" in phot.colnames else "x"
        ycol = "y_fit" if "y_fit" in phot.colnames else "y"
        if xcol not in phot.colnames or ycol not in phot.colnames:
            continue
        todo = [(index[int(sid)], float(x), float(y)) for sid, x, y in zip(phot["id"], phot[xcol], phot[ycol], strict=True)
                if int(sid) in index and np.isnan(ra[index[int(sid)]]) and np.isfinite(x) and np.isfinite(y)]
        if not todo:
            continue
        k, xs, ys = (np.array(v) for v in zip(*todo, strict=True))
        sky = wcs.pixel_to_world(xs, ys)
        ra[k.astype(int)] = sky.ra.deg
        dec[k.astype(int)] = sky.dec.deg
        if not np.any(np.isnan(ra)):
            break
    if np.all(np.isnan(ra)):
        return None, None
    return ra, dec


class LightCurveStep(base.PipelineStep):
    """
    After calibration, write ``tables/light_curves.ecsv`` and plot views.

    Primary path: epoch-native ``table_magnitudes`` with ``mag_cal_*`` /
    ``err_cal_*``. Bands without catalog calibration (e.g. Clear) use the
    flux fallback: epoch common-mode (relative ensemble) then per-star continuum ≈ 1.
    """

    name = "light_curve"

    def skip(self, context: AnalysisContext, config: PipelineConfig) -> bool:
        if config.skip_light_curve:
            return True
        if config.skip_calibration:
            return True
        obs = context.require_observation()
        if obs is None:
            return True

        tbl = obs.table_magnitudes
        epoch_meta = context.calibration_epoch_meta or {}
        has_tbl = isinstance(tbl, Table) and len(tbl) > 0
        jd_ok = False
        if has_tbl:
            jd_ok = (
                "observation_jd" in tbl.colnames
                or "jd" in tbl.colnames
                or bool(epoch_meta)
            )

        for filter_ in context.filter_list:
            if jd_ok and (
                (
                    config.light_curve_quantity == "magnitude"
                    and epoch_has_catalog_calibrated_mags(tbl, filter_)
                )
                or is_epoch_native_photometry_table(
                    tbl,
                    filter_,
                    quantity=config.light_curve_quantity,
                )
            ):
                return False

        if _any_image_series_ready(obs):
            return False

        return True

    def run(self, context: AnalysisContext, config: PipelineConfig) -> AnalysisContext:
        obs = context.require_observation()
        output_dir = context.output_dir
        assert obs is not None

        tbl = obs.table_magnitudes
        if tbl is not None and not isinstance(tbl, Table):
            terminal_output.print_to_terminal(
                "LightCurveStep: table_magnitudes is not an astropy Table; "
                "using flux fallback only where possible.",
                style_name="WARNING",
            )
            tbl = None

        epoch_meta = context.calibration_epoch_meta or {}
        has_tbl = isinstance(tbl, Table) and len(tbl) > 0
        jd_ok = False
        if has_tbl:
            jd_ok = (
                "observation_jd" in tbl.colnames
                or "jd" in tbl.colnames
                or bool(epoch_meta)
            )

        tables_dir(output_dir)
        results_dir(output_dir, "lightcurves")
        write_epoch_meta_json(output_dir, epoch_meta)

        terminal_output.print_to_terminal("Light curves", style_name="HEADER")

        objects_of_interest = context.objects_of_interest or []
        object_names: dict[int, str] = {}
        for obj in objects_of_interest:
            for filt in context.filter_list:
                oid = ooi_photometry_id(obj, filter_=filt)
                if oid is not None:
                    object_names[int(oid)] = str(getattr(obj, "name", oid))
        ooi_ids_all = set(object_names.keys())
        #   never calibrators / comparison stars: the identified OOI and any
        #   detection at an OOI position (an OOI the correlation missed)
        ooi_exclude = set(ooi_ids_all)
        if has_tbl:
            ooi_exclude |= ids_near_positions(
                tbl, ooi_coordinates(objects_of_interest), config.ooi_calibrator_exclusion_arcsec
            )

        cal_ids_all: set[int] = set()
        if has_tbl:
            raw_cal = _calibration_object_ids_from_table(tbl)
            if raw_cal:
                cal_ids_all.update(int(i) for i in raw_cal)
        cal_ids_all = ids_excluding(cal_ids_all, ooi_exclude)

        parts: list[Table] = []
        for filter_ in context.filter_list:
            use_table = (
                config.light_curve_quantity == "magnitude"
                and has_tbl
                and jd_ok
                and epoch_has_catalog_calibrated_mags(tbl, filter_)
            )
            image_series = obs.image_series_dict.get(filter_)
            use_flux = bool(
                image_series
                and getattr(image_series, "image_list", None)
                and len(image_series.image_list) > 0
            )
            ids_cal = (
                _calibration_object_ids_from_table(tbl, filter_) if has_tbl else None
            )
            cal_set = ids_excluding(
                set(int(i) for i in ids_cal) if ids_cal else set(),
                ooi_exclude,
            )
            cal_ids_all.update(cal_set)

            if use_table:
                terminal_output.print_to_terminal(
                    f"Light curves in filter: {filter_}",
                    style_name="OKBLUE",
                )
                part = build_light_curves_table(
                    tbl,
                    [filter_],
                    epoch_meta=epoch_meta,
                    quantity=config.light_curve_quantity,
                    calibration_rows=config.light_curve_calibration_rows,
                    object_names=object_names,
                    calibrator_ids=cal_set,
                    outlier_sigma=config.light_curve_outlier_sigma,
                    observatory_location=config.observatory_location,
                    color=None,
                    ephemerides=_ooi_ephemerides(context.objects_of_interest, filter_),
                )
                if len(part) > 0:
                    parts.append(part)
            elif use_flux:
                terminal_output.print_to_terminal(
                    f"Light curves in filter: {filter_}",
                    style_name="OKBLUE",
                )
                terminal_output.print_to_terminal(
                    "No catalog-calibrated magnitudes for this filter. "
                    "Using relative flux (ensemble common mode, per-star continuum ≈ 1).",
                    indent=2,
                    style_name="WARNING",
                )
                part = self._flux_fallback_table(
                    image_series,
                    filter_,
                    config,
                    object_names,
                    cal_set,
                    tbl if has_tbl else None,
                    ephemerides=_ooi_ephemerides(context.objects_of_interest, filter_),
                )
                if part is not None and len(part) > 0:
                    parts.append(part)
            else:
                terminal_output.print_to_terminal(
                    f"LightCurveStep: no epoch-native table columns for filter "
                    f"{filter_!r} and no usable image_series; skipping this band.",
                    style_name="WARNING",
                )

        if not parts:
            terminal_output.print_to_terminal(
                "LightCurveStep: no light-curve rows; skipping plots.",
                style_name="WARNING",
            )
            return context

        lc = vstack(parts, metadata_conflicts="silent")
        if config.light_curve_differential:
            lc = self._add_differential_product(lc, config, output_dir, ooi_exclude)
        if config.light_curve_color:
            from ...post_processing.light_curve import add_color_index_rows

            # After the differential product, so colour rows inherit flag_epoch.
            lc = add_color_index_rows(lc, config.light_curve_color, tbl if has_tbl else None)
        path = write_light_curves_table(lc, output_dir)
        terminal_output.print_to_terminal(
            f"Wrote {path.name} ({len(lc)} rows)",
            indent=1,
            style_name="INFO",
        )

        measured = {}
        if config.light_curve_period_search != "none":
            measured = self._period_search(lc, context, config, output_dir, objects_of_interest)

        self._plot_views(
            lc,
            context,
            config,
            output_dir,
            objects_of_interest,
            cal_ids_all,
            measured_periods=measured,
        )
        return context

    def _period_search(
        self,
        lc: Table,
        context: AnalysisContext,
        config: PipelineConfig,
        output_dir: str,
        objects_of_interest: list,
    ) -> dict[str, tuple]:
        """Period search per object of interest and filter.

        Writes ``tables/period_search.ecsv`` and one periodogram sheet per
        object and filter. Returns ``{object name: (period, t0, duration or
        None, label)}`` for objects with a significant period, for folding
        when they have no ephemeris: a significant BLS result with at least
        two cycles in the baseline first (box
        duration known), else the Lomb–Scargle result with the smallest FAP.
        """
        from ...plots.lightcurve_period import plot_periodogram
        from ...post_processing.period_search import (
            period_results_table,
            period_summary,
            search_period,
        )

        choice = config.light_curve_period_search
        methods = ("lombscargle", "bls") if choice == "both" else (choice,)
        filters = set(np.asarray(lc["filter"]).astype(str))
        rows = []
        best: dict[str, tuple] = {}
        terminal_output.print_to_terminal("Period search (differential light curve)", indent=1)
        for filter_ in context.filter_list:
            if filter_ not in filters or filter_ == config.light_curve_color:
                continue
            for oid, name in _ooi_id_name_pairs(objects_of_interest, filter_):
                sub = lc[(np.asarray(lc["id"]).astype(int) == oid)
                         & (np.asarray(lc["filter"]).astype(str) == filter_)]
                results = []
                for method in methods:
                    result = search_period(
                        sub, method,
                        min_period=config.light_curve_period_min,
                        max_period=config.light_curve_period_max,
                    )
                    if result is None:
                        terminal_output.print_to_terminal(
                            f"{name} ({filter_}) {method}: too few clean points or no "
                            "usable period range", indent=2, style_name="WARNING")
                        continue
                    results.append(result)
                    rows.append((oid, name, filter_, result))
                    terminal_output.print_to_terminal(
                        f"{name} ({filter_}) {period_summary(result)}", indent=2,
                        style_name="INFO" if result.usable else "WARNING")
                    if not result.usable:
                        continue
                    rank = ((0, -result.sde) if result.method == "bls" else (1, result.fap))
                    if name not in best or rank < best[name][0]:
                        duration = result.duration if result.method == "bls" else None
                        label = (f"P = {result.period:.6g} ± {result.period_err:.2g} d "
                                 f"(measured, {result.method}, {filter_})")
                        best[name] = (rank, (result.period, result.t0, duration, label))
                if results:
                    obj = _ooi_object(objects_of_interest, oid, name, filter_)
                    start_plot_process(
                        plot_periodogram,
                        (lc, output_dir),
                        {
                            "source_id": oid,
                            "filter_": filter_,
                            "name": name,
                            "results": results,
                            "ephemeris_period": _parse_period(getattr(obj, "period", None)),
                            "file_type": config.file_type_plots,
                        },
                    )
        if rows:
            path = tables_dir(output_dir) / "period_search.ecsv"
            period_results_table(rows).write(str(path), format="ascii.ecsv", overwrite=True)
            terminal_output.print_to_terminal(f"Wrote {path.name} ({len(rows)} rows)", indent=1)
        if not config.light_curve_period_fold:
            return {}
        return {name: entry for name, (_rank, entry) in best.items()}

    def _shape_models(self, lc, config, output_dir, oid, name, filter_, transit_time, period, duration):
        """Shape benchmark of one object and filter: terminal line, sheet,
        rows for ``shape_fits.ecsv``."""
        from ...plots.lightcurve_shape import plot_shape_models
        from ...plots.lightcurves import transit_time_bjd_tdb
        from ...post_processing.shape_models import best_fit, fit_shapes, shape_summary

        t0 = None
        if period is not None and transit_time not in (None, "?"):
            try:
                t0 = transit_time_bjd_tdb(transit_time)
            except ValueError:
                t0 = None
        sub = lc[(np.asarray(lc["id"]).astype(int) == int(oid))
                 & (np.asarray(lc["filter"]).astype(str) == filter_)]
        fits = fit_shapes(sub, period=period if t0 is not None else None, t0=t0, duration=duration)
        if not fits:
            return []
        terminal_output.print_to_terminal(f"Shape {name} ({filter_}): {shape_summary(fits)}", indent=2)
        start_plot_process(
            plot_shape_models,
            (lc, output_dir),
            {
                "source_id": oid,
                "filter_": filter_,
                "name": name,
                "fits": fits,
                "period": period if t0 is not None else None,
                "t0": t0,
                "file_type": config.file_type_plots,
            },
        )
        best = best_fit(fits)
        return [(oid, name, filter_, f, f is best) for f in fits]

    def _color_phase(self, lc, config, output_dir, oid, name, transit_time, period, period_label):
        """Colour sheet and colour slope line of one object of interest."""
        from ...plots.lightcurve_color import plot_color_phase
        from ...post_processing.color_phase import color_magnitude_slope, color_slope_summary

        color = config.light_curve_color
        slope = color_magnitude_slope(lc, oid, color)
        if slope is not None:
            terminal_output.print_to_terminal(f"Colour {name}: {color_slope_summary(slope)}", indent=2)
        if period is None or transit_time in (None, "?"):
            return
        start_plot_process(
            plot_color_phase,
            (lc, output_dir),
            {
                "source_id": oid,
                "color": color,
                "name": name,
                "transit_time": transit_time,
                "period": period,
                "period_label": period_label,
                "file_type": config.file_type_plots,
                "time_scale": config.light_curve_time_scale,
            },
        )

    def _add_differential_product(
        self,
        lc: Table,
        config: PipelineConfig,
        output_dir: str,
        ooi_ids: set[int],
    ) -> Table:
        from ...post_processing.differential_light_curve import (
            ENSEMBLE_STATS_FILENAME,
            add_differential_columns,
        )

        lc, ensemble = add_differential_columns(
            lc,
            ooi_ids,
            ensemble_size=config.light_curve_ensemble_size,
            mag_window=config.light_curve_ensemble_mag_window,
            min_coverage=config.light_curve_ensemble_min_coverage,
            epoch_flag_sigma=config.light_curve_epoch_flag_sigma,
            epoch_flag_min_mag=config.light_curve_epoch_flag_min_mag,
            min_ensemble_fraction=config.light_curve_epoch_min_ensemble_fraction,
        )
        if len(ensemble) > 0:
            ensemble.write(
                str(tables_dir(output_dir) / ENSEMBLE_STATS_FILENAME),
                format="ascii.ecsv",
                overwrite=True,
            )
        return lc

    def _flux_fallback_table(
        self,
        image_series,
        filter_: str,
        config: PipelineConfig,
        object_names: dict[int, str],
        cal_set: set[int],
        phot: Table | None,
        ephemerides: dict | None = None,
    ) -> Table | None:
        mdf = config.min_detection_fraction
        ensemble_frac = 0.5 if mdf is None else max(0.5, float(mdf))
        flux, flux_err, source_ids = image_series.get_flux_array(return_ids=True)
        rel, rel_err, info = relative_flux_light_curves(
            flux, flux_err, min_ensemble_fraction=ensemble_frac
        )
        terminal_output.print_to_terminal(
            f"Common mode from {int(np.count_nonzero(info['ensemble']))} stars "
            f"(Birge factor {info['birge']:.2f}).",
            indent=2,
            style_name="INFO",
        )
        obs_times = Time(image_series.get_observation_time(), format="jd")
        airmasses = []
        for im in image_series.image_list:
            am = getattr(im, "air_mass", None)
            airmasses.append(float(am) if am is not None else np.nan)
        ra = dec = None
        if phot is not None and "id" in phot.colnames:
            if "ra" in phot.colnames and "dec" in phot.colnames:
                ra_map: dict[int, float] = {}
                dec_map: dict[int, float] = {}
                ids = np.asarray(phot["id"]).astype(int)
                for sid in np.unique(ids):
                    m = ids == int(sid)
                    ra_map[int(sid)] = float(
                        np.nanmedian(np.asarray(phot["ra"][m], dtype=float))
                    )
                    dec_map[int(sid)] = float(
                        np.nanmedian(np.asarray(phot["dec"][m], dtype=float))
                    )
                ra = np.array([ra_map.get(int(i), np.nan) for i in source_ids])
                dec = np.array([dec_map.get(int(i), np.nan) for i in source_ids])
        if ra is None or np.any(~np.isfinite(ra)):
            # no calibrated table (Clear only) or ids missing in it: positions
            # from the frames' WCS, so that the barycentric times exist
            ra_w, dec_w = _series_id_coordinates(image_series, source_ids)
            if ra is None:
                ra, dec = ra_w, dec_w
            elif ra_w is not None:
                miss = ~np.isfinite(ra)
                ra[miss], dec[miss] = ra_w[miss], dec_w[miss]
        return build_light_curves_table_from_flux(
            rel,
            rel_err,
            obs_times,
            filter_,
            source_ids=source_ids,
            object_names=object_names,
            calibrator_ids=cal_set,
            airmasses=np.asarray(airmasses, dtype=float),
            ra=ra,
            dec=dec,
            outlier_sigma=config.light_curve_outlier_sigma,
            observatory_location=config.observatory_location,
            ephemerides=ephemerides,
            observables=observables_from_photometry_tables(
                list(image_series.get_photometry().values()), source_ids
            ),
        )

    def _plot_views(
        self,
        lc: Table,
        context: AnalysisContext,
        config: PipelineConfig,
        output_dir: str,
        objects_of_interest: list,
        cal_ids_all: set[int],
        measured_periods: dict[str, tuple] | None = None,
        ) -> None:
        """Plots per filter. ``measured_periods`` (``{name: (P, t0, duration,
        label)}``, from the period search) fold objects without an ephemeris."""
        from ...plots import lightcurves as lc_plots

        measured_periods = measured_periods or {}

        mag_sys = table_magnitude_system(lc)
        file_type = config.file_type_plots
        filters = [
            f
            for f in context.filter_list
            if f in set(np.asarray(lc["filter"]).astype(str))
        ]
        color = config.light_curve_color
        if color and color in set(np.asarray(lc["filter"]).astype(str)):
            filters = list(filters) + [color]

        rng = np.random.default_rng(0)
        all_ids = {int(i) for i in np.unique(np.asarray(lc["id"]).astype(int))}
        stats_parts: list[Table] = []
        shape_rows: list = []

        for filter_ in filters:
            ooi_pairs = _ooi_id_name_pairs(objects_of_interest, filter_)
            if filter_ == color:
                ooi_pairs = _ooi_id_name_pairs(
                    objects_of_interest, context.filter_list[0]
                )

            if config.plot_light_curve_objects_of_interest:
                for oid, name in ooi_pairs:
                    obj = _ooi_object(objects_of_interest, oid, name, filter_)
                    tt = getattr(obj, "transit_time", None) if obj is not None else None
                    per = _parse_period(getattr(obj, "period", None) if obj else None)
                    period_label = None
                    hours = getattr(obj, "transit_duration", None) if obj is not None else None
                    duration = _parse_period(hours)
                    duration = duration / 24.0 if duration else None
                    if (per is None or tt in (None, "?")) and name in measured_periods:
                        per, tt, duration, period_label = measured_periods[name]
                        tt = repr(float(tt))
                    start_plot_process(
                        plot_from_light_curves_table,
                        (lc, oid, filter_, output_dir),
                        {
                            "name_object": name,
                            "file_type": file_type,
                            "transit_time": tt,
                            "period": per,
                            "binning_factor": config.light_curve_binning_factor,
                            "time_scale": config.light_curve_time_scale,
                            "phase_cycles": config.light_curve_phase_cycles,
                            "show_airmass": config.light_curve_show_airmass,
                            "magnitude_system": mag_sys,
                            "period_label": period_label,
                        },
                    )
                    if filter_ == color and config.plot_light_curve_color_phase:
                        self._color_phase(lc, config, output_dir, oid, name, tt, per, period_label)
                    if filter_ != color and config.plot_light_curve_shape_models:
                        shape_rows.extend(self._shape_models(
                            lc, config, output_dir, oid, name, filter_, tt, per, duration))

            if "ens_offset" in lc.colnames:
                start_plot_process(
                    lc_plots.plot_ensemble_qc,
                    (lc, output_dir),
                    {
                        "filter_": filter_,
                        "ooi_ids": ooi_pairs,
                        "file_type": file_type,
                        "time_scale": config.light_curve_time_scale,
                    },
                )

            if config.plot_light_curve_residuals and ooi_pairs and filter_ != color:
                from ...plots.lightcurve_residuals import (
                    plot_residuals_vs_observables,
                    write_residual_joint_fits,
                )

                ephemerides = _ooi_ephemerides(objects_of_interest, filter_)
                for oid, name in ooi_pairs:
                    if oid not in ephemerides and name in measured_periods:
                        per_m, t0_m, duration_m, _label = measured_periods[name]
                        ephemerides[oid] = (per_m, t0_m, duration_m)
                start_plot_process(
                    plot_residuals_vs_observables,
                    (lc, output_dir),
                    {
                        "filter_": filter_,
                        "ooi_ids": ooi_pairs,
                        "ephemerides": ephemerides,
                        "file_type": file_type,
                        "time_scale": config.light_curve_time_scale,
                    },
                )
                for label, summary in write_residual_joint_fits(
                    lc, output_dir, filter_=filter_, ooi_ids=ooi_pairs, ephemerides=ephemerides,
                ):
                    terminal_output.print_to_terminal(f"Residuals {label}: {summary}", indent=2)

            if config.plot_light_curve_calibration_objects and cal_ids_all:
                ooi_set = {oid for oid, _n in ooi_pairs}
                cal_for_qc = ids_excluding(cal_ids_all, ooi_set)
                stats = calibrator_variability_stats(lc, cal_for_qc, filter_)
                if len(stats) > 0:
                    stats_parts.append(stats)
                    _log_position_scatter(stats, filter_)
                top = top_variable_calibrator_ids(
                    stats,
                    n=config.light_curve_calibrator_qc_n,
                    exclude=ooi_set,
                )
                start_plot_process(
                    lc_plots.plot_check_star_qc,
                    (lc, output_dir),
                    {
                        "filter_": filter_,
                        "ooi_ids": ooi_pairs,
                        "calibrator_ids": top,
                        "file_type": file_type,
                        "time_scale": config.light_curve_time_scale,
                        "show_airmass": config.light_curve_show_airmass,
                        "magnitude_system": mag_sys,
                    },
                )
                start_plot_process(
                    lc_plots.plot_calibrator_variability,
                    (lc, stats, output_dir),
                    {
                        "filter_": filter_,
                        "top_ids": top,
                        "file_type": file_type,
                        "time_scale": config.light_curve_time_scale,
                        "magnitude_system": mag_sys,
                    },
                )

            if config.plot_light_curve_all_objects:
                ooi_set = {oid for oid, _n in ooi_pairs}
                pool = [i for i in sorted(all_ids) if i not in ooi_set]
                n_extra = min(int(config.light_curve_overview_n), len(pool))
                extra = (
                    rng.choice(pool, size=n_extra, replace=False).tolist()
                    if n_extra
                    else []
                )
                extra = [int(i) for i in extra]
                start_plot_process(
                    lc_plots.plot_light_curve_overview,
                    (lc, output_dir),
                    {
                        "filter_": filter_,
                        "ooi_ids": ooi_pairs,
                        "extra_ids": extra,
                        "file_type": file_type,
                        "time_scale": config.light_curve_time_scale,
                        "magnitude_system": mag_sys,
                    },
                )

        if stats_parts:
            vstack(stats_parts, metadata_conflicts="silent").write(
                str(tables_dir(output_dir) / CALIBRATOR_STATS_FILENAME),
                format="ascii.ecsv",
                overwrite=True,
            )
        if shape_rows:
            from ...post_processing.shape_models import shape_fits_table

            shape_fits_table(shape_rows).write(
                str(tables_dir(output_dir) / "shape_fits.ecsv"), format="ascii.ecsv", overwrite=True
            )


__all__ = ["LightCurveStep"]
