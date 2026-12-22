"""Pier-flip flat correction step (before calibration)."""

from __future__ import annotations

import numpy as np
from astropy.table import Table

from .... import terminal_output
from ....core.parallel import start_plot_process
from ....output_layout import tables_dir
from ...ooi_ids import ooi_photometry_id
from ...pier_flip_flat import fit_flip_flat, flip_flat_summary, flip_flat_table
from .. import base
from ..config import PipelineConfig
from ..context import AnalysisContext

#: Photometry column with the applied correction (mag, subtracted).
CORRECTION_COLUMN = "flat_flip_correction"


def _column(tbl: Table, name: str) -> np.ndarray:
    if name not in tbl.colnames:
        return np.full(len(tbl), np.nan)
    col = tbl[name]
    return np.asarray(getattr(col, "value", col), dtype=float)


def series_rows(image_list, exclude_ids: set[int]) -> Table:
    """Long table (one row per star and frame) of an image series."""
    parts = []
    for image in image_list:
        phot = getattr(image, "photometry", None)
        if phot is None or len(phot) == 0 or "id" not in phot.colnames:
            continue
        ids = np.asarray(phot["id"]).astype(np.int64)
        jd = float(getattr(image, "jd", np.nan) or np.nan)
        parts.append(Table({
            "id": ids,
            "epoch": np.full(len(phot), str(image.image_id)),
            "night": np.full(len(phot), int(np.floor(jd)) if np.isfinite(jd) else -1),
            "mag": _column(phot, "mags_fit"),
            "mag_err": _column(phot, "mags_unc"),
            "x_sensor": _column(phot, "x_sensor"),
            "y_sensor": _column(phot, "y_sensor"),
            "pier_flip": _column(phot, "pier_flip"),
        }))
    if not parts:
        return Table(names=("id", "epoch", "night", "mag", "mag_err", "x_sensor", "y_sensor",
                            "pier_flip"))
    from astropy.table import vstack

    rows = vstack(parts)
    keep = (np.asarray(rows["id"]) >= 0) & ~np.isin(np.asarray(rows["id"]), list(exclude_ids))
    return rows[keep]


def apply_correction(image, model) -> int:
    """Subtract ε(x_sensor, y_sensor) from ``mags_fit`` and scale ``flux_fit``
    / ``flux_err``; returns the number of corrected rows."""
    phot = image.photometry
    eps = model.epsilon(_column(phot, "x_sensor"), _column(phot, "y_sensor"))
    ok = np.isfinite(eps)
    eps = np.where(ok, eps, 0.0)
    factor = 10.0 ** (0.4 * eps)
    phot["mags_fit"] = _column(phot, "mags_fit") - eps
    for name in ("flux_fit", "flux_err"):
        if name in phot.colnames:
            phot[name] = phot[name] * factor
    previous = _column(phot, CORRECTION_COLUMN)
    phot[CORRECTION_COLUMN] = np.where(np.isfinite(previous), previous, 0.0) + eps
    return int(np.count_nonzero(ok))


class PierFlipFlatStep(base.PipelineStep):
    """Odd flat-field error from the stars across a meridian flip, per night
    and filter; corrects the instrumental photometry of every frame of that
    night before calibration (``pier_flip_flat_correction``)."""

    name = "pier_flip_flat"

    def skip(self, context: AnalysisContext, config: PipelineConfig) -> bool:
        return not config.pier_flip_flat_correction

    def run(self, context: AnalysisContext, config: PipelineConfig) -> AnalysisContext:
        from ...plots.pier_flip_flat import plot_flip_flat

        terminal_output.print_to_terminal("Pier-flip flat correction", style_name="HEADER")
        models = []
        for filter_ in context.filter_list:
            series = (context.image_series_dict or {}).get(filter_)
            if series is None:
                continue
            ooi = {int(i) for i in (ooi_photometry_id(o, filter_=filter_)
                                    for o in context.objects_of_interest or []) if i is not None}
            rows = series_rows(series.image_list, ooi)
            nights = np.asarray(rows["night"]).astype(int)
            for night in np.unique(nights):
                sel = nights == night
                sides = set(np.asarray(rows["pier_flip"], dtype=float)[sel]) & {0.0, 1.0}
                if len(sides) < 2:
                    continue
                model = fit_flip_flat(rows[sel], order=config.pier_flip_flat_order,
                                      night=int(night), filter_=filter_)
                if model is None:
                    terminal_output.print_to_terminal(
                        f"{filter_}, night {night}: too few stars with positions on both sides "
                        "of the pier; no correction", indent=1, style_name="WARNING")
                    continue
                n = sum(apply_correction(image, model) for image in series.image_list
                        if np.floor(float(getattr(image, "jd", np.nan) or np.nan)) == night
                        and getattr(image, "photometry", None) is not None)
                terminal_output.print_to_terminal(
                    f"{filter_}, {flip_flat_summary(model)}; {n} measurements corrected", indent=1)
                models.append(model)
                start_plot_process(plot_flip_flat, (model, context.output_dir),
                                   {"file_type": config.file_type_plots})
        if not models:
            terminal_output.print_to_terminal(
                "No night with frames on both sides of the pier: nothing to correct.", indent=1)
            return context
        path = tables_dir(context.output_dir) / "pier_flip_flat.ecsv"
        flip_flat_table(models).write(str(path), format="ascii.ecsv", overwrite=True)
        terminal_output.print_to_terminal(f"Wrote {path.name}", indent=1)
        return context


__all__ = ["CORRECTION_COLUMN", "PierFlipFlatStep", "apply_correction", "series_rows"]
