"""Colour against phase and brightness: eclipse, pulsation or transit."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from astropy.table import Table
from matplotlib.ticker import MaxNLocator

from ..post_processing.color_phase import (
    brightness_values,
    clean_rows,
    color_filters,
    color_magnitude_slope,
    color_series,
    color_slope_summary,
)
from .lightcurves import (
    _fold_times,
    _lightcurve_dir,
    _sanitize_filename,
    fold_phase,
    transit_time_bjd_tdb,
)

plt.switch_backend("Agg")

_FILTER_COLORS = ("tab:blue", "tab:green", "tab:red")

_HINT = ("pulsation: colour follows brightness all cycle (slope > 0)\n"
         "eclipse: colour changes only in the minima\n"
         "transit: slope ≈ 0 (planet dark in every band)")


def centred_phase(t: np.ndarray, t0: float, period: float) -> np.ndarray:
    """Phase in [−0.5, 0.5), minimum / transit at 0."""
    return np.mod(fold_phase(t, t0, period) + 0.5, 1.0) - 0.5


def phase_window(phases: list[np.ndarray], margin: float = 0.02) -> tuple[float, float]:
    """Plotted phase range: the covered part, or the full cycle when the
    data cover more than 70 % of it."""
    finite = np.concatenate([p[np.isfinite(p)] for p in phases]) if phases else np.array([])
    if finite.size == 0:
        return -0.5, 0.5
    lo, hi = max(-0.5, float(finite.min()) - margin), min(0.5, float(finite.max()) + margin)
    return (-0.5, 0.5) if hi - lo > 0.7 else (lo, hi)


def phase_bins(phase: np.ndarray, y: np.ndarray, window: tuple[float, float], n_bins: int = 25):
    """Median and its error per phase bin within ``window`` (≥ 3 points)."""
    edges = np.linspace(window[0], window[1], n_bins + 1)
    centres, medians, errors = [], [], []
    for lo, hi in zip(edges[:-1], edges[1:], strict=True):
        m = (phase >= lo) & (phase < hi) & np.isfinite(y)
        n = int(np.count_nonzero(m))
        if n >= 3:
            centres.append(0.5 * (lo + hi))
            medians.append(float(np.median(y[m])))
            errors.append(float(1.2533 * np.std(y[m]) / np.sqrt(n)))
    return np.asarray(centres), np.asarray(medians), np.asarray(errors)


def plot_color_phase(
    lc: Table,
    output_dir: str,
    *,
    source_id: int,
    color: str,
    name: str,
    transit_time,
    period: float,
    period_label: str | None = None,
    file_type: str = "pdf",
    subdirectory: str = "",
    time_scale: str = "bjd_tdb",
) -> Path | None:
    """``results/lightcurves/lightcurve_color_phase_<name>_<colour>``.

    Left: brightness of both filters (differential ``dmag`` when present,
    each minus its median) and the colour against phase, minimum / transit
    at phase 0, brighter and bluer up, phase-bin medians in black; zoomed to
    the covered phases. Right: colour against Δm of the second filter with
    the weighted straight line
    (:func:`~ost_photometry.analyze.post_processing.color_phase.color_magnitude_slope`).
    With an airmass term, both colour panels show the colour with that term
    removed. Flagged points and bad epochs are left out.
    """
    filters = color_filters(color)
    series = color_series(lc, source_id, color) if filters else None
    if series is None:
        return None
    t0 = transit_time_bjd_tdb(transit_time)
    period = float(period)
    slope = color_magnitude_slope(lc, source_id, color)

    ids = np.asarray(lc["id"]).astype(int)
    filts = np.asarray(lc["filter"]).astype(str)
    bands = []
    for filter_ in filters:
        sub = lc[(ids == int(source_id)) & (filts == filter_)]
        if len(sub) == 0:
            continue
        y, _e, kind = brightness_values(sub)
        phase = centred_phase(_fold_times(sub, time_scale), t0, period)
        ok = clean_rows(sub) & np.isfinite(y) & np.isfinite(phase)
        bands.append((filter_, phase[ok], y[ok], kind))

    c = series.color_values.copy()
    corrected = slope is not None and np.isfinite(slope.airmass_coef_mean)
    if corrected:
        c = c - slope.airmass_coef_mean * (series.airmass - slope.airmass_median)
    phase_c = centred_phase(_fold_times(series.rows, time_scale), t0, period)
    window = phase_window([b[1] for b in bands] + [phase_c])

    fig = plt.figure(figsize=(14.0, 7.6))
    grid = fig.add_gridspec(2, 2, width_ratios=[1.6, 1.0], hspace=0.08, wspace=0.22)
    ax_mag = fig.add_subplot(grid[0, 0])
    ax_col = fig.add_subplot(grid[1, 0], sharex=ax_mag)
    ax_cm = fig.add_subplot(grid[:, 1])

    for k, (filter_, phase, y, _kind) in enumerate(bands):
        ax_mag.plot(phase, y, ".", color=_FILTER_COLORS[k], markersize=3, alpha=0.45,
                    label=filter_, rasterized=True)
        cx, cy, ce = phase_bins(phase, y, window)
        if cx.size:
            ax_mag.errorbar(cx, cy, yerr=ce, fmt="o", color=_FILTER_COLORS[k], markeredgecolor="black",
                            markersize=4.5, ecolor="black", capsize=1.5, zorder=4)
    kind = bands[-1][3] if bands else "dmag"
    ax_mag.invert_yaxis()
    ax_mag.set_ylabel(("Δm (differential)" if kind == "dmag" else "m − median") + " [mag]")
    ax_mag.legend(fontsize=9, loc="lower right", frameon=True, framealpha=0.9)
    ax_mag.tick_params(labelbottom=False)
    ax_mag.set_title(period_label or f"P = {period:.6g} d", fontsize=10)

    okc = np.isfinite(phase_c)
    ax_col.errorbar(phase_c[okc], c[okc], yerr=series.color_errors[okc], fmt=".", color="darkred",
                    ecolor="0.75", markersize=3, alpha=0.6, rasterized=True)
    cx, cy, cerr = phase_bins(phase_c[okc], c[okc], window)
    if cx.size:
        ax_col.errorbar(cx, cy, yerr=cerr, fmt="o", color="black", markersize=4.5, capsize=1.5,
                        zorder=4, label="phase-bin median")
        ax_col.legend(fontsize=9, loc="lower right", frameon=True, framealpha=0.9)
    ax_col.invert_yaxis()
    ax_col.set_xlim(*window)
    ax_col.set_xlabel("Phase (minimum / transit at 0)")
    what = "differential" if series.kind == "differential" else "catalog"
    suffix = ", airmass term removed" if corrected else ""
    ax_col.set_ylabel(f"{color} [mag] ({what}{suffix}; bluer up)", fontsize=9)

    x = series.delta_mag
    ax_cm.errorbar(x, c, yerr=series.color_errors, fmt=".", color="darkred", ecolor="0.8",
                   markersize=3, alpha=0.6, rasterized=True)
    if slope is not None:
        xx = np.linspace(np.min(x), np.max(x), 50)
        ax_cm.plot(xx, slope.intercept + slope.slope_mean * xx,
                   color="tab:red" if slope.significant else "0.3", linewidth=1.5)
        summary = color_slope_summary(slope).replace(" (p", "\n(p").replace("; airmass", "\nairmass")
        ax_cm.set_title(summary, fontsize=9, color="tab:red" if slope.significant else "black")
    ax_cm.set_xlabel(f"mean Δm of {filters[0]} and {filters[1]} (error-weighted) [mag]; fainter →")
    ax_cm.set_ylabel(f"{color} [mag]{' (airmass term removed)' if corrected else ''}")
    ax_cm.text(0.02, 0.02, _HINT, transform=ax_cm.transAxes, fontsize=8, color="0.3", va="bottom",
               bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.8})
    ax_cm.xaxis.set_major_locator(MaxNLocator(6))
    for ax in (ax_mag, ax_col, ax_cm):
        ax.grid(True, color="lightgray", linestyle="--")
    fig.suptitle(f"Colour vs phase — {name} ({color})", fontsize=12)
    path = _lightcurve_dir(output_dir, subdirectory) / (
        f"lightcurve_color_phase_{_sanitize_filename(name)}_{_sanitize_filename(color)}.{file_type}"
    )
    fig.savefig(path, bbox_inches="tight", format=file_type)
    plt.close(fig)
    return path


__all__ = ["centred_phase", "phase_bins", "phase_window", "plot_color_phase"]
