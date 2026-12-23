"""Diagnostic sheet: periodogram and folds of the period search."""

from __future__ import annotations

import textwrap
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from astropy.table import Table

from ...output_layout import diagnostics_dir
from ..post_processing.period_search import PeriodResult, period_series
from .lightcurves import _sanitize_filename, fold_phase

plt.switch_backend("Agg")

_METHOD_LABEL = {"lombscargle": "Lomb–Scargle power", "bls": "BLS log-likelihood"}


def _binned(phase: np.ndarray, y: np.ndarray, n_bins: int = 40):
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    idx = np.clip(np.digitize(phase, edges) - 1, 0, n_bins - 1)
    centres, medians = [], []
    for k in range(n_bins):
        m = idx == k
        if np.count_nonzero(m) >= 3:
            centres.append(0.5 * (edges[k] + edges[k + 1]))
            medians.append(float(np.median(y[m])))
    return np.asarray(centres), np.asarray(medians)


def _fold_panel(ax, t, y, result: PeriodResult, factor: float) -> None:
    period = factor * result.period
    phase = fold_phase(t, result.t0, period)
    # transit / minimum at phase 0.5 of the plot (and 0.0 for 2P → 0.25/0.75)
    shown = np.mod(phase + 0.5, 1.0) if factor == 1.0 else np.mod(phase + 0.25, 1.0)
    ax.plot(shown, y, ".", color="tab:blue", markersize=2.5, alpha=0.5, rasterized=True)
    cx, cy = _binned(shown, y)
    if cx.size:
        ax.plot(cx, cy, "o", color="black", markersize=4, label="phase-bin median")
    ax.set_xlim(0.0, 1.0)
    ax.invert_yaxis()
    ax.set_xlabel("Phase")
    ax.set_ylabel("Δm [mag]")
    ax.set_title(f"folded on {'P' if factor == 1.0 else '2P'} = {period:.6g} d", fontsize=10)
    ax.grid(True, color="lightgray", linestyle="--")


def plot_periodogram(
    lc: Table,
    output_dir: str,
    *,
    source_id: int,
    filter_: str,
    name: str,
    results: list[PeriodResult],
    ephemeris_period: float | None = None,
    file_type: str = "pdf",
) -> Path | None:
    """``diagnostics/lightcurves/periodogram_<name>_<filter>``.

    One row per method: periodogram over trial period (peak marked, the
    ephemeris period dashed when given), the differential light curve
    folded on the peak period P and on 2P (an eclipsing binary with similar
    minima appears at P/2 in Lomb–Scargle; the 2P fold then shows two
    different minima). Brighter is up.
    """
    if not results:
        return None
    sel = (np.asarray(lc["id"]).astype(int) == int(source_id)) & (
        np.asarray(lc["filter"]).astype(str) == str(filter_)
    )
    series = period_series(lc[sel])
    if series is None:
        return None
    t, y, _e, _scale = series
    y = y - np.median(y)
    fig, axes = plt.subplots(len(results), 3, figsize=(15.0, 4.2 * len(results)), squeeze=False,
                             gridspec_kw={"width_ratios": [1.4, 1.0, 1.0]})
    for row, r in zip(axes, results, strict=True):
        ax = row[0]
        order = np.argsort(r.periods)
        ax.plot(r.periods[order], r.powers[order], color="0.2", linewidth=0.7)
        ax.axvline(r.period, color="tab:red", linewidth=1.0, alpha=0.7, label=f"peak {r.period:.6g} d")
        if ephemeris_period:
            ax.axvline(float(ephemeris_period), color="tab:green", linestyle="--", linewidth=1.0,
                       label=f"ephemeris {float(ephemeris_period):.6g} d")
        ax.set_xscale("log")
        ax.set_xlabel("Trial period [d]")
        ax.set_ylabel(_METHOD_LABEL.get(r.method, "power"))
        significance = f"FAP {r.fap:.1e}" if r.method == "lombscargle" else f"SDE {r.sde:.1f}"
        if r.usable:
            verdict = "significant"
        elif not r.significant:
            verdict = "not significant"
        elif r.ambiguous:
            verdict = "significant, ambiguous"
        elif r.cycles < 2.0:
            verdict = "significant, < 2 cycles"
        else:
            verdict = "significant, cycle not covered"
        title = f"{r.method}: P = {r.period:.6f} ± {r.period_err:.6f} d, {significance} ({verdict})"
        if r.note:
            title += "\n" + "\n".join(textwrap.wrap(r.note, 95))
        ax.set_title(title, fontsize=9, color="black" if r.usable else "tab:red")
        ax.grid(True, color="lightgray", linestyle="--")
        ax.legend(fontsize=8, frameon=True, framealpha=0.9, loc="upper right")
        _fold_panel(row[1], t, y, r, 1.0)
        _fold_panel(row[2], t, y, r, 2.0)
    fig.suptitle(
        f"Period search: {name} ({filter_}), differential light curve, {results[0].n_points} points "
        f"in {results[0].n_nights} night(s), baseline {results[0].baseline:.2f} d",
        fontsize=12,
    )
    fig.tight_layout()
    path = diagnostics_dir(output_dir, "lightcurves") / (
        f"periodogram_{_sanitize_filename(name)}_{_sanitize_filename(filter_)}.{file_type}"
    )
    fig.savefig(path, bbox_inches="tight", format=file_type)
    plt.close(fig)
    return path


__all__ = ["plot_periodogram"]
