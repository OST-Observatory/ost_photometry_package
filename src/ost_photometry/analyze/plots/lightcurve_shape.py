"""Diagnostic sheet: simple shape models over the differential light curve."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from astropy.table import Table

from ...output_layout import diagnostics_dir
from ..post_processing.shape_models import ShapeFit, best_fit, centred_phase, shape_series
from .lightcurve_color import phase_bins, phase_window
from .lightcurves import _sanitize_filename

plt.switch_backend("Agg")

_MODEL_COLORS = {"constant": "0.35", "sinusoid": "tab:blue", "trapezoid": "tab:red"}


def _label(fit: ShapeFit, best: ShapeFit) -> str:
    text = f"{fit.model}: χ²/ν = {fit.chi2_reduced:.2f}"
    return text + (" (best)" if fit is best else f", ΔBIC = {fit.bic - best.bic:+.0f}")


def plot_shape_models(
    lc: Table,
    output_dir: str,
    *,
    source_id: int,
    filter_: str,
    name: str,
    fits: list[ShapeFit],
    period: float | None = None,
    t0: float | None = None,
    file_type: str = "pdf",
) -> Path | None:
    """``diagnostics/lightcurves/shape_models_<name>_<filter>``.

    Differential light curve (brighter up) against centred phase (minimum /
    transit at 0, zoomed to the covered phases) with the fitted models, or
    against time with the constant when there is no period. Legend: χ²/ν
    and ΔBIC against the best model (lowest BIC).
    """
    if not fits:
        return None
    sel = (np.asarray(lc["id"]).astype(int) == int(source_id)) & (
        np.asarray(lc["filter"]).astype(str) == str(filter_)
    )
    series = shape_series(lc[sel])
    if series is None:
        return None
    t, y, e = series
    best = best_fit(fits)
    folded = period is not None and t0 is not None and any(f.model != "constant" for f in fits)

    fig, ax = plt.subplots(figsize=(10.0, 5.2))
    if folded:
        x = centred_phase(t, t0, period)
        window = phase_window([x])
        ax.errorbar(x, y, yerr=e, fmt=".", color="0.55", ecolor="0.85", markersize=3, alpha=0.7,
                    zorder=1, rasterized=True)
        cx, cy, ce = phase_bins(x, y, window, n_bins=30)
        if cx.size:
            ax.errorbar(cx, cy, yerr=ce, fmt="o", color="black", markersize=4, capsize=1.5, zorder=3,
                        label="phase-bin median")
        for fit in fits:
            grid = np.linspace(window[0], window[1], 600)
            curve = np.interp(grid, fit.grid, fit.curve)
            ax.plot(grid, curve, color=_MODEL_COLORS.get(fit.model, "tab:green"),
                    linewidth=2.2 if fit is best else 1.3, zorder=4, label=_label(fit, best))
        ax.set_xlim(*window)
        ax.set_xlabel(f"Phase (minimum / transit at 0), P = {period:.6g} d")
    else:
        ax.errorbar(t - np.floor(t.min()), y, yerr=e, fmt=".", color="0.55", ecolor="0.85",
                    markersize=3, alpha=0.7, rasterized=True)
        level = fits[0].params.get("level", float(np.median(y)))
        ax.axhline(level, color=_MODEL_COLORS["constant"], linewidth=2.0, label=_label(fits[0], best))
        ax.set_xlabel(f"JD − {np.floor(t.min()):.0f} (no period: constant only)")
    lo, hi = np.percentile(y, [0.5, 99.5])
    pad = 0.15 * max(hi - lo, 1e-3)
    ax.set_ylim(hi + pad, lo - pad)  # brighter up; models may leave the frame
    ax.set_ylabel(f"Δm {filter_} (differential) [mag]")
    ax.grid(True, color="lightgray", linestyle="--")
    ax.legend(fontsize=9, loc="lower right", frameon=True, framealpha=0.9)
    ax.set_title(
        f"Shape models — {name} ({filter_}), {y.size} points; lowest BIC = χ² + k ln N wins, "
        "ΔBIC > 10 strong",
        fontsize=10,
    )
    fig.tight_layout()
    path = diagnostics_dir(output_dir, "lightcurves") / (
        f"shape_models_{_sanitize_filename(name)}_{_sanitize_filename(filter_)}.{file_type}"
    )
    fig.savefig(path, bbox_inches="tight", format=file_type)
    plt.close(fig)
    return path


__all__ = ["plot_shape_models"]
