"""Diagnostic sheet: light-curve residuals against airmass, FWHM, sky and position."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from astropy.table import Table, vstack
from matplotlib.ticker import MaxNLocator, ScalarFormatter

from ...output_layout import diagnostics_dir
from ..post_processing.residual_observables import (
    RESIDUAL_OBSERVABLES,
    VIF_LIMIT,
    JointFit,
    ObservableResiduals,
    ObservableTrend,
    joint_fit,
    joint_fit_summary,
    joint_fit_table,
    observable_columns,
    observable_residuals,
    observable_trend,
    select_check_star,
)
from .lightcurves import (
    _night_color,
    _night_labels_from_table,
    _night_marker,
    _nonnegative_errorbar_yerr,
    _plot_time_and_label,
    _sanitize_filename,
    unique_night_ids,
    y_limits_for_quantity,
)

plt.switch_backend("Agg")

#: Trend counts as significant when its 95 % interval excludes zero and
#: Spearman's p is below this value.
_SIGNIFICANT_P = 0.01

_KIND_LABEL = {
    "differential": "Δm − nightly median [mag]",
    "relative_flux": "−2.5 log(rel. flux) − nightly median [mag]",
}


def _trend_text(trend: ObservableTrend | None) -> tuple[str, bool]:
    if trend is None:
        return "too few points for a trend", False
    significant = (
        trend.p_value < _SIGNIFICANT_P
        and (trend.slope_low > 0 or trend.slope_high < 0)
    )
    text = (
        f"slope {trend.slope:.3g} [{trend.slope_low:.3g}, {trend.slope_high:.3g}]\n"
        f"ρ = {trend.rho:.2f}, p = {trend.p_value:.2g}, n = {trend.n}"
    )
    return text, significant


def _panel(
    ax,
    x: np.ndarray,
    residual: np.ndarray,
    error: np.ndarray,
    used: np.ndarray,
    night: np.ndarray,
    night_order: np.ndarray,
    labels: dict[int, str],
    *,
    xlabel: str,
    trend: ObservableTrend | None,
    show_trend_text: bool = True,
    note: str = "",
) -> None:
    e = _nonnegative_errorbar_yerr(error)
    finite = np.isfinite(x) & np.isfinite(residual)
    if not np.any(finite):
        ax.text(0.5, 0.5, "no data", transform=ax.transAxes, ha="center", va="center", color="0.4")
        ax.set_xlabel(xlabel, fontsize=9)
        return
    for i, nid in enumerate(night_order):
        m = finite & (night == int(nid))
        good = m & used
        bad = m & ~used
        if np.any(good):
            ax.errorbar(
                x[good], residual[good], yerr=e[good], marker=_night_marker(i),
                markersize=4, linestyle="none", capsize=0, elinewidth=0.6,
                color=_night_color(i), ecolor=_night_color(i), alpha=0.85,
                label=labels.get(int(nid), str(int(nid))),
            )
        if np.any(bad):
            ax.plot(
                x[bad], residual[bad], marker=_night_marker(i), markersize=4,
                linestyle="none", color="0.6", markerfacecolor="none",
                label="excluded" if i == 0 else None,
            )
    if trend is not None:
        xx = np.linspace(np.nanmin(x[finite & used]), np.nanmax(x[finite & used]), 2)
        ax.plot(xx, trend.intercept + trend.slope * xx, color="black", lw=1.2)
    if show_trend_text:
        text, significant = _trend_text(trend)
        if trend is None and note:
            text = note
        ax.text(
            0.02, 0.03, text, transform=ax.transAxes, ha="left", va="bottom",
            fontsize=7.5, color="C3" if significant else "black",
            bbox={"facecolor": "white", "alpha": 0.75, "edgecolor": "none", "pad": 1.5},
        )
    ax.axhline(0.0, color="0.5", lw=0.6, ls="--")
    shown = residual[used] if np.any(used & finite) else residual[finite]
    ax.set_ylim(*y_limits_for_quantity(shown, quantity="magnitude", min_pad=0.005))
    ax.set_xlabel(xlabel, fontsize=9)
    ax.tick_params(labelsize=8)
    # Pixel positions and BJD span a small range far from zero: plain ticks.
    ax.xaxis.set_major_locator(MaxNLocator(5))
    ax.xaxis.set_major_formatter(ScalarFormatter(useOffset=False))
    ax.grid(True, color="lightgray", linestyle="--", lw=0.5)


def _row(
    axes_row,
    sub: Table,
    residuals: ObservableResiduals,
    time_scale: str,
    row_label: str,
) -> None:
    """Observable panels plus the residual against time for one source."""
    night = (
        np.asarray(sub["night_id"]).astype(np.int64)
        if "night_id" in sub.colnames
        else np.zeros(len(sub), dtype=np.int64)
    )
    night_order = unique_night_ids(sub) if "night_id" in sub.colnames else np.array([0])
    labels = _night_labels_from_table(sub, night_order) if "night_id" in sub.colnames else {}
    r, e, used = residuals.residual, residuals.error, residuals.used
    for ax, (col, label) in zip(axes_row, observable_columns(sub).items(), strict=False):
        x = np.asarray(sub[col], dtype=float) if col in sub.colnames else np.full(len(sub), np.nan)
        trend = observable_trend(x, r, used)
        _panel(ax, x, r, e, used, night, night_order, labels, xlabel=label, trend=trend,
               note=residuals.note)
    ax_t = axes_row[len(RESIDUAL_OBSERVABLES)]
    t, t_label = _plot_time_and_label(sub, time_scale)
    _panel(ax_t, t, r, e, used, night, night_order, labels, xlabel=t_label, trend=None,
           show_trend_text=False)
    handles, leg_labels = ax_t.get_legend_handles_labels()
    if handles:
        ax_t.legend(handles, leg_labels, fontsize=7, loc="upper right")
    rms = float(np.std(r[used], ddof=1)) if np.count_nonzero(used) > 1 else float("nan")
    axes_row[0].set_ylabel(f"{row_label}, RMS {1e3 * rms:.1f} mmag\n{_KIND_LABEL[residuals.kind]}", fontsize=9)
    _joint_fit_panel(axes_row[len(RESIDUAL_OBSERVABLES) + 1], joint_fit(sub, residuals))


def _joint_fit_panel(ax, fit: JointFit | None) -> None:
    """Text panel: coefficients of the joint fit in mmag per 1σ."""
    ax.set_axis_off()
    if fit is None:
        ax.text(0.0, 0.95, "Joint fit: too few points", transform=ax.transAxes, va="top", fontsize=8.5)
        return
    ax.text(0.0, 0.98, "Joint fit (all observables at once)\nmmag per 1σ of the observable",
            transform=ax.transAxes, va="top", fontsize=8.5, fontweight="bold")
    y = 0.84
    for term in fit.terms:
        if not term.separable:
            color, note = "0.5", f"  VIF {term.vif:.0f}: not separable"
        elif term.significant:
            color, note = "C3", ""
        else:
            color, note = "black", ""
        value = (f"step {1e3 * term.coefficient:+.1f} ± {1e3 * term.coefficient_err:.1f} mmag"
                 if term.step else
                 f"{1e3 * term.coefficient_std:+.1f} ± {1e3 * term.coefficient_std_err:.1f}")
        ax.text(0.0, y, f"{term.label}\n  {value}, p = {term.p_value:.2g}{note}",
                transform=ax.transAxes, va="top", fontsize=7.5, color=color)
        y -= 0.095
    footer = (f"RMS {1e3 * fit.rms_before:.1f} → {1e3 * fit.rms_after:.1f} mmag\n"
              f"n = {fit.n}, χ²_red = {fit.chi2_reduced:.2f}\n"
              f"red: p < 0.01; grey: VIF > {VIF_LIMIT:g}")
    if fit.dropped:
        footer += f"\nwithout: {', '.join(fit.dropped)}"
    ax.text(0.0, max(y, 0.0), footer, transform=ax.transAxes, va="top", fontsize=7.5)


def _residual_sets(lc: Table, filter_: str, ooi_ids, ephemerides):
    """OOI and check-star rows with their residuals, per object of interest."""
    ids = np.asarray(lc["id"]).astype(int)
    filts = np.asarray(lc["filter"]).astype(str)
    ooi_set = {int(oid) for oid, _name in ooi_ids}
    for oid, name in ooi_ids:
        sub = lc[(ids == int(oid)) & (filts == str(filter_))]
        if len(sub) == 0:
            continue
        res = observable_residuals(sub, ephemerides)
        if res is None or not np.any(np.isfinite(res.residual)):
            continue
        check_id = select_check_star(lc, filter_, int(oid), exclude=ooi_set)
        check_sub = check_res = None
        if check_id is not None:
            check_sub = lc[(ids == check_id) & (filts == str(filter_))]
            check_res = observable_residuals(check_sub)
        yield int(oid), name, sub, res, check_id, check_sub, check_res


def write_residual_joint_fits(
    lc: Table,
    output_dir: str,
    *,
    filter_: str,
    ooi_ids: list[tuple[int, str]],
    ephemerides: dict | None = None,
) -> list[tuple[str, str]]:
    """Joint fits of the OOIs and their check stars to
    ``diagnostics/lightcurves/residuals_joint_fit_<name>_<filter>.ecsv``.

    Returns ``(row label, one-line summary)`` for the terminal.
    """
    if len(lc) == 0:
        return []
    lines: list[tuple[str, str]] = []
    for oid, name, sub, res, check_id, check_sub, check_res in _residual_sets(lc, filter_, ooi_ids, ephemerides):
        title = name or f"id {oid}"
        parts = []
        for role, sid, rows, residuals in (("ooi", oid, sub, res), ("check", check_id, check_sub, check_res)):
            if residuals is None:
                continue
            fit = joint_fit(rows, residuals)
            if fit is None:
                continue
            parts.append(joint_fit_table(fit, source_id=sid, role=role, filter_=filter_))
            label = title if role == "ooi" else f"{title} check star {sid}"
            lines.append((f"{label} ({filter_})", joint_fit_summary(fit)))
        if parts:
            path = diagnostics_dir(output_dir, "lightcurves") / (
                f"residuals_joint_fit_{_sanitize_filename(title)}_{_sanitize_filename(filter_)}.ecsv"
            )
            vstack(parts).write(path, format="ascii.ecsv", overwrite=True)
    return lines


def plot_residuals_vs_observables(
    lc: Table,
    output_dir: str,
    *,
    filter_: str,
    ooi_ids: list[tuple[int, str]],
    ephemerides: dict | None = None,
    file_type: str = "pdf",
    time_scale: str = "bjd_tdb",
) -> list[Path]:
    """One sheet per object of interest: residual vs observables and time.

    Top row: the object of interest. Bottom row: a quiet check star of
    similar brightness outside the comparison ensemble
    (:func:`~ost_photometry.analyze.post_processing.residual_observables.select_check_star`),
    free of the object's own variation. The residual is the differential
    light curve minus its nightly median. Each observable panel shows the
    Theil–Sen trend with its 95 % interval and Spearman's ρ; significant
    trends are written in red. Grey open symbols are excluded points
    (outliers, bad epochs, eclipse windows). x / y are positions on the
    sensor when the frames carry the alignment mapping. The last column is
    the joint fit of the residual on all observables and the time in the
    night (:func:`~ost_photometry.analyze.post_processing.residual_observables.joint_fit`).
    """
    if len(lc) == 0:
        return []
    n_col = len(RESIDUAL_OBSERVABLES) + 2
    paths: list[Path] = []
    for oid, name, sub, res, check_id, check_sub, check_res in _residual_sets(lc, filter_, ooi_ids, ephemerides):
        title = name or f"id {oid}"
        fig, axes = plt.subplots(2, n_col, figsize=(3.4 * n_col, 7.8), sharey="row", squeeze=False,
                                 gridspec_kw={"width_ratios": [1.0] * (n_col - 1) + [1.15]})
        _row(axes[0], sub, res, time_scale, title)
        if check_res is not None:
            _row(axes[1], check_sub, check_res, time_scale, f"check star id {check_id}")
        else:
            for ax in axes[1]:
                ax.set_axis_off()
            axes[1, 0].text(0.0, 0.5, "no check star (no quiet star of similar brightness "
                            "outside the ensemble)", transform=axes[1, 0].transAxes, fontsize=9)
        fig.suptitle(
            f"Residuals vs observables: {title} ({filter_}), check star below "
            "(brighter = up; slopes in mag per unit)",
            fontsize=12,
        )
        fig.tight_layout()
        out = diagnostics_dir(output_dir, "lightcurves")
        path = out / (
            f"residuals_vs_observables_{_sanitize_filename(title)}_"
            f"{_sanitize_filename(filter_)}.{file_type}"
        )
        fig.savefig(path, bbox_inches="tight", format=file_type)
        plt.close(fig)
        paths.append(path)
    return paths


__all__ = ["plot_residuals_vs_observables", "write_residual_joint_fits"]
