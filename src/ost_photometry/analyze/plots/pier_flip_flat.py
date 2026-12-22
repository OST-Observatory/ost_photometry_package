"""Diagnostic sheet of the pier-flip flat correction."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from ...output_layout import diagnostics_dir
from ..pier_flip_flat import FlipFlatModel
from .lightcurves import _sanitize_filename

plt.switch_backend("Agg")


def plot_flip_flat(model: FlipFlatModel, output_dir: str, *, file_type: str = "pdf") -> Path | None:
    """``diagnostics/calibration/pier_flip_flat_<filter>_<night>``.

    Left: fitted odd flat error ε (mmag) over the sensor area covered by the
    stars, with each star's move across the flip (side 0 → side 1, arrow)
    coloured by its measured step. Right: measured star-wise step (common
    mode removed) against the step predicted by ε, 1:1 line; grey: stars
    left out of the fit (variable).
    """
    stars = model.stars
    if len(stars) == 0:
        return None
    x0, y0 = np.asarray(stars["x0"]), np.asarray(stars["y0"])
    x1, y1 = np.asarray(stars["x1"]), np.asarray(stars["y1"])
    step = 1e3 * np.asarray(stars["step"])
    err = 1e3 * np.asarray(stars["step_err"])
    pred = 1e3 * np.asarray(stars["predicted"])
    rejected = np.asarray(stars["rejected"], dtype=bool)

    fig, (ax_map, ax_cmp) = plt.subplots(1, 2, figsize=(14.0, 6.0),
                                         gridspec_kw={"width_ratios": [1.3, 1.0]})
    xs = np.concatenate([x0, x1])
    ys = np.concatenate([y0, y1])
    pad = 0.05 * max(np.ptp(xs), np.ptp(ys), 1.0)
    gx = np.linspace(xs.min() - pad, xs.max() + pad, 160)
    gy = np.linspace(ys.min() - pad, ys.max() + pad, 120)
    gxx, gyy = np.meshgrid(gx, gy)
    eps = 1e3 * model.epsilon(gxx.ravel(), gyy.ravel()).reshape(gxx.shape)
    limit = max(float(np.nanmax(np.abs(eps))), 1.0)
    image = ax_map.pcolormesh(gx, gy, eps, cmap="RdBu_r", vmin=-limit, vmax=limit, shading="auto")
    ax_map.contour(gx, gy, eps, levels=np.linspace(-limit, limit, 9), colors="0.3", linewidths=0.6)
    fig.colorbar(image, ax=ax_map, label="ε [mmag] (fainter = positive)")
    slimit = max(float(np.nanmax(np.abs(step[~rejected]))) if np.any(~rejected) else 1.0, 1.0)
    for k in range(len(stars)):
        color = "0.5" if rejected[k] else plt.cm.coolwarm(0.5 + 0.5 * np.clip(step[k] / slimit, -1, 1))
        ax_map.annotate("", xy=(x1[k], y1[k]), xytext=(x0[k], y0[k]),
                        arrowprops={"arrowstyle": "->", "color": color, "lw": 1.0, "alpha": 0.8})
    ax_map.plot(*model.centre, "k+", markersize=14, markeredgewidth=2, label="rotation centre")
    ax_map.set_aspect("equal")
    ax_map.set_xlabel("x on the sensor [px]")
    ax_map.set_ylabel("y on the sensor [px]")
    ax_map.legend(fontsize=8, loc="upper right", framealpha=0.9)
    ax_map.set_title(f"odd flat error ε (order {model.order}); arrows: stars across the flip",
                     fontsize=10)

    ok = ~rejected
    ax_cmp.errorbar(pred[ok], step[ok], yerr=err[ok], fmt="o", color="tab:blue", markersize=4,
                    capsize=1.5, label="stars in the fit")
    if np.any(rejected):
        ax_cmp.errorbar(pred[rejected], step[rejected], yerr=err[rejected], fmt="o", color="0.6",
                        mfc="none", markersize=4, capsize=1.5, label="left out (variable?)")
    span = np.nanmax(np.abs(np.concatenate([pred, step]))) * 1.1 if len(step) else 1.0
    ax_cmp.plot([-span, span], [-span, span], color="tab:red", linewidth=1.0, label="1 : 1")
    ax_cmp.set_xlim(-span, span)
    ax_cmp.set_ylim(-span, span)
    ax_cmp.set_aspect("equal")
    ax_cmp.set_xlabel("step predicted by ε [mmag]")
    ax_cmp.set_ylabel("measured step, side 1 − side 0 [mmag]")
    ax_cmp.legend(fontsize=8, loc="upper left", framealpha=0.9)
    ax_cmp.set_title(f"star-wise steps: rms {1e3 * model.step_rms_before:.1f} → "
                     f"{1e3 * model.step_rms_after:.1f} mmag after the correction", fontsize=10)
    for ax in (ax_map, ax_cmp):
        ax.grid(True, color="lightgray", linestyle="--")
    fig.suptitle(f"Pier-flip flat correction — {model.filter_}, night JD {model.night}: "
                 f"{model.gradient_text()}", fontsize=11)
    fig.tight_layout()
    path = diagnostics_dir(output_dir, "calibration") / (
        f"pier_flip_flat_{_sanitize_filename(model.filter_)}_{model.night}.{file_type}"
    )
    fig.savefig(path, bbox_inches="tight", format=file_type)
    plt.close(fig)
    return path


__all__ = ["plot_flip_flat"]
