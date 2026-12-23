"""Period search on the differential light curve of one source.

Lomb–Scargle (sinusoid, pulsating and rotating stars) or box least squares
(BLS: transits and eclipses) on ``dmag`` of ``light_curves.ecsv``, the
catalog-free differential product (object / quiet comparison ensemble),
which has the smallest extra scatter. Points flagged as outliers, saturated
or bad epochs stay out. Times are BJD_TDB (JD when no row has one).

Significance: Lomb–Scargle false-alarm probability (Baluev 2008, the
probability that noise alone gives a peak this high), BLS signal detection
efficiency SDE = (peak − mean) / standard deviation of the periodogram.
The FAP assumes white noise. Trends within a night (extinction in Clear,
slow variables) make it far too small, so the Lomb–Scargle result also
carries the red-noise factor β (Pont et al. 2006: scatter of the residuals
binned over 15–60 min against white noise) and the χ² difference to the
best other peak or daily alias (f ± 1, 2 d⁻¹), scaled by χ²_ν β². Below
:data:`ALIAS_DCHI2_LIMIT` the period is ambiguous and not used.
Teaching point: measure the period, do not paste it — and check 2P, since
an eclipsing binary with two similar minima shows up at half its period
in Lomb–Scargle.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from astropy.table import Table

PERIOD_METHODS = ("lombscargle", "bls")

#: BLS trial durations (days); durations of half the shortest trial period
#: or more are skipped.
BLS_DURATIONS = (0.03, 0.045, 0.06, 0.08, 0.11, 0.15, 0.2)

#: Lomb–Scargle: the best period is ambiguous when another peak fits
#: within this χ² (scaled by χ²_ν and β², i.e. ~3σ for independent points).
ALIAS_DCHI2_LIMIT = 10.0

#: A period is not used when the fold leaves a larger part of the cycle
#: without points (largest gap between neighbouring phases, wrap included).
MAX_PHASE_GAP = 0.5

#: Red-noise factor above which the FAP is flagged as too optimistic.
RED_NOISE_BETA_NOTE = 1.5

#: Bin widths (days) for the red-noise factor: 15, 30, 60 min.
RED_NOISE_BIN_DAYS = (15.0 / 1440.0, 30.0 / 1440.0, 60.0 / 1440.0)

#: At most this many trial frequencies (the grid is coarsened beyond; BLS
#: takes ~30 s for 10^6 periods): full resolution up to ~95 d baseline.
MAX_FREQUENCIES = 1_000_000


@dataclass
class PeriodResult:
    """Best period of one source, filter and method."""

    method: str
    period: float
    period_err: float
    #: Reference epoch (BJD_TDB or JD): faintest point of the sinusoid, or
    #: the mid-transit time of the box.
    t0: float
    power: float
    #: Lomb–Scargle false-alarm probability (NaN for BLS).
    fap: float
    #: BLS signal detection efficiency (NaN for Lomb–Scargle).
    sde: float
    #: Semi-amplitude (Lomb–Scargle) or depth (BLS) in mag.
    amplitude: float
    #: Box duration in days (BLS; NaN otherwise).
    duration: float
    n_points: int
    baseline: float
    n_nights: int
    significant: bool
    note: str = ""
    #: Lomb–Scargle: period of the best other peak, its χ² difference to the
    #: best one scaled by χ²_ν β² (NaN for BLS), and the red-noise factor β.
    alias_period: float = float("nan")
    alias_dchi2: float = float("nan")
    red_noise_beta: float = float("nan")
    #: Largest gap between neighbouring phases of the fold (0–1).
    phase_gap: float = float("nan")
    periods: np.ndarray = field(default_factory=lambda: np.array([]), repr=False)
    powers: np.ndarray = field(default_factory=lambda: np.array([]), repr=False)
    time_scale: str = "bjd_tdb"

    @property
    def cycles(self) -> float:
        """Cycles of the period within the time baseline."""
        return self.baseline / self.period if self.period > 0 else 0.0

    @property
    def ambiguous(self) -> bool:
        """Another peak (an alias) fits almost as well (Lomb–Scargle)."""
        return bool(np.isfinite(self.alias_dchi2) and self.alias_dchi2 < ALIAS_DCHI2_LIMIT)

    @property
    def sparse(self) -> bool:
        """The fold leaves more than :data:`MAX_PHASE_GAP` of the cycle empty."""
        return bool(np.isfinite(self.phase_gap) and self.phase_gap > MAX_PHASE_GAP)

    @property
    def usable(self) -> bool:
        """Significant, at least two cycles, the cycle covered and not
        ambiguous: a period, not only a trend or one of several aliases."""
        return (self.significant and self.cycles >= 2.0 and not self.sparse
                and not self.ambiguous)


def largest_phase_gap(t: np.ndarray, period: float) -> float:
    """Largest gap between neighbouring phases of ``t`` folded on
    ``period`` (wrap from the last to the first phase included)."""
    t = np.asarray(t, dtype=float)
    t = t[np.isfinite(t)]
    if t.size == 0 or not (np.isfinite(period) and period > 0):
        return float("nan")
    phase = np.sort(np.mod(t - t[0], period) / period)
    gaps = np.diff(np.concatenate([phase, [phase[0] + 1.0]]))
    return float(gaps.max())


def period_series(sub: Table) -> tuple[np.ndarray, np.ndarray, np.ndarray, str] | None:
    """Times, ``dmag`` (mag, fainter = larger) and errors of the clean points.

    ``sub`` holds the rows of one source and filter. Falls back to
    ``-2.5 log10`` of the relative flux (Clear fallback). ``None`` with
    fewer than 10 points.
    """
    n = len(sub)
    if n == 0:
        return None
    time_scale = "jd"
    t = np.asarray(sub["jd"], dtype=float) if "jd" in sub.colnames else np.full(n, np.nan)
    if "bjd_tdb" in sub.colnames:
        bjd = np.asarray(sub["bjd_tdb"], dtype=float)
        if np.any(np.isfinite(bjd)):
            t, time_scale = bjd, "bjd_tdb"
    if "dmag" in sub.colnames:
        y = np.asarray(sub["dmag"], dtype=float)
        e = (np.abs(np.asarray(sub["dmag_err"], dtype=float)) if "dmag_err" in sub.colnames
             else np.full(n, np.nan))
    elif "flux" in sub.colnames:
        flux = np.asarray(sub["flux"], dtype=float)
        ferr = np.abs(np.asarray(sub["flux_err"], dtype=float)) if "flux_err" in sub.colnames else np.full(n, np.nan)
        with np.errstate(invalid="ignore", divide="ignore"):
            y = -2.5 * np.log10(flux)
            e = 2.5 / np.log(10.0) * ferr / flux
    else:
        return None
    ok = np.isfinite(t) & np.isfinite(y)
    for name in ("flag_outlier", "flag_saturated", "flag_epoch"):
        if name in sub.colnames:
            ok &= ~np.asarray(sub[name], dtype=bool)
    if np.count_nonzero(ok) < 10:
        return None
    t, y, e = t[ok], y[ok], e[ok]
    if not np.all(np.isfinite(e) & (e > 0)):
        e = np.full(y.shape, float(np.std(y)) or 1e-3)
    order = np.argsort(t)
    return t[order], y[order], e[order], time_scale


def red_noise_beta(t: np.ndarray, residuals: np.ndarray,
                   bin_days: tuple[float, ...] = RED_NOISE_BIN_DAYS) -> float:
    """Red-noise factor β of ``residuals`` (Pont, Zucker & Queloz 2006).

    For each bin width the scatter of the bin means (bins with at least 3
    points) is compared with ``σ / sqrt(n)`` of white noise; β is the
    largest ratio, at least 1 (1 = white noise). NaN without enough bins.
    """
    t = np.asarray(t, dtype=float)
    r = np.asarray(residuals, dtype=float)
    sigma = float(np.std(r))
    if r.size < 10 or sigma <= 0:
        return float("nan")
    betas = []
    for width in bin_days:
        labels = np.floor((t - t[0]) / width)
        means, counts = [], []
        for label in np.unique(labels):
            members = labels == label
            if members.sum() >= 3:
                means.append(float(r[members].mean()))
                counts.append(int(members.sum()))
        n_bins = len(means)
        if n_bins > 5:
            expected = sigma / np.sqrt(np.mean(counts)) * np.sqrt(n_bins / (n_bins - 1))
            betas.append(float(np.std(means)) / expected)
    return max([1.0] + betas) if betas else float("nan")


def _best_alias(freq: np.ndarray, power: np.ndarray, i: int, baseline: float) -> int | None:
    """Index of the highest peak outside the best peak (±1.5 / baseline)."""
    outside = np.abs(freq - freq[i]) > 1.5 / baseline
    if not outside.any():
        return None
    return int(np.argmax(np.where(outside, power, -np.inf)))


#: Daily aliases compared explicitly (cycles per day): with a short
#: baseline (two nights) they lie within ±1.5 / baseline of the best peak.
DAILY_ALIAS_OFFSETS = (-2.0, -1.0, 1.0, 2.0)

#: Half width (cycles per day) of the window around ``f ± k`` searched for
#: the alias peak.
DAILY_ALIAS_WINDOW = 0.25


def _daily_aliases(freq: np.ndarray, power: np.ndarray, i: int) -> list[int]:
    """Index of the highest peak near each daily alias ``f_i ± 1, 2`` d⁻¹."""
    out = []
    for k in DAILY_ALIAS_OFFSETS:
        near = np.abs(freq - (freq[i] + k)) < DAILY_ALIAS_WINDOW
        if near.any():
            out.append(int(np.flatnonzero(near)[np.argmax(power[near])]))
    return out


def _frequency_grid(baseline: float, min_period: float, max_period: float, df: float):
    f_min, f_max = 1.0 / max_period, 1.0 / min_period
    n = int(np.ceil((f_max - f_min) / df)) + 1
    capped = n > MAX_FREQUENCIES
    n = min(max(n, 100), MAX_FREQUENCIES)
    return np.linspace(f_min, f_max, n), capped


def _peak_hwhm(x: np.ndarray, power: np.ndarray, i: int) -> float:
    """Half width at half maximum of the peak at index ``i`` (units of x)."""
    half = power[i] - 0.5 * (power[i] - np.median(power))
    lo = i
    while lo > 0 and power[lo] > half:
        lo -= 1
    hi = i
    while hi < len(power) - 1 and power[hi] > half:
        hi += 1
    return 0.5 * abs(x[hi] - x[lo])


def search_period(
    sub: Table,
    method: str = "lombscargle",
    *,
    min_period: float | None = None,
    max_period: float | None = None,
    oversample: float = 10.0,
    fap_limit: float = 1e-3,
    sde_limit: float = 7.0,
) -> PeriodResult | None:
    """Best period of the light curve in ``sub`` (one source, one filter).

    ``min_period`` defaults to 0.05 d (Lomb–Scargle) or 0.3 d (BLS: box
    durations up to half of it), ``max_period`` to the time baseline
    (Lomb–Scargle) or half of it (BLS: two events at least). Significant:
    FAP < ``fap_limit`` (Lomb–Scargle) or SDE > ``sde_limit`` (BLS).
    ``None`` without at least 10 clean points or a usable period range.
    """
    from astropy.timeseries import BoxLeastSquares, LombScargle

    if method not in PERIOD_METHODS:
        raise ValueError(f"method must be one of {PERIOD_METHODS}, got {method!r}")
    series = period_series(sub)
    if series is None:
        return None
    t, y, e, time_scale = series
    baseline = float(t[-1] - t[0])
    n_nights = int(np.unique(np.floor(t)).size)
    if baseline <= 0:
        return None
    if min_period is None:
        p_min = 0.05 if method == "lombscargle" else 0.3
    else:
        p_min = float(min_period)
    p_max = (baseline if method == "lombscargle" else 0.5 * baseline) if max_period is None else float(max_period)
    notes = []
    if p_max <= p_min:
        if method == "bls":
            return None
        p_max = 2.0 * p_min
    durations = np.array([d for d in BLS_DURATIONS if d < 0.5 * p_min] or [0.25 * p_min])
    # Lomb–Scargle peak width ~1/T; a box of duration d needs a phase
    # step below d over the baseline: df ~ d / T^2 (astropy autoperiod).
    df = (1.0 / (oversample * baseline) if method == "lombscargle"
          else float(durations.min()) / baseline**2)
    freq, capped = _frequency_grid(baseline, p_min, p_max, df)
    periods = 1.0 / freq
    if capped:
        notes.append(f"trial grid coarsened to {MAX_FREQUENCIES} periods: narrow the period range "
                     "(light_curve_period_min / _max) for a long baseline")

    if method == "lombscargle":
        ls = LombScargle(t, y, e)
        power = ls.power(freq)
        i = int(np.nanargmax(power))
        f_best = float(freq[i])
        fap = float(ls.false_alarm_probability(power[i], minimum_frequency=freq[0],
                                               maximum_frequency=freq[-1], method="baluev"))
        phase = np.linspace(0.0, 1.0, 400, endpoint=False)
        t_grid = t[0] + phase / f_best
        model = ls.model(t_grid, f_best)
        t0 = float(t_grid[int(np.argmax(model))])  # faintest (largest dmag)
        amplitude = 0.5 * float(np.ptp(model))
        rms = float(np.std(y - ls.model(t, f_best)))
        # Horne & Baliunas (1986): sigma_f = 3 sigma / (4 sqrt(N) T A)
        sigma_f = 3.0 * rms / (4.0 * np.sqrt(len(t)) * baseline * max(amplitude, 1e-12))
        period_err = sigma_f / f_best**2
        residuals = y - ls.model(t, f_best)
        beta = red_noise_beta(t, residuals)
        #   'standard' power: chi2 = chi2_ref (1 - power), chi2_ref about the mean
        weights = 1.0 / e**2
        chi2_ref = float(np.sum(weights * (y - np.average(y, weights=weights)) ** 2))
        chi2_nu = chi2_ref * (1.0 - float(power[i])) / max(len(t) - 3, 1)
        power = np.asarray(power)
        j = _best_alias(freq, power, i, baseline)
        rivals = ([] if j is None else [j]) + (_daily_aliases(freq, power, i) if n_nights > 1 else [])
        alias_period = alias_dchi2 = float("nan")
        if rivals:
            #   the rival that fits best: the generic second peak, or a daily
            #   alias hidden inside ±1.5 / baseline of a two-night series
            j = max(rivals, key=lambda k: power[k])
            alias_period = float(1.0 / freq[j])
            scale = max(chi2_nu, 1.0) * (beta if np.isfinite(beta) else 1.0) ** 2
            alias_dchi2 = chi2_ref * float(power[i] - power[j]) / scale
        result = PeriodResult(
            method=method, period=1.0 / f_best, period_err=float(period_err), t0=t0,
            power=float(power[i]), fap=fap, sde=float("nan"), amplitude=amplitude,
            duration=float("nan"), n_points=len(t), baseline=baseline, n_nights=n_nights,
            significant=bool(fap < fap_limit), periods=periods, powers=np.asarray(power),
            time_scale=time_scale, alias_period=alias_period, alias_dchi2=alias_dchi2,
            red_noise_beta=beta,
        )
        if result.significant and np.isfinite(beta) and beta > RED_NOISE_BETA_NOTE:
            notes.append(f"correlated noise (β = {beta:.1f}): the FAP is too small")
        if result.significant and result.ambiguous:
            notes.append(f"ambiguous: P = {alias_period:.5g} d fits nearly as well "
                         f"(Δχ² = {alias_dchi2:.1f} after χ²_ν β²): fold both, more nights")
        if result.usable:
            notes.append("eclipsing binary? two similar minima give P/2: check the fold on 2P")
    else:
        flux = 10.0 ** (-0.4 * y)
        flux_err = flux * 0.4 * np.log(10.0) * e
        bls = BoxLeastSquares(t, flux, flux_err)
        result_bls = bls.power(periods[::-1], durations, objective="likelihood")
        power = np.asarray(result_bls.power)[::-1]
        i = int(np.nanargmax(power))
        spread = float(np.nanstd(power))
        sde = float((power[i] - np.nanmean(power)) / spread) if spread > 0 else float("nan")
        j = len(periods) - 1 - i
        depth = float(result_bls.depth[j])
        result = PeriodResult(
            method=method, period=float(periods[i]),
            period_err=float(_peak_hwhm(periods, power, i)),
            t0=float(result_bls.transit_time[j]), power=float(power[i]), fap=float("nan"),
            sde=sde,
            amplitude=float(-2.5 * np.log10(max(1.0 - depth, 1e-6))),
            duration=float(result_bls.duration[j]), n_points=len(t), baseline=baseline,
            n_nights=n_nights, significant=bool(np.isfinite(sde) and sde > sde_limit),
            periods=periods, powers=power, time_scale=time_scale,
        )
    result.phase_gap = largest_phase_gap(t, result.period)
    if result.significant and result.sparse:
        notes.append(f"phase coverage: {result.phase_gap:.0%} of the cycle has no points; "
                     "the period is not constrained, observe other phases")
    if result.significant and n_nights > 1:
        aliases = [1.0 / abs(1.0 / result.period + k) for k in (-1.0, 1.0)
                   if abs(1.0 / result.period + k) > 1e-6]
        notes.append("daily aliases at " + ", ".join(f"{a:.4g}" for a in sorted(aliases))
                     + " d: compare the folds")
        if n_nights == 2:
            notes.append("two nights: which daily alias wins depends on the zero point from "
                         "night to night; confirm with a third night")
    if result.period > 0.5 * baseline:
        notes.append(f"period > half the baseline ({baseline:.2f} d): fewer than two cycles, "
                     "not used for folding; needs more nights")
    if n_nights == 1:
        notes.append("one night only")
    result.note = "; ".join(notes)
    return result


def period_summary(result: PeriodResult) -> str:
    """One line for the terminal."""
    if result.method == "lombscargle":
        significance = f"FAP {result.fap:.1e}"
        size = f"semi-amplitude {1e3 * result.amplitude:.1f} mmag"
    else:
        significance = f"SDE {result.sde:.1f}"
        size = f"depth {1e3 * result.amplitude:.1f} mmag, duration {24 * result.duration:.2f} h"
    if result.usable:
        verdict = "significant"
    elif result.significant and result.ambiguous:
        verdict = "significant variation, period ambiguous"
    elif result.significant and result.sparse and result.cycles >= 2.0:
        verdict = "significant variation, cycle not covered: no period"
    elif result.significant:
        verdict = "significant variation, but fewer than two cycles: no period"
    else:
        verdict = "not significant"
    text = (f"{result.method}: P = {result.period:.6f} ± {result.period_err:.6f} d, {significance}"
            f" ({verdict}), {size}, "
            f"{result.n_points} points in {result.n_nights} night(s)")
    if result.note:
        text += f"; {result.note}"
    return text


def period_results_table(rows: list[tuple[int, str, str, PeriodResult]]) -> Table:
    """``period_search.ecsv``: one row per (source, filter, method)."""
    names = ("id", "object_name", "filter", "method", "period", "period_err", "t0", "time_scale",
             "power", "fap", "sde", "amplitude_mag", "duration_d", "n_points", "n_nights",
             "baseline_d", "red_noise_beta", "alias_period", "alias_dchi2", "phase_gap",
             "significant", "ambiguous", "usable", "note")
    data = [
        (int(sid), str(name), str(filt), r.method, r.period, r.period_err, r.t0, r.time_scale,
         r.power, r.fap, r.sde, r.amplitude, r.duration, r.n_points, r.n_nights, r.baseline,
         r.red_noise_beta, r.alias_period, r.alias_dchi2, r.phase_gap, r.significant,
         r.ambiguous, r.usable, r.note)
        for sid, name, filt, r in rows
    ]
    dtypes = (np.int64, "U64", "U16", "U16", float, float, float, "U8", float, float, float,
              float, float, np.int64, np.int64, float, float, float, float, float, bool, bool,
              bool, "U400")
    return Table(rows=data or None, names=names, dtype=dtypes)


__all__ = [
    "ALIAS_DCHI2_LIMIT",
    "BLS_DURATIONS",
    "MAX_PHASE_GAP",
    "PERIOD_METHODS",
    "PeriodResult",
    "period_results_table",
    "period_series",
    "largest_phase_gap",
    "period_summary",
    "red_noise_beta",
    "search_period",
]
