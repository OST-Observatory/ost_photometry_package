"""Electronic setups and the choice of bias / dark frames.

Bias and dark frames depend on the camera electronics (camera, binning,
readout mode, gain, offset, sensor temperature) but not on how the camera
is mounted, so they can be reused across nights. Consumers (light or flat
frames of one electronic setup and night) get the bias / dark frames of
the nearest night that covers their exposure times.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np
from astropy.table import Table

from ...camera_specs import (
    UNKNOWN_READOUT_MODE,
    ReadoutModeRule,
    assumed_readout_mode,
    catalog_readout_modes,
)
from .classify import BIAS, DARK
from .setup_keys import electronic_key, sensor_temperature, temperature_clusters

#: Bias levels of two placeholder labels (MaxIm "Fast" / "Normal") differ
#: when they are this many times the frames' noise apart.
LABEL_SPLIT_NOISE = 5.0


def _float(value: object) -> float:
    try:
        number = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return float("nan")
    return number if math.isfinite(number) else float("nan")


def night_of(jd: float) -> str:
    """Night label ``YYYYMMDD`` (date of the evening; split at local noon UT)."""
    if not math.isfinite(jd):
        return "nodate"
    from astropy.time import Time

    return Time(jd - 0.5, format="jd").datetime.strftime("%Y%m%d")


def _split_placeholder_labels(rows: list[dict], keys: list[str]) -> list[str]:
    """Keep placeholder labels apart only where their bias levels differ.

    Setups with an unknown readout mode (MaxIm "Fast" / "Normal") merge the
    labels: they are an exposure-tab setting and leave the QHY readout
    alone. If the bias frames of two labels of one setup still differ in
    level by more than :data:`LABEL_SPLIT_NOISE` times their noise, the label
    did change the readout, and the setup is split by it.
    """
    out = list(keys)
    marker = f"|{UNKNOWN_READOUT_MODE}|"
    for key in dict.fromkeys(k for k in keys if marker in k):
        idx = [i for i, k in enumerate(keys) if k == key]
        levels: dict[str, list[tuple[float, float]]] = {}
        for i in idx:
            row = rows[i]
            if str(row.get("frame_type", "")) != BIAS:
                continue
            level = _float(row.get("stat_median"))
            noise = _float(row.get("stat_noise"))
            if math.isfinite(level):
                label = str(row.get("readoutm", "")).strip() or "-"
                levels.setdefault(label, []).append((level, noise))
        if len(levels) < 2:
            continue
        medians = {lab: float(np.median([v for v, _n in vals])) for lab, vals in levels.items()}
        noise = float(np.nanmedian([n for vals in levels.values() for _v, n in vals]))
        if not math.isfinite(noise) or noise <= 0:
            continue
        if max(medians.values()) - min(medians.values()) <= LABEL_SPLIT_NOISE * noise:
            continue
        for i in idx:
            label = str(rows[i].get("readoutm", "")).strip() or "-"
            out[i] = key.replace(marker, f"|{UNKNOWN_READOUT_MODE}-{label.lower()}|")
    return out


def _unknown_mode(mode: str, camera: str) -> bool:
    """Setup-key mode field that does not name the readout mode: a MaxIm
    placeholder (``unknown``, ``unknown-fast`` after a label split) or no
    ``READOUTM`` (``default``) for a camera with selectable modes."""
    if mode == UNKNOWN_READOUT_MODE or mode.startswith(f"{UNKNOWN_READOUT_MODE}-"):
        return True
    return mode == "default" and bool(catalog_readout_modes(camera))


def _apply_mode_rules(rows: list[dict], keys: list[str], rules: Sequence[ReadoutModeRule]
                      ) -> tuple[list[str], list[str], list[str]]:
    """``overrides.readout_modes``: the mode of a rule replaces an unknown one.

    Returns the keys, per frame the assumption (``"readout mode ... "`` or
    ``""``) and the assumed driver name (or ``""``).
    """
    out, texts, modes = list(keys), [""] * len(keys), [""] * len(keys)
    if not rules:
        return out, texts, modes
    for i, key in enumerate(keys):
        parts = key.split("|")
        if len(parts) != 5 or not _unknown_mode(parts[2], parts[0]):
            continue
        rule = assumed_readout_mode(rules, parts[0], night_of(_float(rows[i].get("jd"))))
        if rule is None:
            continue
        parts[2] = rule.key
        out[i] = "|".join(parts)
        texts[i] = f"readout mode {rule.mode} (overrides.readout_modes)"
        modes[i] = rule.mode
    return out, texts, modes


@dataclass
class _Level:
    level: float
    noise: float
    source: str


def _setup_level(rows: list[dict], idx: list[int]) -> _Level | None:
    """Raw level of a setup's bias frames, else of its shortest darks
    (frames excluded from the plan do not count)."""
    def stats(members: list[int]) -> _Level | None:
        values = [(_float(rows[i].get("stat_median")), _float(rows[i].get("stat_noise")))
                  for i in members]
        values = [(v, n) for v, n in values if math.isfinite(v)]
        if not values:
            return None
        noises = [n for _v, n in values if math.isfinite(n)]
        return _Level(float(np.median([v for v, _n in values])),
                      float(np.median(noises)) if noises else float("nan"), "")

    usable = [i for i in idx if not bool(rows[i].get("excluded", False))
              and math.isfinite(_float(rows[i].get("stat_median")))]
    found = stats([i for i in usable if str(rows[i].get("frame_type", "")) == BIAS])
    if found is not None:
        found.source = "bias"
        return found
    darks = [i for i in usable if str(rows[i].get("frame_type", "")) == DARK
             and math.isfinite(_float(rows[i].get("exptime")))]
    if not darks:
        return None
    shortest = min(_float(rows[i].get("exptime")) for i in darks)
    tolerance = dark_exptime_tolerance(shortest, 0.5, 0.05)
    found = stats([i for i in darks if abs(_float(rows[i].get("exptime")) - shortest) <= tolerance])
    if found is not None:
        found.source = f"{shortest:g} s darks"
    return found


def _match_modes_by_level(rows: list[dict], keys: list[str]
                          ) -> tuple[list[str], list[str], list[str], list[str]]:
    """Setups with an unknown readout mode joined to the one known mode of
    the same camera, binning, gain and offset whose raw level agrees.

    The level is that of the bias frames, else of the shortest darks
    (dark current is neglected). Levels agree within
    :data:`LABEL_SPLIT_NOISE` times the frames' noise; the setup is joined
    only when exactly one known mode agrees. Returns keys, assumptions,
    assumed driver names and notes on setups left alone.
    """
    out, texts, modes = list(keys), [""] * len(keys), [""] * len(keys)
    notes: list[str] = []
    groups: dict[str, list[int]] = {}
    for i, key in enumerate(keys):
        groups.setdefault(key, []).append(i)
    parts = {k: k.split("|") for k in groups}
    for key, p in parts.items():
        if len(p) != 5 or not _unknown_mode(p[2], p[0]):
            continue
        candidates = [q for q, r in parts.items()
                      if len(r) == 5 and (r[0], r[1], r[3], r[4]) == (p[0], p[1], p[3], p[4])
                      and not _unknown_mode(r[2], r[0])]
        if not candidates:
            continue
        names = ", ".join(sorted(parts[q][2] for q in candidates))
        own = _setup_level(rows, groups[key])
        if own is None:
            notes.append(f"setup {key}: readout mode not in the headers and no bias / darks "
                         f"to compare with the known modes ({names}); set it in "
                         "overrides.readout_modes")
            continue
        agree = []
        for q in candidates:
            other = _setup_level(rows, groups[q])
            if other is None:
                continue
            noises = [n for n in (own.noise, other.noise) if math.isfinite(n)]
            noise = float(np.median(noises)) if noises else float("nan")
            if math.isfinite(noise) and noise > 0 and (
                    abs(own.level - other.level) <= LABEL_SPLIT_NOISE * noise):
                agree.append(q)
        if len(agree) != 1:
            why = ("several known modes have the same level" if agree
                   else "no known mode has the same level")
            notes.append(f"setup {key}: readout mode not in the headers, {why} "
                         f"({own.source} {own.level:.0f} ADU; modes {names}); set it in "
                         "overrides.readout_modes")
            continue
        target = agree[0]
        labels = [str(rows[i].get("readoutm", "")).strip() for i in groups[target]]
        labels = [label for label in labels if label]
        raw = max(set(labels), key=labels.count) if labels else parts[target][2]
        for i in groups[key]:
            out[i] = target
            texts[i] = f"readout mode {raw} (bias level)"
            modes[i] = raw
    return out, texts, modes, notes


#: Gain and offset fields of :func:`electronic_key` (``g<gain>``, ``o<offset>``).
_SETTING_NAMES = {3: "gain", 4: "offset"}


def _fill_unknown_settings(keys: list[str]) -> tuple[list[str], list[str]]:
    """Setup keys with an unknown gain / offset (``g-``, ``o-``: not in the
    header) mapped onto the one setup of the same camera, binning and
    readout mode whose known settings agree and that knows more of them;
    left alone when there are several such setups (ambiguous). Returns the
    keys and per frame the assumed settings (``"offset 0"``, or ``""``).
    """
    parts = {k: k.split("|") for k in dict.fromkeys(keys)}

    def unknown(field: str) -> bool:
        return field[1:] == "-"

    def n_known(p: list[str]) -> int:
        return sum(not unknown(p[i]) for i in _SETTING_NAMES)

    def covers(general: list[str], specific: list[str]) -> bool:
        """``specific`` is ``general`` with (some) unknown settings known."""
        return (len(general) == len(specific) == 5 and general[:3] == specific[:3]
                and all(unknown(general[i]) or general[i] == specific[i] for i in _SETTING_NAMES)
                and n_known(specific) > n_known(general))

    mapping: dict[str, tuple[str, str]] = {}
    for key, p in parts.items():
        if len(p) != 5 or not any(unknown(p[i]) for i in _SETTING_NAMES):
            continue
        candidates = [k for k, q in parts.items() if covers(p, q)]
        most_specific = [k for k in candidates
                         if not any(covers(parts[k], parts[c]) for c in candidates)]
        if len(most_specific) != 1:
            continue
        target = parts[most_specific[0]]
        text = ", ".join(f"{name} {target[i][1:]}" for i, name in _SETTING_NAMES.items()
                         if unknown(p[i]) and not unknown(target[i]))
        mapping[key] = (most_specific[0], text)
    return ([mapping.get(k, (k, ""))[0] for k in keys],
            [mapping.get(k, (k, ""))[1] for k in keys])


def add_electronic_ids(table: Table, *, temp_tolerance: float = 2.0,
                       readout_mode_rules: Sequence[ReadoutModeRule] = ()) -> Table:
    """Add ``electronic_id`` (setup key plus temperature cluster) and ``night``.

    Readout modes the headers do not name (MaxIm placeholders, no
    ``READOUTM`` for a camera with modes) come from ``readout_mode_rules``
    (``overrides.readout_modes``) or, failing that, from the one known mode
    of the same settings whose bias level agrees (:func:`_match_modes_by_level`;
    columns ``assumed_settings``, ``assumed_readout_mode``; setups left alone
    are listed in ``meta["readout_mode_notes"]``). Remaining placeholder
    labels are merged unless their bias levels differ
    (:func:`_split_placeholder_labels`). Frames without gain / offset in the
    header join the setup of the other frames of their camera when that is
    unambiguous (:func:`_fill_unknown_settings`).
    """
    out = table.copy()
    rows = [dict(zip(out.colnames, r, strict=True)) for r in out]
    keys, mode_texts, modes = _apply_mode_rules(rows, [electronic_key(r) for r in rows],
                                                readout_mode_rules)
    keys = _split_placeholder_labels(rows, keys)
    keys, level_texts, level_modes, notes = _match_modes_by_level(rows, keys)
    keys, assumed = _fill_unknown_settings(keys)
    texts = ["; ".join(x for x in parts if x)
             for parts in zip(mode_texts, level_texts, assumed, strict=True)]
    out["assumed_settings"] = np.array(texts, dtype=str)
    out["assumed_readout_mode"] = np.array([a or b for a, b in zip(modes, level_modes, strict=True)],
                                           dtype=str)
    out.meta["readout_mode_notes"] = notes
    temps = [sensor_temperature(r) for r in rows]
    ids = [""] * len(rows)
    for key in dict.fromkeys(keys):
        idx = [i for i, k in enumerate(keys) if k == key]
        labels = temperature_clusters([temps[i] for i in idx], temp_tolerance)
        for cluster in set(labels):
            members = [idx[j] for j, lab in enumerate(labels) if lab == cluster]
            values = [temps[i] for i in members if math.isfinite(temps[i])]
            suffix = f"t{np.median(values):+.0f}" if values else "t?"
            for i in members:
                ids[i] = f"{key}|{suffix}"
    out["electronic_id"] = np.array(ids, dtype=str)
    out["night"] = np.array([night_of(_float(r.get("jd"))) for r in rows], dtype=str)
    return out


@dataclass
class CalibrationSet:
    """Bias or dark frames of one electronic setup and night."""

    set_id: str
    kind: str
    electronic_id: str
    night: str
    frame_ids: list[str] = field(default_factory=list)
    exptimes: list[float] = field(default_factory=list)
    jd: float = float("nan")
    #: Observation runs of the frames (archive or directory names)
    runs: list[str] = field(default_factory=list)

    def describe(self) -> str:
        """Night and source run(s), for reports."""
        runs = f" (run {', '.join(self.runs)})" if self.runs else ""
        return f"night {self.night}{runs}"


@dataclass
class DarkAssignment:
    """Bias / dark sets chosen for the consumers of one setup and night."""

    electronic_id: str
    night: str
    exptimes: list[float]
    bias: CalibrationSet | None = None
    darks: CalibrationSet | None = None
    missing_exptimes: list[float] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)


def calibration_sets(frames: Table, kind: str) -> list[CalibrationSet]:
    """Bias or dark sets (one per electronic id and night)."""
    sets: dict[tuple[str, str], CalibrationSet] = {}
    for row in frames:
        if str(row["frame_type"]) != kind:
            continue
        key = (str(row["electronic_id"]), str(row["night"]))
        entry = sets.get(key)
        if entry is None:
            prefix = "B" if kind == BIAS else "D"
            entry = CalibrationSet("", kind, key[0], key[1])
            entry.set_id = f"{prefix}_{key[1]}"
            sets[key] = entry
        entry.frame_ids.append(str(row["frame_id"]))
        run = str(row["run"]).strip() if "run" in frames.colnames else ""
        if run and run not in entry.runs:
            entry.runs.append(run)
        exptime = _float(row["exptime"])
        if math.isfinite(exptime):
            entry.exptimes.append(exptime)
    for entry in sets.values():
        jds = [_float(r["jd"]) for r in frames if str(r["frame_id"]) in set(entry.frame_ids)]
        jds = [j for j in jds if math.isfinite(j)]
        entry.jd = float(np.median(jds)) if jds else float("nan")
        entry.exptimes = sorted(set(round(e, 3) for e in entry.exptimes))
    # Unique, readable ids per kind.
    counter: dict[str, int] = {}
    for entry in sorted(sets.values(), key=lambda e: (e.night, e.electronic_id)):
        counter[entry.night] = counter.get(entry.night, 0) + 1
        entry.set_id = f"{entry.set_id}_{counter[entry.night]:02d}"
    return list(sets.values())


def dark_exptime_tolerance(exptime: float, absolute: float = 0.5, fraction: float = 0.0) -> float:
    """Allowed dark / light exposure difference: ``max(absolute, fraction * exptime)``.

    A dark of 120 s fits a 123 s light: the extra dark current of a cooled
    CMOS (~0.003 e-/s) is far below the read noise.
    """
    return max(float(absolute), float(fraction) * abs(float(exptime)))


def _covers(darks: CalibrationSet, exptime: float, tolerance: float, bias_ok: bool,
            fraction: float = 0.0) -> bool:
    tolerance = dark_exptime_tolerance(exptime, tolerance, fraction)
    if any(abs(d - exptime) <= tolerance for d in darks.exptimes):
        return True
    # Dark scaling needs a bias and a longer dark (never scale up).
    return bias_ok and any(d >= exptime for d in darks.exptimes)


UNKNOWN_TEMPERATURE = "t?"


def _setup_and_temperature(electronic_id: str) -> tuple[str, str]:
    """Electronic key and temperature suffix (``t-30``, ``t?``) of an id."""
    key, _sep, suffix = electronic_id.rpartition("|")
    return key, suffix


def _temperature_text(electronic_id: str) -> str:
    suffix = _setup_and_temperature(electronic_id)[1]
    return "unknown temperature" if suffix == UNKNOWN_TEMPERATURE else f"{suffix[1:]} C"


def _relaxed(entry: CalibrationSet, eid: str) -> bool:
    """Same setup, temperature unknown on one side (``match_any_temperature``)."""
    key, suffix = _setup_and_temperature(eid)
    entry_key, entry_suffix = _setup_and_temperature(entry.electronic_id)
    return (entry.electronic_id != eid and entry_key == key
            and UNKNOWN_TEMPERATURE in (suffix, entry_suffix))


def _choose_bias_dark(
    eid: str, night: str, exptimes: list[float], centre: float,
    bias_sets: list[CalibrationSet], dark_sets: list[CalibrationSet], *,
    exptime_tolerance: float, exptime_tolerance_fraction: float, window_days: float,
) -> DarkAssignment:
    """Nearest bias and covering darks among the given sets (see
    :func:`assign_bias_dark`)."""
    result = DarkAssignment(eid, night, exptimes)

    def distance(entry: CalibrationSet) -> float:
        if not (math.isfinite(entry.jd) and math.isfinite(centre)):
            return float("inf")
        return abs(entry.jd - centre)

    all_biases = sorted(bias_sets, key=distance)
    biases = [b for b in all_biases if distance(b) <= window_days]
    bias_outside = not biases and bool(all_biases) and math.isfinite(distance(all_biases[0]))
    result.bias = biases[0] if biases else (all_biases[0] if bias_outside else None)
    all_darks = sorted(dark_sets, key=distance)
    darks = [d for d in all_darks if distance(d) <= window_days]
    bias_ok = result.bias is not None

    def covering(candidates: list[CalibrationSet]) -> list[CalibrationSet]:
        return [d for d in candidates
                if all(_covers(d, e, exptime_tolerance, bias_ok, exptime_tolerance_fraction)
                       for e in exptimes)]

    full = covering(darks)
    outside = [] if full else covering([d for d in all_darks if d not in darks])
    if full:
        result.darks = full[0]
    elif outside:
        result.darks = outside[0]
        result.notes.append(
            f"darks {outside[0].describe()} are {distance(outside[0]):.0f} days away "
            f"(outside the {window_days:g}-day window, but the only ones with matching "
            "exposure times)"
        )
    elif darks:
        result.darks = darks[0]
    if result.darks is None:
        result.missing_exptimes = list(exptimes)
        result.notes.append("no dark frames for this electronic setup in the window")
    else:
        result.missing_exptimes = [
            e for e in exptimes
            if not _covers(result.darks, e, exptime_tolerance, bias_ok,
                           exptime_tolerance_fraction)
        ]
        if result.darks.night != night and not outside:
            result.notes.append(f"darks from {result.darks.describe()}")
    if result.bias is None:
        result.notes.append("no bias frames (dark scaling impossible)")
    elif bias_outside:
        #   like darks: a bias of the setup taken later (missing_calibrations.ecsv)
        result.notes.append(
            f"bias {result.bias.describe()} is {distance(result.bias):.0f} days away (outside "
            f"the {window_days:g}-day window, the nearest of this setup)"
        )
    elif result.bias.night != night:
        result.notes.append(f"bias from {result.bias.describe()}")
    if result.missing_exptimes:
        result.notes.append(
            "no usable dark for exposure(s) "
            + ", ".join(f"{e:g} s" for e in result.missing_exptimes)
            + " (1_fetch.py with an archive login searches them with the dark finder)"
        )
    return result


def _calibration_score(result: DarkAssignment) -> tuple[int, int]:
    """Fewer missing exposure times first, then with a bias."""
    return (len(result.missing_exptimes) + (100 if result.darks is None else 0),
            0 if result.bias is not None else 1)


def assign_bias_dark(
    consumers: Table,
    frames: Table,
    *,
    exptime_tolerance: float = 0.5,
    exptime_tolerance_fraction: float = 0.0,
    window_days: float = 30.0,
    match_any_temperature: bool = False,
) -> list[DarkAssignment]:
    """Choose bias / dark sets for every (electronic id, night) of ``consumers``.

    ``consumers`` are light or flat frames with ``electronic_id`` / ``night``;
    ``frames`` hold the classified bias and dark frames. The nearest night
    (within ``window_days``) whose darks cover all consumer exposure times
    wins; then the nearest covering night outside the window (darks found
    with the archive's dark finder can be older); otherwise the nearest dark
    night is used and the uncovered exposure times are reported. The bias is
    the nearest within the window, else the nearest of the setup at all
    (with a note).

    ``match_any_temperature``: when the sets of the same temperature leave
    exposure times or the bias uncovered, a set of the same setup is also
    taken if the temperature is unknown on one side (frames without
    CCD-TEMP / SET-TEMP), with a note naming both temperatures.
    """
    bias_sets = calibration_sets(frames, BIAS)
    dark_sets = calibration_sets(frames, DARK)
    groups: dict[tuple[str, str], list[int]] = {}
    for i, row in enumerate(consumers):
        groups.setdefault((str(row["electronic_id"]), str(row["night"])), []).append(i)
    assignments: list[DarkAssignment] = []
    jd_all = np.asarray(consumers["jd"], dtype=float)
    exp_all = np.asarray(consumers["exptime"], dtype=float)
    options = {"exptime_tolerance": exptime_tolerance,
               "exptime_tolerance_fraction": exptime_tolerance_fraction,
               "window_days": window_days}
    for (eid, night), idx in groups.items():
        times = jd_all[idx]
        centre = float(np.nanmedian(times)) if np.isfinite(times).any() else float("nan")
        exptimes = sorted(set(round(float(e), 3) for e in exp_all[idx] if math.isfinite(e)))
        result = _choose_bias_dark(
            eid, night, exptimes, centre,
            [b for b in bias_sets if b.electronic_id == eid],
            [d for d in dark_sets if d.electronic_id == eid], **options)
        if match_any_temperature and _calibration_score(result) != (0, 0):
            relaxed = _choose_bias_dark(
                eid, night, exptimes, centre,
                [b for b in bias_sets if b.electronic_id == eid or _relaxed(b, eid)],
                [d for d in dark_sets if d.electronic_id == eid or _relaxed(d, eid)],
                **options)
            if _calibration_score(relaxed) < _calibration_score(result):
                used = [s for s in (relaxed.bias, relaxed.darks)
                        if s is not None and s.electronic_id != eid]
                relaxed.notes.insert(0, (
                    f"sensor temperature unknown: frames at {_temperature_text(eid)}, "
                    + ", ".join(f"{s.kind} at {_temperature_text(s.electronic_id)}" for s in used)
                    + " (unknown_temperature_policy='match_any')"
                ))
                result = relaxed
        assignments.append(result)
    return assignments


def short_darks_as_bias(frames: Table, max_exptime: float | None = 1.0) -> list[str]:
    """Use very short darks as bias where a setup has no bias frames.

    A dark of at most ``max_exptime`` seconds of a cooled camera is a bias
    plus a negligible dark current (QHY600 at -10 C: ~0.002 e-/s). When an
    electronic setup has no bias frames but such short darks **and** longer
    darks, the short ones become its bias (``frame_type`` and
    ``type_note`` updated in place), so the longer darks can be scaled to
    the light exposure times. With only short darks they stay darks (the
    flats need them). Manual overrides are kept; ``None`` switches this off.
    Returns report lines.
    """
    if max_exptime is None or not len(frames):
        return []
    kinds = np.asarray(frames["frame_type"]).astype(str)
    eids = np.asarray(frames["electronic_id"]).astype(str)
    exptimes = np.array([_float(e) for e in frames["exptime"]], dtype=float)
    notes = np.asarray(frames["type_note"]).astype(str)
    usable = ~np.asarray(frames["excluded"], dtype=bool) if "excluded" in frames.colnames \
        else np.ones(len(frames), dtype=bool)
    new_kinds = kinds.astype(object)
    new_notes = notes.astype(object)
    lines = []
    for eid in sorted(set(eids[(kinds == DARK) & usable])):
        setup = (eids == eid) & usable
        if np.any(setup & (kinds == BIAS)):
            continue
        darks = setup & (kinds == DARK)
        short = darks & (exptimes <= float(max_exptime)) & (notes != "manual override")
        longer = darks & (exptimes > float(max_exptime))
        if not short.any() or not longer.any():
            continue
        new_kinds[short] = BIAS
        new_notes[short] = f"dark <= {max_exptime:g} s used as bias (no bias frames of this setup)"
        lines.append(
            f"setup {eid}: no bias frames; {int(short.sum())} dark(s) of "
            f"{', '.join(f'{e:g}' for e in sorted(set(exptimes[short])))} s used as bias "
            f"(short_darks_as_bias_s = {max_exptime:g}), so the "
            f"{', '.join(f'{e:g}' for e in sorted(set(exptimes[longer])))} s darks can be scaled")
    frames["frame_type"] = np.array(new_kinds, dtype=str)
    frames["type_note"] = np.array(new_notes, dtype=str)
    return lines


def bias_levels(frames: Table) -> dict[str, float]:
    """Median raw level of the bias frames per electronic id (from ``stat_median``)."""
    levels: dict[str, list[float]] = {}
    if "stat_median" not in frames.colnames:
        return {}
    for row in frames:
        if str(row["frame_type"]) == BIAS and math.isfinite(_float(row["stat_median"])):
            levels.setdefault(str(row["electronic_id"]), []).append(_float(row["stat_median"]))
    return {k: float(np.median(v)) for k, v in levels.items()}


__all__ = [
    "CalibrationSet",
    "DarkAssignment",
    "add_electronic_ids",
    "assign_bias_dark",
    "bias_levels",
    "short_darks_as_bias",
    "calibration_sets",
    "dark_exptime_tolerance",
    "night_of",
]
