"""Readout modes the headers do not name (MaxIm "Fast" / "Normal").

``overrides.readout_modes`` sets them by hand; otherwise a setup joins the
one known mode of the same settings whose bias level agrees.
"""

from __future__ import annotations

import datetime

import numpy as np
import pytest
from astropy.table import Table

from ost_photometry.camera_specs import (
    ReadoutModeRule,
    assumed_readout_mode,
    night_of_jd,
    parse_readout_mode_rules,
)
from ost_photometry.reduce.grouping.darks import add_electronic_ids, night_of
from ost_photometry.reduce.grouping.plan import Overrides, uncertain_settings

EFW = "Extend Fullwell Mode-2CMS"
HG = "High Gain Mode 16BIT"
JD_MAXIM = 2459647.4  # night 20220308
JD_OCS = 2461400.4    # night 20261226


# ---------------------------------------------------------------------------
# Rules
# ---------------------------------------------------------------------------


def test_rules_parse_validate_and_apply():
    (rule,) = parse_readout_mode_rules([
        {"camera": "QHY600M", "mode": EFW, "from": "2021-01-01",
         "until": datetime.date(2022, 6, 30)}])
    assert rule == ReadoutModeRule("qhy600m", EFW, "20210101", "20220630")
    assert rule.key == "extend_fullwell_2cms"
    assert rule.applies("qhy600m", "20220630") and not rule.applies("qhy600m", "20220701")
    assert not rule.applies("qhy600m", "20201231") and not rule.applies("qhy268m", "20220101")
    assert not rule.applies("qhy600m", "")  # no date, but the rule has a period
    assert ReadoutModeRule("qhy600m", EFW).applies("qhy600m", "")
    assert assumed_readout_mode([rule], "qhy600m", "20210515") is rule
    assert assumed_readout_mode([rule], "qhy600m", "20230101") is None

    for bad, match in (
        ([{"camera": "qhy600m", "mode": "Normal"}], "no readout mode of qhy600m"),
        ([{"camera": "qhy600m", "mode": "Turbo"}], "no readout mode of qhy600m"),
        ([{"camera": "qhy600m"}], "needs camera and mode"),
        ([{"camera": "qhy600m", "mode": EFW, "since": "2021-01-01"}], "unknown keys"),
        ([{"camera": "qhy600m", "mode": EFW, "from": "spring"}], "no date"),
        ({"camera": "qhy600m"}, "must be a list"),
    ):
        with pytest.raises(ValueError, match=match):
            parse_readout_mode_rules(bad)


def test_overrides_keep_rules_readable_for_the_plan_yaml():
    overrides = Overrides.from_mapping({"readout_modes": [
        {"camera": "QHY600M", "mode": EFW, "until": datetime.date(2022, 6, 30)}]})
    assert overrides.readout_modes == [{"camera": "qhy600m", "mode": EFW,
                                        "until": "2022-06-30"}]
    assert overrides.readout_mode_rules()[0].last_night == "20220630"
    assert Overrides.from_mapping(None).readout_mode_rules() == []


def test_night_of_jd_matches_the_grouping():
    for jd in (JD_MAXIM, JD_MAXIM + 0.5, 2461400.0, 2461400.999):
        assert night_of_jd(jd) == night_of(jd)
    assert night_of_jd(float("nan")) == "" and night_of_jd(None) == ""


# ---------------------------------------------------------------------------
# Setups
# ---------------------------------------------------------------------------


def _frame(fid, kind, jd, mode, level, exptime=300.0, noise=5.0, **extra):
    row = {"frame_id": str(fid), "frame_type": kind, "jd": jd, "exptime": exptime,
           "instrume": "QHY600M", "xbinning": 3, "ybinning": 3, "readoutm": mode,
           "gain": 56.0, "offset": 25.0, "set_temp": -15.0, "ccd_temp": -15.0,
           "naxis1": 3192, "naxis2": 2129, "stat_median": level, "stat_noise": noise}
    row.update(extra)
    return row


def _ocs(level_efw=1003.0, level_hg=1500.0):
    """OST_OCS frames: bias and darks in two named modes."""
    return [
        _frame(100, "bias", JD_OCS, EFW, level_efw, exptime=0.0),
        _frame(101, "bias", JD_OCS, EFW, level_efw + 1, exptime=0.0),
        _frame(102, "dark", JD_OCS + 0.01, EFW, level_efw + 2),
        _frame(110, "bias", JD_OCS + 0.02, HG, level_hg, exptime=0.0),
    ]


def _maxim(with_flat_darks=True, level=1000.0):
    """MaxIm frames: 300 s lights and (optionally) short darks for flats."""
    rows = [_frame(1, "light", JD_MAXIM, "Normal", 2500.0),
            _frame(2, "light", JD_MAXIM + 0.01, "Normal", 2600.0)]
    if with_flat_darks:
        rows += [_frame(3, "dark", JD_MAXIM + 0.2, "Normal", level, exptime=0.125),
                 _frame(4, "dark", JD_MAXIM + 0.21, "Normal", level + 1, exptime=0.125)]
    return rows


def _ids(rows, **kwargs):
    table = add_electronic_ids(Table(rows=rows), **kwargs)
    by_id = {str(r["frame_id"]): r for r in table}
    return table, by_id


def test_unknown_mode_joins_the_mode_with_the_same_bias_level():
    table, by_id = _ids(_maxim() + _ocs())
    light = by_id["1"]
    assert light["electronic_id"] == by_id["102"]["electronic_id"]
    assert "|extend_fullwell_2cms|" in light["electronic_id"]
    assert light["assumed_readout_mode"] == EFW
    assert light["assumed_settings"] == f"readout mode {EFW} (bias level)"
    assert by_id["110"]["electronic_id"] != light["electronic_id"]
    assert by_id["100"]["assumed_settings"] == ""  # named in its own header
    assert table.meta["readout_mode_notes"] == []


@pytest.mark.parametrize("levels, why", [
    ((1003.0, 1002.0), "several known modes have the same level"),
    ((1400.0, 1500.0), "no known mode has the same level"),
])
def test_unclear_bias_levels_leave_the_mode_unknown(levels, why):
    table, by_id = _ids(_maxim() + _ocs(*levels))
    assert "|unknown|" in by_id["1"]["electronic_id"]
    assert by_id["1"]["assumed_readout_mode"] == ""
    (note,) = table.meta["readout_mode_notes"]
    assert why in note and "overrides.readout_modes" in note and "0.125 s darks" in note


def test_without_own_calibration_frames_only_the_override_helps():
    table, by_id = _ids(_maxim(with_flat_darks=False) + _ocs())
    assert "|unknown|" in by_id["1"]["electronic_id"]
    (note,) = table.meta["readout_mode_notes"]
    assert "no bias / darks to compare" in note

    rules = parse_readout_mode_rules([{"camera": "qhy600m", "mode": EFW,
                                       "until": "2022-06-30"}])
    table, by_id = _ids(_maxim(with_flat_darks=False) + _ocs(), readout_mode_rules=rules)
    assert by_id["1"]["electronic_id"] == by_id["102"]["electronic_id"]
    assert by_id["1"]["assumed_settings"] == f"readout mode {EFW} (overrides.readout_modes)"
    assert table.meta["readout_mode_notes"] == []
    # frames named by their header are never touched by a rule
    assert by_id["110"]["electronic_id"].split("|")[2] == "high_gain"

    # the rule covers other nights only
    late = parse_readout_mode_rules([{"camera": "qhy600m", "mode": EFW, "from": "2023-01-01"}])
    _, by_id = _ids(_maxim(with_flat_darks=False) + _ocs(), readout_mode_rules=late)
    assert "|unknown|" in by_id["1"]["electronic_id"]


def test_override_wins_over_the_bias_level():
    rules = parse_readout_mode_rules([{"camera": "qhy600m", "mode": HG}])
    _, by_id = _ids(_maxim() + _ocs(), readout_mode_rules=rules)
    assert by_id["1"]["electronic_id"] == by_id["110"]["electronic_id"]
    assert by_id["1"]["assumed_readout_mode"] == HG


def test_assumed_mode_is_no_uncertain_setting():
    setup = {"readoutm": "Normal", "gain": 56, "offset": 25, "set_temp": -15.0}
    assert uncertain_settings(setup, "qhy600m") == ["readout_mode"]
    assert uncertain_settings({**setup, "assumed_readout_mode": EFW}, "qhy600m") == []


# ---------------------------------------------------------------------------
# Dark finder (step 1)
# ---------------------------------------------------------------------------


def _archive_row(mode, kind="light", jd=JD_MAXIM, **extra):
    row = {"role": "target" if kind == "light" else "calibration", "local_path": "x",
           "exptime": 300.0, "set_temp": -15.0, "instrument_archive": "QHY600M",
           "naxis1": 3192, "naxis2": 2129, "xbinning": 3, "ybinning": 3, "gain": 56.0,
           "offset": 25.0, "readoutm": mode, "jd": jd}
    if kind == "dark":
        row["imagetyp"] = "Dark Frame"
    row.update(extra)
    return row


def test_dark_needs_use_the_rules():
    from ost_photometry.archive.fetch import bias_needs, dark_needs

    light, ocs_dark = _archive_row("Normal"), _archive_row(EFW, "dark", JD_OCS)
    assert len(dark_needs([light, ocs_dark])) == 1
    rules = parse_readout_mode_rules([{"camera": "qhy600m", "mode": EFW}])
    assert dark_needs([light, ocs_dark], readout_mode_rules=rules) == []
    ocs_bias = {**ocs_dark, "imagetyp": "Bias Frame", "exptime": 0.0}
    assert bias_needs([light, ocs_bias], readout_mode_rules=rules) == []
    assert len(bias_needs([light, ocs_bias])) == 1


def test_dark_finder_accepts_any_mode_for_unknown_lights_unless_a_rule_says(tmp_path):
    from ost_photometry.archive.cache import FileCache
    from ost_photometry.archive.client import ArchiveClient
    from ost_photometry.archive.fetch import FetchReport, fetch_missing_calibrations
    from test_archive_client import BASE, FakeResponse, FakeSession, _fits_bytes, _record

    files = {40: _fits_bytes("Dark Frame", frame=40, exptime=300.0, readoutm=EFW),
             50: _fits_bytes("Dark Frame", frame=50, exptime=300.0, readoutm=HG)}
    run_files = {4: [_record(40, 4, "2026-12-26", "DA", "DA", "-", files[40], exptime=300.0)],
                 5: [_record(50, 5, "2026-12-01", "DA", "DA", "-", files[50], exptime=300.0)]}
    hit = {"exptime": 300.0, "ccd_temp": -15.0, "gain": 56, "offset": 25,
           "binning_x": 3, "binning_y": 3}

    def finder(method, params, body, headers):
        return FakeResponse(200, {"count": 2, "results": [
            {"id": 40, "observation_run": "2026-12-26", "observation_run_id": 4,
             "hjd": JD_MAXIM + 10, **hit},
            {"id": 50, "observation_run": "2026-12-01", "observation_run_id": 5,
             "hjd": JD_MAXIM + 20, **hit}]})

    routes = {
        "/data_archive/api/users/auth/csrf/": lambda m, p, b, h: FakeResponse(
            200, {"csrfToken": "tok"}),
        "/data_archive/api/runs/dark-finder/": finder,
        "/data_archive/api/runs/datafiles/": lambda m, p, b, h: FakeResponse(
            200, {"count": 1, "next": None, "results": run_files[int(p["observation_run"])]}),
    }
    for pk, content in files.items():
        routes[f"/data_archive/api/runs/datafiles/{pk}/download/"] = (
            lambda m, p, b, h, c=content: FakeResponse(200, content=c))

    def run(rules):
        client = ArchiveClient(BASE, session=FakeSession(routes), rate_per_minute=0)
        client.authenticated = True
        rows = [_archive_row("Normal", pk=1, frame_id="1")]
        report = FetchReport()
        fetch_missing_calibrations(client, rows, FileCache(tmp_path / f"c{len(rules)}"),
                                   report=report, kinds=("dark",), readout_mode_rules=rules)
        return {str(r["readoutm"]) for r in rows if r.get("role") == "calibration"}, report

    modes, report = run([])
    assert modes == {EFW} and "of any readout mode" in report.dark_finder[0]
    modes, report = run(parse_readout_mode_rules([{"camera": "qhy600m", "mode": HG}]))
    assert modes == {HG}
    assert "skipped (other readout mode)" in report.dark_finder[0]
    assert np.all(["any readout mode" not in line for line in report.dark_finder])


def test_excluded_frames_do_not_set_the_level():
    rows = _maxim() + _ocs()
    #   the matching EFW bias excluded (e.g. overrides.exclude_frames): its darks remain
    for row in rows:
        row["excluded"] = row["frame_id"] in {"100", "101"}
    _, by_id = _ids(rows)
    assert by_id["1"]["assumed_settings"] == f"readout mode {EFW} (bias level)"
    for row in rows:
        row["excluded"] = row["frame_id"] in {"100", "101", "102"}
    table, by_id = _ids(rows)
    assert "|unknown|" in by_id["1"]["electronic_id"]
    assert "no known mode has the same level" in table.meta["readout_mode_notes"][0]
