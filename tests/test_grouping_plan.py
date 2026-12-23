"""Bias / dark choice, flat probabilities and the full calibration plan."""

from __future__ import annotations

import numpy as np
import pytest
from astropy.io import fits
from astropy.wcs import WCS

from ost_photometry.archive.local import manifest_from_directory
from ost_photometry.archive.manifest import manifest_from_rows
from ost_photometry.reduce.grouping.darks import (
    add_electronic_ids,
    assign_bias_dark,
    calibration_sets,
    night_of,
)
from ost_photometry.reduce.grouping.flats import (
    CERTAIN,
    REJECTED,
    FlatImages,
    FlatSet,
    dust_similarity,
    score_flat_set,
    vignetting_difference,
)
from ost_photometry.reduce.grouping.plan import (
    Overrides,
    PlanSettings,
    build_calibration_plan,
    load_plan,
    read_overrides,
    write_frames,
    write_plan,
)
from ost_photometry.reduce.grouping.sessions import Session
from test_grouping_classify import _bias, _dark, _flat, _light

M104 = (189.998, -11.623)
M57 = (283.396, 33.029)
JD_NIGHT1 = 2459647.0  # 2022-03-08 12:00 UT; +0.4 is the evening


# ---------------------------------------------------------------------------
# Bias / darks
# ---------------------------------------------------------------------------


def _calib_row(fid, kind, jd, exptime, offset=5, temp=-20.0, **extra):
    row = {"frame_id": str(fid), "frame_type": kind, "jd": jd, "exptime": exptime,
           "instrume": "QHY600M", "xbinning": 3, "ybinning": 3, "readoutm": "Normal",
           "gain": 0, "offset": offset, "set_temp": temp, "naxis1": 3192, "naxis2": 2129}
    row.update(extra)
    return row


def _with_types(rows):
    table = manifest_from_rows(rows)
    table["frame_type"] = np.array([r["frame_type"] for r in sorted(
        rows, key=lambda r: r["jd"])], dtype=str)
    return add_electronic_ids(table)


def test_electronic_ids_split_offset_and_temperature():
    table = _with_types([
        _calib_row(1, "bias", JD_NIGHT1, 0.0),
        _calib_row(2, "bias", JD_NIGHT1 + 0.01, 0.0, offset=2),
        _calib_row(3, "bias", JD_NIGHT1 + 0.02, 0.0, temp=-10.0),
        _calib_row(4, "bias", JD_NIGHT1 + 0.03, 0.0, temp=-19.0),
    ])
    ids = dict(zip(table["frame_id"], table["electronic_id"], strict=True))
    assert ids["1"] == ids["4"]
    assert len({ids["1"], ids["2"], ids["3"]}) == 3
    assert set(table["night"]) == {"20220308"}


def test_assign_bias_dark_nearest_covering_night():
    frames = _with_types([
        _calib_row(1, "bias", JD_NIGHT1, 0.0),
        _calib_row(2, "dark", JD_NIGHT1, 60.0),
        _calib_row(3, "dark", JD_NIGHT1 + 5, 60.0),
        _calib_row(4, "dark", JD_NIGHT1 + 5, 120.0),
        _calib_row(5, "dark", JD_NIGHT1 + 40, 120.0),  # outside the window
    ])
    consumers = _with_types([
        _calib_row(10, "light", JD_NIGHT1 + 0.2, 60.0),
        _calib_row(11, "light", JD_NIGHT1 + 0.3, 120.0),
    ])
    (result,) = assign_bias_dark(consumers, frames, window_days=30)
    # Night 1 darks only cover 60 s exactly, but 120 s is covered by scaling? No:
    # scaling never goes up, so the night with both exposures (day 5) wins.
    assert result.darks.night == night_of(JD_NIGHT1 + 5)
    assert result.bias.night == "20220308"
    assert result.missing_exptimes == []
    assert any("darks from night" in n for n in result.notes)


def test_assign_bias_dark_reports_missing():
    frames = _with_types([_calib_row(2, "dark", JD_NIGHT1, 60.0)])
    consumers = _with_types([_calib_row(10, "light", JD_NIGHT1 + 0.2, 300.0)])
    (result,) = assign_bias_dark(consumers, frames)
    assert result.bias is None and result.missing_exptimes == [300.0]
    assert sets_ok(calibration_sets(frames, "dark"))


def test_short_darks_become_the_bias_of_a_setup_without_bias():
    from ost_photometry.reduce.grouping.darks import short_darks_as_bias

    def frames(rows):
        table = _with_types(rows)
        table["type_note"] = np.array(["" for _ in table], dtype=str)
        table["excluded"] = np.zeros(len(table), dtype=bool)
        return table

    rows = [_calib_row(k, "dark", JD_NIGHT1 + 0.01 * k, 0.51) for k in range(3)]
    rows += [_calib_row(10 + k, "dark", JD_NIGHT1 + 0.1, 50.0) for k in range(3)]
    table = frames(rows)
    lines = short_darks_as_bias(table, 1.0)
    kinds = dict(zip(table["frame_id"], table["frame_type"], strict=True))
    assert [kinds[str(k)] for k in range(3)] == ["bias"] * 3
    assert kinds["10"] == "dark" and "used as bias" in table["type_note"][0]
    assert len(lines) == 1 and "0.51 s used as bias" in lines[0]
    # the 50 s darks can now be scaled to 30 s lights
    consumers = _with_types([_calib_row(20, "light", JD_NIGHT1 + 0.2, 30.0)])
    (result,) = assign_bias_dark(consumers, table)
    assert result.bias is not None and result.missing_exptimes == []

    # only short darks: they stay darks (the flats need them); a real bias: untouched
    only_short = frames(rows[:3])
    assert short_darks_as_bias(only_short, 1.0) == []
    assert set(only_short["frame_type"]) == {"dark"}
    with_bias = frames(rows + [_calib_row(30, "bias", JD_NIGHT1, 0.0)])
    assert short_darks_as_bias(with_bias, 1.0) == []
    off = frames(rows)
    assert short_darks_as_bias(off, None) == [] and set(off["frame_type"]) == {"dark"}


def test_assign_bias_dark_uses_covering_darks_outside_the_window():
    frames = _with_types([
        _calib_row(2, "dark", JD_NIGHT1 + 3, 60.0, run="2022-03-11"),
        _calib_row(3, "dark", JD_NIGHT1 + 45, 300.0, run="2022-04-22"),  # dark finder
        _calib_row(4, "dark", JD_NIGHT1 + 45.01, 300.0, run="2022-04-22"),
    ])
    consumers = _with_types([_calib_row(10, "light", JD_NIGHT1 + 0.2, 300.0)])
    (result,) = assign_bias_dark(consumers, frames, window_days=30)
    assert result.darks.night == night_of(JD_NIGHT1 + 45) and result.missing_exptimes == []
    assert result.darks.runs == ["2022-04-22"]
    assert any("outside the 30-day window" in n and "run 2022-04-22" in n
               for n in result.notes)
    # Without matching exposures anywhere: nearest night, reported with a hint.
    (result,) = assign_bias_dark(consumers, frames[:1], window_days=30)
    assert result.missing_exptimes == [300.0]
    assert any("dark finder" in n for n in result.notes)
    assert any("run 2022-03-11" in n for n in result.notes)


def test_flat_reports_name_sets_runs_and_reasons():
    from ost_photometry.reduce.grouping.flats import (
        FlatCandidate,
        _other_candidates,
        flat_sets,
    )

    table = _with_types([
        _calib_row(1, "flat", JD_NIGHT1 + 0.1, 2.0, filter="V", run="2022-03-08"),
        _calib_row(2, "flat", JD_NIGHT1 + 0.11, 2.0, filter="V", run="2022-03-08"),
    ])
    (fs,) = flat_sets(table)
    assert fs.runs == ["2022-03-08"]
    assert fs.describe() == f"{fs.set_id} (2 frames, run 2022-03-08)"
    text = _other_candidates([FlatCandidate(fs.set_id, 0.0, REJECTED,
                                            "other session(s) in between: S2")], {fs.set_id: fs})
    assert "not used" in text and "run 2022-03-08" in text and "S2" in text


def sets_ok(sets):
    return all(s.set_id.startswith("D_") for s in sets)


# ---------------------------------------------------------------------------
# Flat scoring and image metrics
# ---------------------------------------------------------------------------


def _session(sid="S1", start=JD_NIGHT1 + 0.1, end=JD_NIGHT1 + 0.4, camera="qhy600m"):
    return Session(sid, camera, "CDK20", start, end)


def _flatset(jd, camera="qhy600m", binning="3x3", filt="V"):
    return FlatSet("FS", camera, binning, filt, "CDK20", "e", jd, jd)


def test_score_flat_set_rules():
    session = _session()
    others = [session, _session("S2", JD_NIGHT1 + 1.1, JD_NIGHT1 + 1.3)]
    kw = {"session_binnings": {"3x3"}}
    assert score_flat_set(_flatset(JD_NIGHT1 + 0.2), session, others, **kw).category == CERTAIN
    assert score_flat_set(_flatset(JD_NIGHT1 + 0.2, camera="qhy268"), session, others,
                          **kw).probability == 0.0
    assert score_flat_set(_flatset(JD_NIGHT1 + 0.2, binning="2x2"), session, others,
                          **kw).probability == 0.0
    # Flats after S2 cannot belong to S1 (S2 in between).
    later = score_flat_set(_flatset(JD_NIGHT1 + 1.5), session, others, **kw)
    assert later.probability == 0.0 and "S2" in later.reason
    # Same night at dawn: high but not certain; dust evidence raises it.
    dawn = score_flat_set(_flatset(JD_NIGHT1 + 0.6), session, others, **kw)
    assert 0.7 < dawn.probability < 0.95
    dawn_dust = score_flat_set(_flatset(JD_NIGHT1 + 0.6), session, others,
                               dust_evidence=(0.6, 0.95), **kw)
    assert dawn_dust.probability > 0.95
    changed = score_flat_set(_flatset(JD_NIGHT1 + 0.6), session, others,
                             dust_evidence=(0.02, 0.03), vignetting_rms=0.05, **kw)
    assert changed.probability < 0.4
    far = score_flat_set(_flatset(JD_NIGHT1 - 20), session, others, **kw)
    assert far.category == REJECTED


def test_each_night_of_a_long_session_gets_its_nearest_flats():
    """One mount session over a week (camera never remounted): every night
    takes the flat set nearest to its own lights, not the first certain one
    for all nights (PN ARO 121: lights of 03-03 calibrated with flats of
    02-25 although flats of 03-01 existed)."""
    from astropy.table import Table

    from ost_photometry.reduce.grouping.flats import assign_flats

    nights = [JD_NIGHT1 + 0.45, JD_NIGHT1 + 4.45, JD_NIGHT1 + 6.45]
    lights = Table({
        "frame_id": [f"L{i}" for i in range(6)],
        "jd": [n + d for n in nights for d in (0.0, 0.1)],
        "session_id": ["S1"] * 6, "filter": ["H alpha"] * 6,
        "instrume": ["QHY600M"] * 6, "xbinning": [3] * 6, "ybinning": [3] * 6,
    })
    session = Session("S1", "qhy600m", "CDK20", nights[0], nights[-1] + 0.1)
    # flats inside the session (all certain): evening of night 1, dusk of nights 2 and 3
    sets = [FlatSet(f"FS_{k}", "qhy600m", "3x3", "H alpha", "CDK20", "e", t, t)
            for k, t in (("n1", nights[0] + 0.05), ("n2", nights[1] - 0.05), ("n3", nights[2] - 0.05))]
    choice = {a.night: a for a in assign_flats(lights, [session], sets, use_images=False)}
    assert len(choice) == 3
    by_night = {night: a.flat_set_ids for night, a in choice.items()}
    assert sorted(by_night.values()) == [["FS_n1"], ["FS_n2"], ["FS_n3"]]
    assert all(a.category == CERTAIN for a in choice.values())
    # only one flat set in the session: every night uses it, with the distance noted
    far = {a.night: a for a in assign_flats(lights, [session], sets[:1], use_images=False)}
    assert all(a.flat_set_ids == ["FS_n1"] for a in far.values())
    assert sum("d from the lights" in a.note for a in far.values()) == 2


def test_dust_similarity_and_vignetting_metrics():
    rng = np.random.default_rng(3)
    shape = (300, 400)
    yy, xx = np.indices(shape)

    def flat(donuts, noise=0.003, centre=(180, 140)):
        base = 1.0 - 0.15 * (((xx - centre[0]) / 200) ** 2 + ((yy - centre[1]) / 150) ** 2)
        for x, y in donuts:
            r = np.hypot(xx - x, yy - y)
            base *= 1.0 - 0.03 * ((r > 6) & (r < 12))
        return base * (1 + rng.normal(0, noise, shape))

    donuts = [(100, 100), (250, 200), (320, 80), (60, 220)]
    a = FlatImages(flat(donuts), flat(donuts), flat(donuts))
    b = FlatImages(flat(donuts), flat(donuts), flat(donuts))
    moved = [(x + 40, y + 20) for x, y in donuts]
    c = FlatImages(flat(moved), flat(moved), flat(moved))
    r_same, n_same = dust_similarity(a, b)
    r_diff, n_diff = dust_similarity(a, c)
    assert r_same > 0.6 and n_same > 0.9
    assert abs(r_diff) < 0.2
    assert vignetting_difference(a.master, b.master) < 0.004
    shifted = flat(donuts, centre=(300, 60))
    assert vignetting_difference(a.master, shifted) > 0.008


# ---------------------------------------------------------------------------
# Full plan on a synthetic data set
# ---------------------------------------------------------------------------


def _tan_header(ra, dec, pa, shape=(300, 400), scale=0.674):
    """TAN WCS cards for a synthetic light (+y axis at position angle ``pa``)."""
    t = np.radians(pa)
    s = scale / 3600
    w = WCS(naxis=2)
    w.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    w.wcs.crval = [ra, dec]
    w.wcs.crpix = [shape[1] / 2, shape[0] / 2]
    w.wcs.cd = s * np.array([[-np.cos(t), np.sin(t)], [np.sin(t), np.cos(t)]])
    return w.to_header()


def _write(path, data, wcs_header=None, **cards):
    path.parent.mkdir(parents=True, exist_ok=True)
    header = fits.Header()
    for key, value in cards.items():
        header[key] = value
    if wcs_header is not None:
        header.update(wcs_header)
    fits.writeto(path, np.clip(data, 0, 65535).astype(np.uint16), header, overwrite=True)


def _date(jd):
    from astropy.time import Time

    return Time(jd, format="jd").isot


def _camera_cards(offset=5, temp=-20.0):
    return {"INSTRUME": "QHYCCD-Cameras-Capture", "XBINNING": 3, "YBINNING": 3,
            "READOUTM": "Normal", "GAIN": 0, "OFFSET": offset, "SET-TEMP": temp,
            "CCD-TEMP": temp + 0.1, "EGAIN": 1.0,
            "TELESCOP": "Planewave CDK20", "FOCALLEN": 3454.0, "XPIXSZ": 11.28}


@pytest.fixture
def dataset(tmp_path):
    root = tmp_path / "data"
    night1 = root / "2022-03-08"
    cards = _camera_cards()
    for i in range(3):
        _write(night1 / "bias" / f"z{i}.fit", _bias(), IMAGETYP="Bias Frame", EXPTIME=0.0,
               **{"DATE-OBS": _date(JD_NIGHT1 + 0.70 + i * 1e-3)}, **cards)
        _write(night1 / "darks" / f"d{i}.fit", _dark(), IMAGETYP="Dark Frame", EXPTIME=60.0,
               **{"DATE-OBS": _date(JD_NIGHT1 + 0.71 + i * 1e-3)}, **cards)
        _write(night1 / "darks" / f"d5_{i}.fit", _dark(), IMAGETYP="Dark Frame", EXPTIME=5.0,
               **{"DATE-OBS": _date(JD_NIGHT1 + 0.72 + i * 1e-3)}, **cards)
    for i in range(4):
        _write(night1 / "flats" / f"f{i}.fit", _flat(), IMAGETYP="Flat Field", EXPTIME=5.0,
               FILTER="V", **{"DATE-OBS": _date(JD_NIGHT1 + 0.65 + i * 1e-3)}, **cards)
    for i in range(4):
        _write(night1 / "m104" / f"a{i}.fit", _light(), _tan_header(*M104, 151.6),
               IMAGETYP="Light Frame", EXPTIME=60.0,
               FILTER="V", OBJECT="M104", OBJCTRA="12 39 59.4", OBJCTDEC="-11 37 23",
               **{"DATE-OBS": _date(JD_NIGHT1 + 0.40 + i * 0.01)}, **cards)
        _write(night1 / "m57" / f"b{i}.fit", _light(), _tan_header(*M57, 331.6),
               IMAGETYP="Light Frame", EXPTIME=60.0,
               FILTER="V", OBJECT="m57", OBJCTRA="18 53 35.1", OBJCTDEC="+33 01 45",
               **{"DATE-OBS": _date(JD_NIGHT1 + 0.50 + i * 0.01)}, **cards)
    night2 = root / "2022-03-20"
    cards2 = _camera_cards(offset=2)
    for i in range(3):
        _write(night2 / "m104" / f"c{i}.fit", _light(), _tan_header(*M104, 159.9),
               IMAGETYP="Light Frame", EXPTIME=60.0,
               FILTER="V", OBJECT="M 104", OBJCTRA="12 39 59.4", OBJCTDEC="-11 37 23",
               **{"DATE-OBS": _date(JD_NIGHT1 + 12.40 + i * 0.01)}, **cards2)
        _write(night2 / "darks" / f"e{i}.fit", _dark(), IMAGETYP="Dark Frame", EXPTIME=60.0,
               **{"DATE-OBS": _date(JD_NIGHT1 + 12.7 + i * 1e-3)}, **cards2)
    return root


class PlanSolver:
    """PA 151.6 in night 1, 159.9 after the remount; centre from the file name."""

    def __call__(self, path, **kwargs):
        name = path.rsplit("/", 1)[-1]
        pa = 159.9 if name.startswith("c") else (331.6 if name.startswith("b") else 151.6)
        ra, dec = M57 if name.startswith("b") else M104
        t = np.radians(pa)
        s = 0.674 / 3600
        w = WCS(naxis=2)
        w.wcs.ctype = ["RA---TAN", "DEC--TAN"]
        w.wcs.crval = [ra, dec]
        w.wcs.crpix = [200, 150]
        w.wcs.cd = s * np.array([[-np.cos(t), np.sin(t)], [np.sin(t), np.cos(t)]])
        return w


def test_build_calibration_plan_end_to_end(dataset, tmp_path):
    manifest = manifest_from_directory(dataset)
    plan = build_calibration_plan(manifest, work_dir=tmp_path / "work", solver=PlanSolver(),
                                  log=lambda *_: None)
    frames = plan.frames
    kinds = dict(zip(frames["file_name"], frames["frame_type"], strict=True))
    assert kinds["z0.fit"] == "bias" and kinds["d0.fit"] == "dark"
    assert kinds["f0.fit"] == "flat" and kinds["b0.fit"] == "light"
    sessions = {s.session_id: s for s in plan.sessions}
    assert len(sessions) == 2  # pier flip (b*) stays, remount (c*) splits
    night1 = next(s for s in plan.sessions if s.session_id.startswith("S20220308"))
    assert night1.pa_mod180 == pytest.approx(151.6, abs=0.01)
    assert len(night1.frame_ids) == 8

    targets = {str(r["target_name"]).lower().replace(" ", ""): r for r in plan.targets}
    assert set(targets) == {"m104", "m57"}
    assert targets["m104"]["n_frames"] == 7  # both nights
    assert all(plan.targets["stack"])

    units = {u.session_id: u for u in plan.units}
    u1 = units[night1.session_id]
    assert len(u1.light_ids) == 8  # both targets in one unit, same masters
    assert u1.bias_id and u1.dark_id and u1.flats["V"]
    flat_master = plan.masters[u1.flats["V"]]
    assert flat_master.category in {"certain", "likely"}
    assert flat_master.dark_id  # 5 s darks for the flats
    u2 = next(u for u in plan.units if u is not u1)
    assert u2.dark_id and not u2.bias_id  # offset 2: own darks, no bias
    assert any("flat" in n for n in u2.notes)  # night-1 flat is unlikely after the remount
    # The shared flat master is 'likely' for night 1 but not for night 2.
    assert u1.status == "ready" and u2.status == "incomplete"
    assert "only rejected for this session" in u2.blocked_filters["V"]
    report = "\n".join(plan.report)
    assert "Reduction: 8 of 11 lights are reduced" in report
    assert "Units waiting for calibration frames (3 lights, not reduced):" in report
    assert f"  {u2.unit_id}: 3 lights" in report
    assert "    missing: filter V: flat " in report and "(3 lights)" in report
    assert f"  {u1.unit_id}: 8 lights" in report.split("Ready units (8 lights):")[1]
    #   per target: M104 has 4 lights in each night, the second waits
    assert "M104: 7 frames (4 reduced)" in report and "m57: 4 frames (4 reduced)" in report

    plan_path = write_plan(plan, tmp_path / "calibration_plan.yaml")
    write_frames(plan, tmp_path / "calibration_groups.ecsv")
    data = load_plan(plan_path)
    assert set(data["units"]) == {u.unit_id for u in plan.units}
    assert "Edit only the 'overrides' block" in plan_path.read_text()

    # Overrides: exclude a frame, do not stack M57, rename M104.
    overrides = Overrides(exclude_frames=[str(frames["frame_id"][list(frames["file_name"]).index("a0.fit")])],
                          no_stack_targets=["m57"], rename_targets={"M104": "Sombrero"})
    plan2 = build_calibration_plan(manifest, work_dir=tmp_path / "work", solver=PlanSolver(),
                                   overrides=overrides, log=lambda *_: None)
    names = {str(r["target_name"]): bool(r["stack"]) for r in plan2.targets}
    assert names.get("Sombrero") is True and names.get("m57") is False
    assert sum(len(u.light_ids) for u in plan2.units) == 10
    write_plan(plan2, plan_path)
    assert read_overrides(plan_path).rename_targets == {"M104": "Sombrero"}


def test_load_plan_validation(tmp_path):
    bad = tmp_path / "bad.yaml"
    bad.write_text("version: 1\nmasters: {}\nunits: {U1: {bias: MB_x}}\n")
    with pytest.raises(ValueError, match="unknown master"):
        load_plan(bad)
    bad.write_text("version: 1\noverrides: {nonsense: 1}\n")
    with pytest.raises(ValueError, match="Unknown override keys"):
        load_plan(bad)
    with pytest.raises(ValueError, match="version"):
        bad.write_text("version: 99\n")
        load_plan(bad)
    assert PlanSettings().pa_tolerance == 0.5


def test_timeline_plots_are_written(dataset, tmp_path):
    from ost_photometry.reduce.grouping.plots import plot_night_timelines

    manifest = manifest_from_directory(dataset)
    plan = build_calibration_plan(manifest, work_dir=tmp_path / "work", solver=PlanSolver(),
                                  log=lambda *_: None)
    paths = plot_night_timelines(plan, tmp_path / "out")
    assert len(paths) == 2
    assert all(p.is_file() and p.stat().st_size > 1000 for p in paths)
    # Named by the normalised telescope ("Planewave CDK20" -> CDK20)
    assert sorted(p.name for p in paths) == ["timeline_20220308_CDK20.pdf",
                                             "timeline_20220320_CDK20.pdf"]
    assert paths[0].parent == tmp_path / "out" / "diagnostics" / "calibration_groups"


def test_incomplete_calibration_force_units_and_missing_list(dataset, tmp_path):
    from ost_photometry.reduce.grouping.plan import missing_calibrations

    manifest = manifest_from_directory(dataset)
    darks_60 = [str(f) for f, n in zip(manifest["frame_id"], manifest["file_name"], strict=True)
                if n in {"d0.fit", "d1.fit", "d2.fit"}]
    plan = build_calibration_plan(manifest, work_dir=tmp_path / "w", solver=PlanSolver(),
                                  overrides=Overrides(exclude_frames=darks_60),
                                  log=lambda *_: None)
    u1 = next(u for u in plan.units if u.session_id.startswith("S20220308"))
    # 60 s lights: only 5 s darks remain, which are never scaled up.
    assert u1.status == "incomplete" and "60" in u1.blocked_exptimes
    missing = missing_calibrations(plan)
    row = missing[(missing["kind"] == "dark") & (missing["exptime"] == 60.0)][0]
    assert row["required"] and u1.unit_id in row["needed_for"] and row["n_frames"] == 20
    assert row["binning"] == "3x3" and row["readout_mode"] and row["camera"]
    # MaxIm's "Normal" is no QHY readout mode; the synthetic camera is in no
    # catalogue
    assert row["uncertain"] == "camera;readout_mode"
    from ost_photometry.reduce.grouping.plan import missing_calibration_lines

    assert any("uncertain from the headers: camera, readout mode (check" in line
               for line in missing_calibration_lines(missing))

    forced = build_calibration_plan(
        manifest, work_dir=tmp_path / "w", solver=PlanSolver(),
        overrides=Overrides(exclude_frames=darks_60, force_units=[u1.unit_id]),
        log=lambda *_: None)
    f1 = next(u for u in forced.units if u.unit_id == u1.unit_id)
    assert f1.forced and f1.status == "forced"

    relaxed = build_calibration_plan(
        manifest, work_dir=tmp_path / "w", solver=PlanSolver(),
        settings=PlanSettings(require_complete=False), log=lambda *_: None)
    assert all(u.status == "ready" for u in relaxed.units)


def test_dark_exposure_tolerance_is_relative():
    from ost_photometry.reduce.grouping.darks import dark_exptime_tolerance

    frames = _with_types([_calib_row(2, "dark", JD_NIGHT1, 120.0)])
    consumers = _with_types([_calib_row(10, "light", JD_NIGHT1 + 0.2, 123.0)])
    (strict,) = assign_bias_dark(consumers, frames)
    assert strict.missing_exptimes == [123.0]
    (relative,) = assign_bias_dark(consumers, frames, exptime_tolerance_fraction=0.05)
    assert relative.missing_exptimes == []
    assert dark_exptime_tolerance(123.0, 0.5, 0.05) == pytest.approx(6.15)
    assert dark_exptime_tolerance(2.0, 0.5, 0.05) == 0.5



# ---------------------------------------------------------------------------
# Frames without a sensor temperature
# ---------------------------------------------------------------------------


def test_unknown_temperature_matches_any_temperature_with_a_note():
    nan = float("nan")
    frames = _with_types([_calib_row(1, "bias", JD_NIGHT1, 0.0),
                          _calib_row(2, "dark", JD_NIGHT1, 60.0)])  # -20 C
    lights = _with_types([_calib_row(10, "light", JD_NIGHT1 + 0.2, 60.0, temp=nan)])
    (strict,) = assign_bias_dark(lights, frames)
    assert strict.darks is None and strict.bias is None
    (result,) = assign_bias_dark(lights, frames, match_any_temperature=True)
    assert result.darks is not None and result.bias is not None
    assert result.missing_exptimes == []
    assert "frames at unknown temperature, bias at -20 C, dark at -20 C" in result.notes[0]

    # lights with a temperature, darks without one
    frames = _with_types([_calib_row(1, "bias", JD_NIGHT1, 0.0, temp=nan),
                          _calib_row(2, "dark", JD_NIGHT1, 60.0, temp=nan)])
    lights = _with_types([_calib_row(10, "light", JD_NIGHT1 + 0.2, 60.0)])
    (result,) = assign_bias_dark(lights, frames, match_any_temperature=True)
    assert result.darks is not None and "frames at -20 C, bias at unknown temperature" in result.notes[0]


def test_same_temperature_calibration_is_preferred():
    nan = float("nan")
    frames = _with_types([_calib_row(1, "bias", JD_NIGHT1, 0.0, temp=nan),
                          _calib_row(2, "dark", JD_NIGHT1, 60.0, temp=nan),
                          _calib_row(3, "bias", JD_NIGHT1 + 0.01, 0.0),
                          _calib_row(4, "dark", JD_NIGHT1 + 0.01, 60.0)])
    lights = _with_types([_calib_row(10, "light", JD_NIGHT1 + 0.2, 60.0, temp=nan)])
    (result,) = assign_bias_dark(lights, frames, match_any_temperature=True)
    assert result.darks.frame_ids == ["2"] and result.bias.frame_ids == ["1"]
    assert not any("unknown" in n for n in result.notes)


def _without_temperature(manifest, prefix):
    rows = np.array([str(n).startswith(prefix) for n in manifest["file_name"]])
    manifest["set_temp"][rows] = np.nan
    manifest["ccd_temp"][rows] = np.nan
    return int(np.count_nonzero(rows))


def test_unknown_temperature_policy_in_the_plan(dataset, tmp_path):
    manifest = manifest_from_directory(dataset)
    n = _without_temperature(manifest, "b")  # the M57 lights
    plan = build_calibration_plan(manifest, work_dir=tmp_path / "w", solver=PlanSolver(),
                                  log=lambda *_: None)
    assert any(f"{n} lights with unknown sensor temperature: bias / darks of any" in line
               for line in plan.report)
    m57 = [u for u in plan.units if any(str(f) in u.light_ids for f in manifest["frame_id"]
                                        [np.char.startswith(manifest["file_name"].astype(str), "b")])]
    assert m57 and m57[0].dark_id and any("sensor temperature unknown" in n for n in m57[0].notes)

    excluded = build_calibration_plan(
        manifest, work_dir=tmp_path / "w", solver=PlanSolver(),
        settings=PlanSettings(unknown_temperature_policy="exclude_lights"), log=lambda *_: None)
    assert any(f"{n} lights with unknown sensor temperature excluded" in line
               for line in excluded.report)
    kept = {f for u in excluded.units for f in u.light_ids}
    b_ids = {str(f) for f, name in zip(manifest["frame_id"], manifest["file_name"], strict=True)
             if str(name).startswith("b")}
    assert kept and not kept & b_ids

    with pytest.raises(ValueError, match="unknown_temperature_policy"):
        build_calibration_plan(manifest, work_dir=tmp_path / "w", solver=PlanSolver(),
                               settings=PlanSettings(unknown_temperature_policy="ignore"),
                               log=lambda *_: None)


def test_processed_master_dark_is_excluded_from_the_plan(dataset, tmp_path):
    """A float master dark from other software next to the 16-bit raw darks."""
    header = fits.Header({"IMAGETYP": "Dark Frame", "EXPTIME": 60.0,
                          "DATE-OBS": _date(JD_NIGHT1 + 0.715), **_camera_cards()})
    fits.writeto(dataset / "2022-03-08" / "darks" / "Masterdark_60s.fit",
                 np.full((100, 100), 1000.0, dtype=np.float32), header)
    manifest = manifest_from_directory(dataset)
    plan = build_calibration_plan(manifest, work_dir=tmp_path / "w", solver=PlanSolver(),
                                  log=lambda *_: None)
    assert any("1 processed frame(s) excluded" in line and "Masterdark_60s.fit" in line
               for line in plan.report)
    master_id = str(manifest["frame_id"][manifest["file_name"] == "Masterdark_60s.fit"][0])
    assert all(master_id not in m.frame_ids for m in plan.masters.values())


def test_missing_list_needs_one_dark_series_per_setup(dataset, tmp_path):
    """NGC 7380: one dark series per flat exposure (0.225, 0.227, ... s) was
    listed; the longest series covers the shorter ones by scaling with a bias."""
    from ost_photometry.reduce.grouping.plan import missing_calibrations

    manifest = manifest_from_directory(dataset)
    names = [str(n) for n in manifest["file_name"]]
    ids = [str(f) for f in manifest["frame_id"]]
    darks = [f for f, n in zip(ids, names, strict=True) if n.startswith(("d", "e"))]
    plan = build_calibration_plan(manifest, work_dir=tmp_path / "w", solver=PlanSolver(),
                                  overrides=Overrides(exclude_frames=darks), log=lambda *_: None)
    missing = missing_calibrations(plan)
    dark_rows = missing[missing["kind"] == "dark"]
    #   one series per setup (night 1 and night 2 differ in the offset)
    assert len(dark_rows) == len(set(dark_rows["electronic_id"]))
    first = dark_rows[dark_rows["exptime"] == 60.0]
    assert len(first) >= 1 and any("covers 1 shorter exposure(s) (5-5 s)" in r for r in first["reason"])
    assert not any(missing["exptime"] == 5.0)

    bias = [f for f, n in zip(ids, names, strict=True) if n.startswith("z")]
    plan = build_calibration_plan(manifest, work_dir=tmp_path / "w", solver=PlanSolver(),
                                  overrides=Overrides(exclude_frames=darks + bias),
                                  log=lambda *_: None)
    missing = missing_calibrations(plan)
    bias_rows = missing[missing["kind"] == "bias"]
    scaled = [r for r in bias_rows if "needed to scale the 60 s darks" in r["reason"]]
    assert scaled and all(r["required"] for r in scaled)


def test_bias_outside_the_window_is_used_with_a_note():
    frames = _with_types([_calib_row(1, "bias", JD_NIGHT1 + 400, 0.0),
                          _calib_row(2, "dark", JD_NIGHT1 + 400, 60.0)])
    consumers = _with_types([_calib_row(10, "light", JD_NIGHT1 + 0.2, 60.0)])
    (result,) = assign_bias_dark(consumers, frames, window_days=30)
    assert result.bias is not None and result.darks is not None
    assert any("bias night" in n and "outside the 30-day window" in n for n in result.notes)


def test_report_lines_compact_and_missing_settings():
    from astropy.table import Table

    from ost_photometry.reduce.grouping.plan import (
        MISSING_COLUMNS,
        ReductionUnit,
        _short_note,
        _summary_lines,
        missing_calibration_lines,
    )

    note = ("filter OIII: flat rejected (p=0.00): best available FS_1 used anyway; "
            "not used: FS_2 (25 frames) p=0.00 (other session(s) in between: S2)")
    assert _short_note(note) == ("filter OIII: flat rejected (p=0.00): best available FS_1 "
                                 "used anyway ...")
    assert _short_note("filter none: no flat (no applicable flat (best_available); not used: "
                       "FS_3 p=0.00)") == "filter none: no flat (no applicable flat (best_available)) ..."

    table = Table(names=MISSING_COLUMNS,
                  dtype=(str, str, str, str, str, float, float, str, float, float, int, bool,
                         str, str, str, str))
    table.add_row(("bias", "asi2600", "", "", "1x1", np.nan, np.nan, "Mode0", -10.0, 0.0, 50,
                   False, "gain;offset", "U01", "no bias", "asi2600|a"))
    table.add_row(("dark", "asi2600", "", "", "1x1", np.nan, np.nan, "Mode0", -10.0, 120.0, 20,
                   True, "gain;offset", "U01", "no darks", "asi2600|a"))
    table.add_row(("dark", "qhy600m", "", "", "2x2", 0.0, 0.0, "", np.nan, 50.0, 20,
                   True, "readout_mode;set_temp", "MF_1;MF_2", "flat darks", "qhy600m|b"))
    lines = missing_calibration_lines(table)
    assert lines[0] == ("Calibration frames still to take: 3 series for 2 camera setups "
                        "(missing_calibrations.ecsv):")
    assert lines[1] == "  setup asi2600 1x1, readout Mode0, gain ?, offset ?, -10 C"
    assert lines[2] == "    take 20 x 120 s darks, 50 x bias (recommended)"
    assert lines[3] == "    for U01"
    assert lines[4] == "    uncertain from the headers: gain, offset (check before taking them)"
    assert lines[5] == "  setup qhy600m 2x2, gain 0, offset 0, ? C"
    assert lines[7] == "    for MF_1, MF_2"
    assert lines[8] == ("    uncertain from the headers: readout mode, set temp "
                        "(check before taking them)")
    assert lines[-1].startswith("  ?: not in the FITS headers")
    assert "nan" not in "\n".join(lines)
    assert missing_calibration_lines(table[:0]) == []

    #   compact: the blocking reasons are not repeated as notes
    from types import SimpleNamespace

    unit = ReductionUnit("U01", "S1", "e", "asi2600", "t", light_ids=["a", "b"],
                         flats={"none": ""}, blocked_filters={"none": "no flat"},
                         notes=["no bias frames (dark scaling impossible)",
                                "filter none: no flat (no candidates)"])
    frames = Table({"frame_id": ["a", "b"], "filter": ["none", "none"], "exptime": [60.0, 60.0],
                    "session_id": ["S1", "S1"], "frame_type": ["light", "light"],
                    "target_id": ["T01", "T01"]})
    plan = SimpleNamespace(frames=frames, sessions=[], units=[unit], flat_assignments=[],
                           targets=Table())
    full = _summary_lines(plan)
    compact = _summary_lines(plan, compact=True)
    assert "    note: filter none: no flat (no candidates)" in full
    assert "    note: filter none: no flat (no candidates)" not in compact
    assert "    missing: filter none: no flat (2 lights)" in compact
    assert "Reduction: 0 of 2 lights are reduced" in compact


def test_filter_spellings_are_unified():
    from ost_photometry.reduce.grouping.setup_keys import canonical_filter_spelling, filter_name

    for spelling in ("Halpha", "H alpha", "H_alpha", "Ha", "H-alpha", "halpha"):
        assert canonical_filter_spelling(spelling) == "Halpha"
    assert canonical_filter_spelling("O III") == "OIII"
    assert canonical_filter_spelling("S II") == "SII" and canonical_filter_spelling("clear") == "Clear"
    #   broadband letters keep their case, unknown names stay
    assert canonical_filter_spelling(" r ") == "r" and canonical_filter_spelling("R") == "R"
    assert canonical_filter_spelling("u`") == "u`" and canonical_filter_spelling("Lum") == "Lum"
    assert filter_name({"filter": ""}) == "none" and filter_name({"filter": "O III"}) == "OIII"


def test_unknown_gain_or_offset_joins_the_known_setup():
    from ost_photometry.reduce.grouping.darks import _fill_unknown_settings

    keys = ["cam|1x1|m|g-|o-", "cam|1x1|m|g-|o0", "cam|1x1|m|g-|o0", "other|1x1|m|g-|o-"]
    mapped, assumed = _fill_unknown_settings(keys)
    assert mapped == ["cam|1x1|m|g-|o0", "cam|1x1|m|g-|o0", "cam|1x1|m|g-|o0",
                      "other|1x1|m|g-|o-"]
    assert assumed == ["offset 0", "", "", ""]
    #   ambiguous: two offsets known for this camera
    mapped, assumed = _fill_unknown_settings(["cam|1x1|m|g0|o-", "cam|1x1|m|g0|o0",
                                              "cam|1x1|m|g0|o10"])
    assert mapped[0] == "cam|1x1|m|g0|o-" and assumed[0] == ""
    #   the most specific setup wins; other binning / readout never
    mapped, assumed = _fill_unknown_settings(["cam|1x1|m|g-|o-", "cam|1x1|m|g-|o0",
                                              "cam|1x1|m|g5|o0", "cam|2x2|m|g7|o0"])
    assert mapped[:2] == ["cam|1x1|m|g5|o0"] * 2
    assert assumed[:2] == ["gain 5, offset 0", "gain 5"]


def test_archive_type_kept_with_a_warning(dataset, tmp_path):
    manifest = manifest_from_directory(dataset)
    first = int(np.flatnonzero(manifest["file_name"] == "b0.fit")[0])
    manifest["exposure_type_effective"] = np.array([""] * len(manifest), dtype="U4")
    manifest["exposure_type_effective"][first] = "DA"  # a light the archive calls dark
    plan = build_calibration_plan(manifest, work_dir=tmp_path / "w", solver=PlanSolver(),
                                  log=lambda *_: None)
    row = plan.frames[plan.frames["file_name"] == "b0.fit"][0]
    assert row["frame_type"] == "dark" and row["type_conflict"] == "light"
    assert any(line.startswith("Warning: for 1 frame(s) the image statistics disagree")
               and "dark (statistics: light)" in line and "b0.fit" in line
               for line in plan.report)
