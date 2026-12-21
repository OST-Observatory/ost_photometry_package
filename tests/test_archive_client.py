"""Archive client and fetch logic against a fake HTTP session (no network)."""

from __future__ import annotations

import hashlib
import io
import json
from urllib.parse import parse_qs, urlsplit

import numpy as np
import pytest
from astropy.io import fits

from ost_photometry.archive import client as client_mod
from ost_photometry.archive.cache import FileCache, frame_link_name, link_frames
from ost_photometry.archive.client import ArchiveClient, ArchiveError, RateLimiter
from ost_photometry.archive.fetch import (
    collect_records,
    fetch_dataset,
    is_calibration_candidate,
    is_light_record,
    record_to_row,
)

BASE = "https://example.org/data_archive"


class FakeResponse:
    def __init__(self, status=200, payload=None, content=b"", headers=None):
        self.status_code = status
        self._payload = payload
        self._content = content
        self.headers = headers or {}
        self.text = json.dumps(payload) if payload is not None else ""

    def json(self):
        if self._payload is None:
            raise ValueError("no json")
        return self._payload

    def iter_content(self, chunk_size=1):
        stream = io.BytesIO(self._content)
        while True:
            block = stream.read(chunk_size)
            if not block:
                return
            yield block

    def close(self):
        pass


class FakeSession:
    """Routes ``path -> handler(method, params, json, headers)``."""

    def __init__(self, routes):
        self.routes = routes
        self.calls = []

    def request(self, method, url, params=None, json=None, headers=None, timeout=None, stream=False):
        parts = urlsplit(url)
        path = parts.path
        query = dict(params or {})
        query.update({k: v[0] for k, v in parse_qs(parts.query).items()})
        self.calls.append((method, path, query, json, headers))
        handler = self.routes.get(path)
        if handler is None:
            return FakeResponse(404, {"detail": "Not found"})
        return handler(method, query, json, headers or {})


def _fits_bytes(imagetyp="Light Frame", filt="V", obj="M57", frame=0, exptime=60.0,
                readoutm="Normal"):
    header = fits.Header()
    header["FRAMENO"] = frame
    header["IMAGETYP"] = imagetyp
    header["FILTER"] = filt
    header["OBJECT"] = obj
    header["INSTRUME"] = "QHYCCD-Cameras-Capture"
    header["XBINNING"] = 3
    header["OFFSET"] = 5
    header["READOUTM"] = readoutm
    header["DATE-OBS"] = "2022-03-09T01:00:00"
    header["EXPTIME"] = exptime
    header["SET-TEMP"] = -15.0
    buffer = io.BytesIO()
    fits.PrimaryHDU(np.ones((4, 4), dtype=np.uint16), header).writeto(buffer)
    return buffer.getvalue()


def _record(pk, run_pk, run_name, etype="LI", ml="UK", target="M57", content=b"x", **extra):
    record = {
        "pk": pk,
        "observation_run": run_pk,
        "observation_run_name": run_name,
        "file_name": f"f{pk}.fit",
        "file_type": "FITS",
        "exposure_type": etype,
        "effective_exposure_type": etype,
        "exposure_type_ml": ml,
        "exposure_type_ml_abstained": False,
        "exposure_type_user": None,
        "content_hash": hashlib.sha256(content).hexdigest(),
        "file_size": len(content),
        "hjd": 2459647.5 + pk * 0.001,
        "obs_date": "2022-03-09 01:00:00",
        "exptime": 60.0,
        "instrument": "QHY 600M",
        "telescope": "CDK20",
        "main_target": target,
        "main_object_name": target,
        "main_object_id": 7,
        "ra": 283.4,
        "dec": 33.0,
        "spectrograph": "N",
        "spectroscopy": False,
    }
    record.update(extra)
    return record


def test_url_handles_api_paths_and_returned_links():
    client = ArchiveClient(BASE, session=FakeSession({}), rate_per_minute=0)
    assert client.url("runs/runs/") == BASE + "/api/runs/runs/"
    assert client.url("/api/runs/datafiles/3/download/") == BASE + "/api/runs/datafiles/3/download/"
    assert client.url("/data_archive/api/x/") == BASE + "/api/x/"
    assert client.url("https://other/x") == "https://other/x"


def test_login_uses_csrf_and_raises_rate(monkeypatch):
    def csrf(method, params, body, headers):
        return FakeResponse(200, {"authenticated": False, "csrfToken": "tok"})

    def login(method, params, body, headers):
        assert method == "POST"
        assert headers["X-CSRFToken"] == "tok"
        assert headers["Referer"] == BASE + "/"
        if body["password"] != "secret":
            return FakeResponse(401, {"error": "Invalid credentials"})
        return FakeResponse(200, {"user": {"username": body["username"]}})

    session = FakeSession(
        {"/data_archive/api/users/auth/csrf/": csrf, "/data_archive/api/users/auth/login/": login}
    )
    client = ArchiveClient(BASE, session=session)
    with pytest.raises(ArchiveError, match="Invalid credentials"):
        client.login("alice", "wrong", prompt=False)
    assert not client.authenticated
    monkeypatch.setenv(client_mod.ENV_USER, "alice")
    monkeypatch.setenv(client_mod.ENV_PASSWORD, "secret")
    client.login(prompt=False)
    assert client.authenticated
    assert client._limiter.rate_per_minute == client_mod.RATE_AUTHENTICATED
    # The password never appears in anything the client keeps.
    assert "secret" not in repr(vars(client))


def test_login_without_credentials_and_prompt_disabled(monkeypatch):
    monkeypatch.delenv(client_mod.ENV_USER, raising=False)
    monkeypatch.delenv(client_mod.ENV_PASSWORD, raising=False)
    monkeypatch.setattr(client_mod, "password_from_keyring", lambda username: None)
    client = ArchiveClient(BASE, session=FakeSession({}))
    with pytest.raises(ArchiveError, match="No archive credentials"):
        client.login(prompt=False)
    monkeypatch.setenv(client_mod.ENV_USER, "alice")
    with pytest.raises(ArchiveError, match="No archive credentials"):
        client.login(prompt=False)


def test_login_takes_the_password_from_the_keyring(monkeypatch):
    def csrf(method, params, body, headers):
        return FakeResponse(200, {"authenticated": False, "csrfToken": "tok"})

    def login(method, params, body, headers):
        if (body["username"], body["password"]) != ("alice", "from-wallet"):
            return FakeResponse(401, {"error": "Invalid credentials"})
        return FakeResponse(200, {"user": {"username": body["username"]}})

    monkeypatch.setenv(client_mod.ENV_USER, "alice")
    monkeypatch.delenv(client_mod.ENV_PASSWORD, raising=False)
    asked = []
    monkeypatch.setattr(client_mod, "password_from_keyring",
                        lambda username: asked.append(username) or "from-wallet")
    session = FakeSession(
        {"/data_archive/api/users/auth/csrf/": csrf, "/data_archive/api/users/auth/login/": login}
    )
    client = ArchiveClient(BASE, session=session)
    client.login(prompt=False)
    assert client.authenticated and asked == ["alice"]
    assert "from-wallet" not in repr(vars(client))
    # an explicit password or the environment wins over the keyring
    asked.clear()
    monkeypatch.setenv(client_mod.ENV_PASSWORD, "from-wallet")
    client.login(prompt=False)
    assert asked == []


def test_keyring_lookup_never_raises(monkeypatch):
    import sys
    import types

    broken = types.ModuleType("keyring")

    def get_password(service, username):
        raise RuntimeError("wallet locked")

    broken.get_password = get_password
    monkeypatch.setitem(sys.modules, "keyring", broken)
    assert client_mod.password_from_keyring("alice") is None
    ok = types.ModuleType("keyring")
    ok.get_password = lambda service, username: "pw" if service == "ost_archive" else None
    monkeypatch.setitem(sys.modules, "keyring", ok)
    assert client_mod.password_from_keyring("alice") == "pw"
    monkeypatch.setitem(sys.modules, "keyring", None)  # not installed
    assert client_mod.password_from_keyring("alice") is None


def test_paging_counts_pages_and_retry_after():
    pages = {1: [{"pk": 1}, {"pk": 2}], 2: [{"pk": 3}]}
    attempts = {"n": 0}

    def runs(method, params, body, headers):
        attempts["n"] += 1
        if attempts["n"] == 1:
            return FakeResponse(429, {"detail": "slow down"}, headers={"Retry-After": "2"})
        page = int(params["page"])
        return FakeResponse(
            200,
            {"count": 3, "next": "http://wrong-scheme/next" if page == 1 else None,
             "results": pages[page]},
        )

    slept = []
    client = ArchiveClient(
        BASE, session=FakeSession({"/data_archive/api/runs/runs/": runs}),
        rate_per_minute=0, sleep=slept.append,
    )
    assert [r["pk"] for r in client.runs(ordering="name")] == [1, 2, 3]
    assert slept == [2.0]


def test_http_error_is_reported():
    client = ArchiveClient(BASE, session=FakeSession({}), rate_per_minute=0, max_retries=0)
    with pytest.raises(ArchiveError, match="HTTP 404"):
        client.run(99)


def test_rate_limiter_spaces_requests():
    now = {"t": 0.0}
    slept = []

    def sleep(seconds):
        slept.append(seconds)
        now["t"] += seconds

    limiter = RateLimiter(60, clock=lambda: now["t"], sleep=sleep)
    limiter.wait()
    limiter.wait()
    assert slept == [pytest.approx(1.0)]


def test_download_verifies_checksum(tmp_path):
    content = _fits_bytes()

    def download(method, params, body, headers):
        return FakeResponse(200, content=content)

    session = FakeSession({"/data_archive/api/runs/datafiles/5/download/": download})
    client = ArchiveClient(BASE, session=session, rate_per_minute=0)
    good = hashlib.sha256(content).hexdigest()
    path = client.download(5, tmp_path / "a.fit", expected_sha256=good)
    assert path.read_bytes() == content
    with pytest.raises(ArchiveError, match="Checksum mismatch"):
        client.download(5, tmp_path / "b.fit", expected_sha256="0" * 64)
    assert not (tmp_path / "b.fit").exists()
    assert not (tmp_path / "b.fit.part").exists()


def test_record_classification_helpers():
    assert is_light_record(_record(1, 1, "r", "LI", "LI"))
    assert is_light_record(_record(1, 1, "r", "LI", "UK"))
    assert not is_light_record(_record(1, 1, "r", "LI", "FL"))  # ML says flat
    assert is_calibration_candidate(_record(1, 1, "r", "LI", "FL"))
    assert is_calibration_candidate(_record(1, 1, "r", "UK", "UK"))
    assert not is_calibration_candidate(_record(1, 1, "r", "LI", "UK"))
    user_light = _record(1, 1, "r", "FL", "FL", exposure_type_user="LI")
    assert is_light_record(user_light) and not is_calibration_candidate(user_light)
    row = record_to_row(_record(1, 1, "r", ra=0.0, dec=0.0), role="target")
    assert np.isnan(row["ra"])  # archive placeholder 0/0 means unknown


def _archive_routes(files):
    """Two runs (science + neighbour) with lights, flats and a second target."""
    runs = [
        {"pk": 1, "name": "2022-03-08", "mid_observation_jd": 2459647.6},
        {"pk": 2, "name": "2022-03-10", "mid_observation_jd": 2459649.6},
        {"pk": 3, "name": "2022-05-01", "mid_observation_jd": 2459700.6},
    ]
    run_files = {
        1: [
            _record(10, 1, "2022-03-08", "LI", "LI", "M57", files[10]),
            _record(11, 1, "2022-03-08", "LI", "LI", "M104", files[11]),
            _record(12, 1, "2022-03-08", "FL", "FL", "-", files[12]),
            {**_record(13, 1, "2022-03-08"), "file_type": "JPG"},
        ],
        2: [
            _record(20, 2, "2022-03-10", "DA", "DA", "-", files[20]),
            _record(21, 2, "2022-03-10", "LI", "LI", "NGC 1", files[21]),
        ],
        3: [_record(30, 3, "2022-05-01", "FL", "FL", "-", files[30])],
    }

    def runs_view(method, params, body, headers):
        selected = [r for r in runs if not params.get("name") or params["name"] in r["name"]]
        return FakeResponse(200, {"count": len(selected), "next": None, "results": selected})

    def datafiles(method, params, body, headers):
        result = run_files[int(params["observation_run"])]
        return FakeResponse(200, {"count": len(result), "next": None, "results": result})

    routes = {
        "/data_archive/api/runs/runs/": runs_view,
        "/data_archive/api/runs/datafiles/": datafiles,
    }
    for pk, content in files.items():
        routes[f"/data_archive/api/runs/datafiles/{pk}/download/"] = (
            lambda m, p, b, h, c=content: FakeResponse(200, content=c)
        )
    return routes


def test_collect_records_run_mode_with_targets_and_neighbours():
    files = {pk: _fits_bytes(frame=pk) for pk in (10, 11, 12, 20, 21, 30)}
    client = ArchiveClient(BASE, session=FakeSession(_archive_routes(files)), rate_per_minute=0)
    rows = collect_records(client, run_name="2022-03-08", calib_window_days=3)
    roles = {r["frame_id"]: r["role"] for r in rows}
    assert roles == {
        "10": "target", "11": "target", "12": "calibration",
        "20": "calibration", "21": "context",
    }
    rows = collect_records(client, run_name="2022-03-08", targets=["m 57"], calib_window_days=3)
    roles = {r["frame_id"]: r["role"] for r in rows}
    assert roles["10"] == "target" and roles["11"] == "context"


def test_fetch_dataset_downloads_merges_headers_and_uses_cache(tmp_path):
    files = {
        pk: _fits_bytes(filt="B" if pk == 12 else "V", frame=pk)
        for pk in (10, 11, 12, 20, 21, 30)
    }
    session = FakeSession(_archive_routes(files))
    client = ArchiveClient(BASE, session=session, rate_per_minute=0)
    manifest, report = fetch_dataset(
        client, run_name="2022-03-08", calib_window_days=3, cache_dir=tmp_path / "cache"
    )
    assert report.failures == []
    assert report.n_downloaded == 4 and report.n_cached == 0
    assert report.skipped_non_fits == 1
    assert report.targets == {"M57": 1, "M104": 1}
    by_id = {str(r["frame_id"]): r for r in manifest}
    assert by_id["12"]["filter"] == "B"
    assert by_id["10"]["readoutm"] == "Normal"
    assert by_id["10"]["xbinning"] == 3
    assert by_id["21"]["downloaded"] == np.False_  # context: metadata only
    cached = FileCache(tmp_path / "cache").path_for(str(by_id["10"]["sha256"]))
    assert cached.is_file()
    _, report2 = fetch_dataset(
        client, run_name="2022-03-08", calib_window_days=3, cache_dir=tmp_path / "cache"
    )
    assert report2.n_downloaded == 0 and report2.n_cached == 4
    assert any("Targets" in line for line in report.lines())


def test_link_frames_names_are_unique(tmp_path):
    a = tmp_path / "a" / "img.fit"
    b = tmp_path / "b" / "img.fit"
    for p in (a, b):
        p.parent.mkdir()
        p.write_bytes(b"x")
    links = link_frames(
        [{"frame_id": "1", "file_name": "img.fit", "local_path": str(a)},
         {"frame_id": "2", "file_name": "img.fit", "local_path": str(b)},
         {"frame_id": "3", "file_name": "gone.fit", "local_path": str(tmp_path / "gone.fit")}],
        tmp_path / "links",
    )
    assert set(links) == {"1", "2"}
    assert links["1"].name == frame_link_name("1", "img.fit") != links["2"].name
    assert links["1"].resolve() == a.resolve()


def test_unreadable_download_is_reported_not_counted(tmp_path):
    files = {pk: _fits_bytes(frame=pk) for pk in (10, 11, 12, 20, 21, 30)}
    files[12] = b"this is not a FITS file"
    client = ArchiveClient(BASE, session=FakeSession(_archive_routes(files)), rate_per_minute=0)
    manifest, report = fetch_dataset(
        client, run_name="2022-03-08", calib_window_days=3, cache_dir=tmp_path / "c"
    )
    assert [name for name, _ in report.failures] == ["f12.fit"]
    assert report.n_downloaded == 3
    by_id = {str(r["frame_id"]): r for r in manifest}
    assert not by_id["12"]["downloaded"]


def test_fetch_missing_darks_with_dark_finder(tmp_path):
    """Lights of 300 s without darks: the dark finder supplies them.

    The closest run has darks in another readout mode and is skipped.
    """
    mode = "High Gain Mode 16BIT"
    files = {10: _fits_bytes(frame=10, exptime=300.0, readoutm=mode),
             11: _fits_bytes(frame=11, exptime=300.0, readoutm=mode),
             40: _fits_bytes("Dark Frame", frame=40, exptime=300.0, readoutm="Extend Fullwell"),
             50: _fits_bytes("Dark Frame", frame=50, exptime=300.0, readoutm="High Gain Mode"),
             51: _fits_bytes("Dark Frame", frame=51, exptime=300.0, readoutm="High Gain Mode"),
             60: _fits_bytes("Bias Frame", frame=60, exptime=0.0, readoutm="High Gain Mode")}
    runs = [{"pk": 1, "name": "2026-03-26", "mid_observation_jd": 2461126.0}]
    run_files = {
        1: [_record(10, 1, "2026-03-26", content=files[10], exptime=300.0, hjd=2461126.0),
            _record(11, 1, "2026-03-26", content=files[11], exptime=300.0, hjd=2461126.1)],
        4: [_record(40, 4, "2026-03-28", "DA", "DA", "-", files[40], exptime=300.0)],
        5: [_record(50, 5, "2026-02-10", "DA", "DA", "-", files[50], exptime=300.0),
            _record(51, 5, "2026-02-10", "DA", "DA", "-", files[51], exptime=300.0),
            _record(52, 5, "2026-02-10", "FL", "FL", "-", b"flat"),
            _record(60, 5, "2026-02-10", "BI", "BI", "-", files[60], exptime=0.0)],
    }
    finder_calls = []

    def finder(method, params, body, headers):
        finder_calls.append((body, headers))
        hit = {"exptime": 300.0, "ccd_temp": -15.0, "gain": None, "offset": 5,
               "binning_x": 3, "binning_y": 3}
        if body.get("frame_type") == "bias":
            return FakeResponse(200, {"count": 1, "frame_type": "bias", "results": [
                {"id": 60, "frame_type": "bias", "observation_run": "2026-02-10",
                 "observation_run_id": 5, "hjd": 2461082.0, **hit, "exptime": 0.0}]})
        return FakeResponse(200, {"count": 3, "results": [
            {"id": 40, "observation_run": "2026-03-28", "observation_run_id": 4,
             "hjd": 2461128.0, **hit},
            {"id": 50, "observation_run": "2026-02-10", "observation_run_id": 5,
             "hjd": 2461082.0, **hit},
            {"id": 51, "observation_run": "2026-02-10", "observation_run_id": 5,
             "hjd": 2461082.0, **hit},
        ]})

    routes = {
        "/data_archive/api/runs/runs/": lambda m, p, b, h: FakeResponse(
            200, {"count": 1, "next": None, "results": runs}),
        "/data_archive/api/runs/datafiles/": lambda m, p, b, h: FakeResponse(
            200, {"count": 9, "next": None, "results": run_files[int(p["observation_run"])]}),
        "/data_archive/api/users/auth/csrf/": lambda m, p, b, h: FakeResponse(
            200, {"csrfToken": "tok"}),
        "/data_archive/api/runs/dark-finder/": finder,
    }
    for pk, content in files.items():
        routes[f"/data_archive/api/runs/datafiles/{pk}/download/"] = (
            lambda m, p, b, h, c=content: FakeResponse(200, content=c))
    client = ArchiveClient(BASE, session=FakeSession(routes), rate_per_minute=0)

    # Anonymous: reported, not searched.
    _, report = fetch_dataset(client, run_name="2026-03-26", calib_window_days=0,
                              cache_dir=tmp_path / "c0")
    assert finder_calls == [] and "needs an archive login" in report.dark_finder[0]

    client.authenticated = True
    manifest, report = fetch_dataset(client, run_name="2026-03-26", calib_window_days=0,
                                     cache_dir=tmp_path / "cache")
    body, headers = finder_calls[0]
    assert body["frame_type"] == "dark" and body["exptime"] == 300.0
    assert body["exptime_tolerance"] == pytest.approx(15.0)  # max(0.5 s, 5 %)
    assert body["ccd_temp"] == -15.0 and body["offset"] == 5
    assert body["binning_x"] == 3 and "gain" not in body and headers["X-CSRFToken"] == "tok"
    assert finder_calls[1][0]["frame_type"] == "bias"
    ids = {str(r["frame_id"]): str(r["role"]) for r in manifest}
    assert ids == {"10": "target", "11": "target", "50": "calibration", "51": "calibration",
                   "60": "calibration"}
    assert "skipped (other readout mode)" in report.dark_finder[0]
    assert "2 frames from run 2026-02-10" in report.dark_finder[1]
    assert report.dark_finder[2].startswith("bias:") and "1 frames from run" in report.dark_finder[2]
    assert any("Dark / bias finder" in line for line in report.lines())


def test_dark_needs_ignores_covered_setups():
    from ost_photometry.archive.fetch import dark_needs

    light = {"role": "target", "local_path": "x", "exptime": 300.0, "set_temp": -15.0,
             "instrument_archive": "QHY600M", "naxis1": 10, "naxis2": 10, "xbinning": 2,
             "ybinning": 2, "gain": 56.0, "offset": 30.0, "readoutm": "High Gain Mode 16BIT",
             "jd": 1.0}
    dark = {**light, "role": "calibration", "imagetyp": "Dark Frame", "set_temp": -14.0,
            "readoutm": "High Gain Mode"}  # same mode after normalisation
    assert dark_needs([light, dark]) == []
    assert len(dark_needs([light, {**dark, "offset": 10.0}])) == 1
    assert len(dark_needs([light, {**dark, "exptime": 120.0}])) == 1
    need = dark_needs([light, {**light}])[0]
    assert need.n_frames == 2 and "300 s darks" in need.describe()
    # 120 s darks cover 123 s lights (5 % tolerance), not 130 s ones.
    assert dark_needs([{**light, "exptime": 123.0}, {**dark, "exptime": 120.0}]) == []
    assert len(dark_needs([{**light, "exptime": 130.0}, {**dark, "exptime": 120.0}])) == 1


def test_bias_needs():
    from ost_photometry.archive.fetch import bias_needs

    light = {"role": "target", "local_path": "x", "exptime": 300.0, "set_temp": -15.0,
             "instrument_archive": "QHY600M", "naxis1": 10, "naxis2": 10, "xbinning": 2,
             "gain": 56.0, "offset": 30.0, "readoutm": "High Gain Mode", "jd": 1.0}
    bias = {**light, "role": "calibration", "imagetyp": "Bias Frame", "exptime": 0.0}
    assert bias_needs([light, bias]) == []
    (need,) = bias_needs([light, {**light, "exptime": 60.0}, {**bias, "gain": 0.0}])
    assert need.kind == "bias" and need.n_frames == 2 and need.describe().startswith("bias:")


def test_retries_and_query_steps_are_logged():
    lines = []
    calls = {"n": 0}

    def flaky(method, params, body, headers):
        calls["n"] += 1
        if calls["n"] == 1:
            return FakeResponse(429, {"detail": "slow down"}, headers={"Retry-After": "7"})
        return FakeResponse(200, {"count": 1, "next": None,
                                  "results": [{"pk": 1, "name": "2022-03-08"}]})

    routes = {"/data_archive/api/runs/runs/": flaky,
              "/data_archive/api/runs/datafiles/": lambda m, p, b, h: FakeResponse(
                  200, {"count": 0, "next": None, "results": []})}
    slept = []
    client = ArchiveClient(BASE, session=FakeSession(routes), rate_per_minute=0,
                           sleep=slept.append, log=lines.append)
    collect_records(client, run_name="2022-03-08", calib_window_days=0, log=lines.append)
    assert slept == [7.0]
    assert any("HTTP 429, retry 1/5 in 7 s" in line for line in lines)
    assert any("Searching the run" in line for line in lines)
    assert any("Listing the files of run 2022-03-08" in line for line in lines)


def test_paging_halves_the_page_size_after_a_timeout():
    import requests

    files = [{"pk": i} for i in range(90)]
    seen = []

    class SlowSession(FakeSession):
        def request(self, method, url, params=None, **kwargs):
            limit = int(params["limit"])
            seen.append((int(params["page"]), limit))
            if limit > 50:
                raise requests.ReadTimeout("slow")
            start = (int(params["page"]) - 1) * limit
            batch = files[start:start + limit]
            nxt = "x" if start + limit < len(files) else None
            return FakeResponse(200, {"count": len(files), "next": nxt, "results": batch})

    lines = []
    client = ArchiveClient(BASE, session=SlowSession({}), rate_per_minute=0,
                           sleep=lambda s: None, log=lines.append)
    result = client.datafiles(run_pk=1, file_type="FITS")
    assert [r["pk"] for r in result] == list(range(90))
    assert seen[:3] == [(1, 200), (1, 100), (1, 50)] and (2, 50) in seen
    assert any("retrying with 100 entries per page" in line for line in lines)



def test_dark_finder_without_temperature_sends_valid_json():
    """Lights without CCD-TEMP (SBIG STF-8300): NaN is no JSON; the finder
    searches every temperature (the archive keeps unknown ones as -999)."""
    import json
    import math

    bodies = []

    def finder(method, params, body, headers):
        json.dumps(body, allow_nan=False)  # what requests does before sending
        bodies.append(body)
        return FakeResponse(200, {"count": 0, "results": []})

    routes = {
        "/data_archive/api/users/auth/csrf/": lambda m, p, b, h: FakeResponse(
            200, {"csrfToken": "tok"}),
        "/data_archive/api/runs/dark-finder/": finder,
    }
    client = ArchiveClient(BASE, session=FakeSession(routes), rate_per_minute=0)
    client.authenticated = True
    for temperature in (float("nan"), None):
        assert client.find_calibration_frames(
            "dark", exptime=60.0, ccd_temp=temperature, instrument="STF-8300",
            naxis1=3352, naxis2=2532, temp_tolerance=2.0) == []
    for body in bodies:
        assert body["ccd_temp"] - body["temp_tolerance"] <= -999 <= body["ccd_temp"] + body["temp_tolerance"]
    client.find_calibration_frames("bias", ccd_temp=-30.0, instrument="QHY600M",
                                   naxis1=4788, naxis2=3194, temp_tolerance=2.0)
    assert bodies[-1]["ccd_temp"] == -30.0 and bodies[-1]["temp_tolerance"] == 2.0
    assert not any(math.isnan(v) for b in bodies for v in b.values() if isinstance(v, float))


def test_dark_finder_warns_about_lights_without_temperature(tmp_path):
    from ost_photometry.archive.cache import FileCache
    from ost_photometry.archive.fetch import FetchReport, fetch_missing_calibrations

    def finder(method, params, body, headers):
        return FakeResponse(200, {"count": 0, "results": []})

    routes = {
        "/data_archive/api/users/auth/csrf/": lambda m, p, b, h: FakeResponse(
            200, {"csrfToken": "tok"}),
        "/data_archive/api/runs/dark-finder/": finder,
    }
    client = ArchiveClient(BASE, session=FakeSession(routes), rate_per_minute=0)
    client.authenticated = True
    light = {"frame_id": "1", "pk": 1, "frame_type": "light", "imagetyp": "Light Frame",
             "exptime": 60.0, "instrume": "SBIG STF-8300", "naxis1": 3352, "naxis2": 2532,
             "xbinning": 1, "ybinning": 1, "jd": 2459647.5, "role": "target",
             "local_path": str(tmp_path / "l1.fit"),
             "set_temp": float("nan"), "ccd_temp": float("nan")}
    report = FetchReport()
    fetch_missing_calibrations(client, [light], FileCache(tmp_path), report=report)
    lines = [line for line in report.dark_finder if "sensor temperature unknown" in line]
    assert lines and "unknown_temperature_policy='exclude_lights'" in lines[0]
    assert "at unknown temperature" in lines[0]
