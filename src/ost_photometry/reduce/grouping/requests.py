"""Calibration requests for OST_OCS (bias / darks still to take).

:func:`calibration_requests` turns the table of
:func:`~ost_photometry.reduce.grouping.plan.missing_calibrations` into the
request file that the observatory control system OST_OCS reads from a
folder on the observatory PC and takes as a background task. The format is
defined in ``ost_observatory_control_system``,
``docs/schnittstellen/kalibrierauftraege_v1.md`` (JSON schema next to it).

Requests whose settings the FITS headers do not give reliably (column
``uncertain``, e.g. MaxIm DL's "Fast" / "Normal" instead of the QHY readout
mode) are kept, but OST_OCS takes them only after a person has corrected
the values and emptied ``uncertain``.
"""

from __future__ import annotations

import json
import math
import os
import re
from collections.abc import Mapping
from datetime import UTC, datetime
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

from astropy.table import Table

from ...camera_specs import PLACEHOLDER_READOUT_MODES, catalog_readout_modes

#: ``format`` and ``schemaVersion`` of the request file.
REQUEST_FORMAT = "ost-calibration-requests"
REQUEST_SCHEMA_VERSION = 1

#: Column names of ``missing_calibrations`` -> field names of the file.
_UNCERTAIN_FIELDS = {
    "camera": "camera",
    "readout_mode": "readoutMode",
    "gain": "gain",
    "offset": "offset",
    "set_temp": "setTempC",
}

_ID_LENGTH = 120


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9.]+", "-", text.lower()).strip("-.")


def _number(value: object) -> int | float | None:
    """JSON number (``int`` when whole), ``None`` for missing values."""
    try:
        number = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None
    if not math.isfinite(number):
        return None
    return int(number) if number.is_integer() else number


def _binning(text: object) -> list[int]:
    match = re.fullmatch(r"\s*(\d+)\s*x\s*(\d+)\s*", str(text))
    return [int(match.group(1)), int(match.group(2))] if match else [1, 1]


def _split(text: object) -> list[str]:
    return [part for part in str(text or "").split(";") if part]


def _request_id(row: Mapping, exposure: float, used: set[str]) -> str:
    base = _slug(f"{row['kind']}-{row['electronic_id'] or row['camera']}")
    if row["kind"] == "dark":
        base += f"-{exposure:g}s"
    base = base[:_ID_LENGTH] or "request"
    rid, n = base, 2
    while rid in used:
        suffix = f"-{n}"
        rid, n = base[: _ID_LENGTH - len(suffix)] + suffix, n + 1
    used.add(rid)
    return rid


def _package_version() -> str:
    try:
        return version("ost_photometry")
    except PackageNotFoundError:
        return "unknown"


def calibration_requests(
    missing: Table,
    *,
    workspace: str = "",
    tool: str = "",
    created: datetime | None = None,
) -> dict:
    """Request file (``schemaVersion`` 1) for the rows of ``missing``.

    ``workspace`` and ``tool`` are for information only (no personal names).
    A placeholder readout mode becomes ``null``; so does a missing one. A
    ``null`` that is not listed in ``uncertain`` means the camera has no
    selectable readout mode.
    """
    if not tool:
        tool = f"ost_photometry {_package_version()}"
    created = created or datetime.now(UTC)
    used: set[str] = set()
    requests = []
    for row in missing:
        uncertain_columns = _split(row["uncertain"]) if "uncertain" in missing.colnames else []
        uncertain = [_UNCERTAIN_FIELDS[c] for c in uncertain_columns if c in _UNCERTAIN_FIELDS]
        camera = _slug(str(row["camera"])) or "unknown"
        mode = str(row["readout_mode"] or "").strip()
        #   also for tables written before column ``uncertain`` existed: a
        #   MaxIm placeholder hides the mode (GAIN is the driver setting and
        #   stays trusted); no mode at all is unknown only for cameras with
        #   selectable modes
        if mode.lower() in PLACEHOLDER_READOUT_MODES:
            mode = ""
            uncertain.append("readoutMode")
        elif not mode and catalog_readout_modes(camera):
            uncertain.append("readoutMode")
        if camera == "unknown":
            uncertain.append("camera")
        kind = str(row["kind"])
        exposure = float(row["exptime"]) if kind == "dark" else 0.0
        values = {
            "gain": _number(row["gain"]),
            "offset": _number(row["offset"]),
            "setTempC": _number(row["set_temp"]),
        }
        #   every unknown value is listed as uncertain
        for name, value in values.items():
            if value is None and name not in uncertain:
                uncertain.append(name)
        set_temp = values["setTempC"]
        request = {
            "id": _request_id(row, exposure, used),
            "kind": kind,
            "camera": camera,
            "instrume": str(row["instrume"]),
            "binning": _binning(row["binning"]),
            "readoutMode": mode or None,
            "gain": values["gain"],
            "offset": values["offset"],
            "setTempC": float(set_temp) if set_temp is not None else None,
            "exposureSeconds": exposure,
            "frames": int(row["n_frames"]),
            "required": bool(row["required"]),
            "uncertain": [f for f in _UNCERTAIN_FIELDS.values() if f in uncertain],
            "reason": str(row["reason"]),
            "neededFor": _split(row["needed_for"]),
            "setupKey": str(row["electronic_id"]),
        }
        requests.append(request)
    source = {"tool": tool}
    if workspace:
        source["workspace"] = workspace
    return {
        "format": REQUEST_FORMAT,
        "schemaVersion": REQUEST_SCHEMA_VERSION,
        "createdUtc": created.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "source": source,
        "requests": requests,
    }


def write_calibration_requests(missing: Table, path: str | Path, **kwargs) -> dict:
    """Write :func:`calibration_requests` as JSON (also when empty).

    The file is written under a temporary name and then renamed, so that a
    synchronised folder never holds half a file.
    """
    data = calibration_requests(missing, **kwargs)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)
    return data


__all__ = [
    "REQUEST_FORMAT",
    "REQUEST_SCHEMA_VERSION",
    "calibration_requests",
    "write_calibration_requests",
]
