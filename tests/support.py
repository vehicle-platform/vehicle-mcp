"""Synthetic vehicle-server responses for the tests (no network, no real ride data)."""

from __future__ import annotations

import copy
from typing import Any

import httpx

from vehicle_mcp.stats import compute_stats

TOKEN = "test-token"

ENGINE_SPEED: dict[str, Any] = {
    "name": "did.ENGINE_SPEED",
    "kind": "did",
    "unit": "rpm",
    "points_total": 5,
    "downsampled": False,
    "t_ms": [0, 100, 200, 300, 400],
    "v": [1000, 2000, 3000, 4000, 5000],
}

ENGINE_SPEED_B: dict[str, Any] = {
    **ENGINE_SPEED,
    "v": [1500, 2500, 3500, 4500, 5500],
}

LEAN_ANGLE: dict[str, Any] = {
    "name": "derived.LEAN_ANGLE",
    "kind": "derived",
    "unit": "deg",
    "points_total": 5,
    "downsampled": False,
    "t_ms": [0, 100, 200, 300, 400],
    "v": [10, 20, 30, 20, 10],
}

LEAN_ANGLE_RAD: dict[str, Any] = {
    **LEAN_ANGLE,
    "unit": "rad",
    "v": [0.17, 0.35, 0.52, 0.35, 0.17],
}

HAND: dict[str, Any] = {
    "name": "did.HAND",
    "kind": "did",
    "unit": "count",
    "points_total": 8,
    "downsampled": False,
    "t_ms": [0, 100, 200, 300, 400, 500, 600, 700],
    "v": [2, 4, 4, 4, 5, 5, 7, 9],
}

DOWNSAMPLED: dict[str, Any] = {
    "name": "did.DOWNSAMPLED",
    "kind": "did",
    "unit": "rpm",
    "points_total": 10_000,
    "downsampled": True,
    "t_ms": [0, 1000],
    "v": [1, 9],
}

EMPTY: dict[str, Any] = {
    "name": "did.EMPTY",
    "kind": "did",
    "unit": "count",
    "points_total": 0,
    "downsampled": False,
    "t_ms": [],
    "v": [],
}

GPS_LATITUDE: dict[str, Any] = {
    "name": "sensor.gps_latitude",
    "kind": "sensor",
    "unit": "deg",
    "points_total": 3,
    "downsampled": False,
    "t_ms": [0, 100, 200],
    "v": [41.0, 41.1, 41.2],
}

COOLANT_TEMP: dict[str, Any] = {
    "name": "did.COOLANT_TEMP",
    "kind": "did",
    "unit": "degC",
    "points_total": 8,
    "downsampled": False,
    "t_ms": [0, 100, 200, 300, 400, 500, 600, 700],
    "v": [80.0, 82.0, 85.0, 90.0, 95.0, 100.0, 104.0, 108.123],
}

BATTERY_VOLTAGE: dict[str, Any] = {
    "name": "did.BATTERY_VOLTAGE",
    "kind": "did",
    "unit": "V",
    "points_total": 8,
    "downsampled": False,
    "t_ms": [0, 100, 200, 300, 400, 500, 600, 700],
    "v": [13.8, 13.8, 13.8, 13.8, 13.8, 13.8, 13.8, 13.8],
}

SERIES_BY_SESSION: dict[str, list[dict[str, Any]]] = {
    "s1": [ENGINE_SPEED, LEAN_ANGLE, HAND, GPS_LATITUDE],
    "s2": [ENGINE_SPEED_B, GPS_LATITUDE],
    "rad": [LEAN_ANGLE_RAD, GPS_LATITUDE],
    "down": [DOWNSAMPLED, GPS_LATITUDE],
    "empty": [EMPTY],
    "clean": [ENGINE_SPEED],
    "hot": [ENGINE_SPEED, COOLANT_TEMP, BATTERY_VOLTAGE, GPS_LATITUDE],
}

HOT_SESSIONS: list[dict[str, Any]] = [
    {"session_id": "s1", "created_utc": "2026-10-01T10:00:00Z"},
    {"session_id": "hot", "created_utc": "2026-10-05T10:00:00Z"},
]

RIDE_SESSIONS: list[dict[str, Any]] = [
    {
        "session_id": "ride-early",
        "created_utc": "2026-10-01T09:00:00Z",
        "packet_count": 100,
        "loss_percent": 0.1,
        "status": "ok",
    },
    {
        "session_id": "ride-middle",
        "created_utc": "2026-10-01T22:00:00+02:00",
        "packet_count": 200,
        "loss_percent": 0.2,
        "status": "ok",
    },
    {
        "session_id": "ride-failed",
        "created_utc": "2026-10-02T12:00:00Z",
        "packet_count": 400,
        "loss_percent": 0.4,
        "status": "fail",
    },
    {
        "session_id": "ride-late",
        "created_utc": "2026-10-03T09:00:00Z",
        "packet_count": 300,
        "loss_percent": 0.3,
        "status": "ok",
    },
    {
        "session_id": "ride-september",
        "created_utc": "2026-09-30T23:59:59Z",
        "packet_count": 999,
        "loss_percent": 0.9,
        "status": "warn",
    },
    {
        "session_id": "ride-undated",
        "packet_count": 50,
        "loss_percent": 0.0,
        "status": "warn",
    },
    {
        "session_id": "ride-bad-date",
        "created_utc": "not-a-date",
        "packet_count": 25,
        "loss_percent": 0.2,
        "status": "ok",
    },
]

SUMMARY_BY_SESSION: dict[str, dict[str, Any]] = {
    "hot": {
        "session_id": "hot",
        "ride_definition": "session",
        "defs_version": "vtest",
        "signals": [
            {
                "name": "ride_time",
                "status": "computed",
                "unit": "s",
                "kind": "scalar",
                "value": 3601.456,
            },
            {
                "name": "ride_distance",
                "status": "computed",
                "unit": "km",
                "kind": "scalar",
                "value": 42.5,
            },
            {
                "name": "ride_stop_count",
                "status": "computed",
                "unit": "count",
                "kind": "scalar",
                "value": 3,
            },
            {"name": "ride_fuel_used", "status": "missing_inputs", "missing": ["did.X"]},
        ],
    },
    "s1": {
        "session_id": "s1",
        "ride_definition": "session",
        "defs_version": "vtest",
        "signals": [
            {
                "name": "ride_distance",
                "status": "computed",
                "unit": "km",
                "range": [0.0, 2000.0],
                "kind": "scalar",
                "value": 12.3,
                "flag": None,
            },
            {
                "name": "ride_time",
                "status": "computed",
                "unit": "s",
                "range": [0.0, 86400.0],
                "kind": "scalar",
                "value": 90.0,
                "flag": None,
            },
            {
                "name": "ride_fuel_used",
                "status": "missing_inputs",
                "missing": ["did.ENGINE_FUEL_RATE"],
            },
            {
                "name": "ride_coolant_time_at_temp",
                "status": "computed",
                "unit": "s",
                "range": [0.0, 600.0],
                "kind": "binned",
                "axes": [
                    {
                        "input": "did.COOLANT_TEMP",
                        "unit": "degC",
                        "edges": [[40.0, 60.0], [60.0, 80.0]],
                    }
                ],
                "cells": [
                    {"index": 0, "axes": [0], "value": 1.0, "flag": None},
                    {"index": 1, "axes": [1], "value": None, "flag": None},
                ],
                "total_s": 10.0,
                "outside_s": 2.0,
            },
        ],
    },
}

RIDES_PAYLOAD: dict[str, Any] = {
    "columns": [
        {"name": "ride_distance", "unit": "km"},
        {"name": "ride_time", "unit": "s"},
    ],
    "rows": [
        {
            "session_id": "ride-early",
            "created_utc": "2026-10-01T09:00:00Z",
            "values": {"ride_distance": 12.3, "ride_time": 90.0},
            "flags": {"ride_distance": None, "ride_time": None},
        },
        {
            "session_id": "ride-middle",
            "created_utc": "2026-10-01T22:00:00+02:00",
            "values": {"ride_distance": 0.0, "ride_time": None},
            "flags": {"ride_distance": "out_of_range", "ride_time": "missing_inputs"},
        },
    ],
    "skipped": 1,
}

SESSION_INDEX: list[dict[str, Any]] = [
    {
        "session_id": "s1",
        "created_utc": "2026-10-01T10:00:00Z",
        "imported_utc": "2026-10-01T10:05:00Z",
        "content_hash": "sha256:aaaa",
        "app_version": "0.5.0",
        "ble_schema_version": "1",
        "packet_count": 1200,
        "loss_percent": 0.0,
        "status": "ok",
        "has_imu": True,
        "defs_version": "0.19.1",
        "has_gps": True,
        "has_vehicle_signals": True,
        "has_derived": True,
    },
    {
        "session_id": "s2",
        "created_utc": "2026-10-02T10:00:00Z",
        "imported_utc": "2026-10-02T10:05:00Z",
        "content_hash": "sha256:bbbb",
        "app_version": "0.5.0",
        "ble_schema_version": "1",
        "packet_count": 1300,
        "loss_percent": 0.1,
        "status": "ok",
        "has_imu": True,
        "defs_version": "0.19.1",
        "has_gps": True,
        "has_vehicle_signals": True,
        "has_derived": True,
    },
]

FAILURES = {
    "missing": 404,
    "bad-request": 422,
    "unavailable": 503,
    "unauthorized": 401,
    "forbidden": 403,
}

DETAILS = {
    401: "bad bearer token",
    403: "read not allowed",
    404: "unknown session",
    422: "unknown series",
    503: "authenticated reads are not configured",
}


FAULT_ENTRY: dict[str, Any] = {
    "id": "F-TEST-01",
    "subsystem": "cooling",
    "root_cause": "synthetic coolant loss",
    "complaints": ["engine overheating", "temperature gauge too high", "coolant smell"],
    "complaints_i18n": {"zz": ["motu hotta", "gauga highu"]},
    "symptoms": [
        {"signal": "did.COOLANT_TEMP", "direction": "up", "condition": "at idle"},
        {"signal": "did.ENGINE_SPEED", "direction": "stable"},
    ],
    "needs": ["did.COOLANT_TEMP"],
    "residual": "none",
    "rating": {"severity": 8, "occurrence": 3, "detectability": 4},
    "detectable_now": True,
    "advise_stop": True,
    "rider_text": "Stop safely and have the motorcycle inspected.",
    "action": "inspect cooling system",
    "sources": [{"ref": "synthetic", "confidence": "high"}],
    "displayable": True,
}


MECH_ENTRY: dict[str, Any] = {
    "id": "F-TEST-ENG",
    "subsystem": "engine_mechanical",
    "root_cause": "synthetic valve clearance too loose",
    "complaints": ["valves make a noise", "ticking noise from the top of the engine"],
    "complaints_i18n": {"zz": ["valvu zonk", "topu tikka"]},
    "symptoms": [],
    "needs": [],
    "rating": {"severity": 5, "occurrence": 5, "detectability": 9},
    "detectable_now": False,
    "advise_stop": False,
    "rider_text": "A ticking from the top of the engine can mean loose valve clearance.",
    "action": "check the oil level, then have the valve clearance inspected",
    "sources": [{"ref": "synthetic", "confidence": "medium"}],
    "displayable": True,
}

FAULT_ENTRIES: list[dict[str, Any]] = [FAULT_ENTRY, MECH_ENTRY]

MARKS_BY_SESSION: dict[str, dict[str, Any]] = {
    "s1": {
        "ride_id": "s1",
        "start_utc_ms": 1_700_000_000_000,
        "end_utc_ms": 1_700_000_600_000,
        "marks": [
            {
                "id": "m-1",
                "t_utc": 1_700_000_065_500,
                "kind": "misfire",
                "note": "stumbled under throttle",
            },
            {
                "id": "m-2",
                "t_utc": 1_700_000_180_000,
                "kind": "rough_road",
                "note": None,
            },
        ],
    },
    "s2": {
        "ride_id": "s2",
        "start_utc_ms": 1_700_100_000_000,
        "end_utc_ms": 1_700_100_300_000,
        "marks": [],
    },
}


class FakeVehicleServer:
    """A routed httpx.MockTransport handler with recorded requests."""

    def __init__(
        self,
        sessions: list[dict[str, Any]] | None = None,
        *,
        supports_stats: bool = True,
        supports_rides: bool = True,
        supports_faults: bool = True,
        supports_marks: bool = True,
        refuse_unconfirmed: int | None = None,
        rides_error: tuple[int, str] | None = None,
    ) -> None:
        self.requests: list[httpx.Request] = []
        self.sessions = sessions if sessions is not None else SESSION_INDEX
        self.supports_stats = supports_stats
        self.supports_rides = supports_rides
        self.rides_error = rides_error
        self.supports_faults = supports_faults
        self.supports_marks = supports_marks
        self.refuse_unconfirmed = refuse_unconfirmed
        self.fault_entries = copy.deepcopy(FAULT_ENTRIES)
        self.summaries = copy.deepcopy(SUMMARY_BY_SESSION)
        self.marks_by_session = copy.deepcopy(MARKS_BY_SESSION)
        self.rides_payload = copy.deepcopy(RIDES_PAYLOAD)

    def _related(self, request: httpx.Request) -> httpx.Response:
        if not self.supports_faults:
            return httpx.Response(404, json={"detail": "Not Found"})
        q = request.url.params
        if q["id"] == "NOPE":
            return httpx.Response(404, json={"detail": "unknown node: fault 'NOPE'"})
        count = 60 if q["id"] == "BIG" else 2
        rows = [
            {
                "kind": "fault",
                "id": f"F-{i:03d}",
                "edge": "symptom_signal",
                "direction": "in",
                "depth": 1,
                "source": f"faults/catalog.yaml#F-{i:03d}",
                "status": "confirmed",
            }
            for i in range(count)
        ]
        return httpx.Response(
            200,
            json={
                "defs_version": "0.36.0",
                "node": {"kind": q["kind"], "id": q["id"]},
                "depth": int(q["depth"]),
                "total": count,
                "truncated": count > int(q["limit"]),
                "neighbours": rows[: int(q["limit"])] if count > 25 else rows,
                "data_only": 1,
            },
        )

    def handler(self, request: httpx.Request) -> httpx.Response:
        assert request.method == "GET", f"unexpected {request.method} {request.url}"
        self.requests.append(request)

        parts = [part for part in request.url.path.split("/") if part]
        if parts == ["sessions"]:
            return httpx.Response(200, json=self.sessions)
        if parts == ["rides"]:
            return self._rides()
        if len(parts) == 3 and parts[0] == "rides" and parts[2] == "marks":
            return self._ride_marks(parts[1])
        if parts and parts[0] in ("faults", "kg"):
            return self._faults(request, parts)

        if len(parts) == 3 and parts[0] == "sessions":
            session_id, leaf = parts[1], parts[2]
            if session_id in FAILURES:
                status = FAILURES[session_id]
                return httpx.Response(status, json={"detail": f"{DETAILS[status]}: {session_id}"})
            if leaf == "summary":
                summary = self.summaries.get(session_id)
                if summary is None:
                    if session_id not in SERIES_BY_SESSION:
                        return httpx.Response(
                            404, json={"detail": f"unknown session: {session_id}"}
                        )
                    return httpx.Response(404, json={"detail": "session has no ride summary"})
                return httpx.Response(200, json=summary)
            if session_id not in SERIES_BY_SESSION:
                return httpx.Response(404, json={"detail": f"unknown session: {session_id}"})
            if leaf == "report":
                return self._report(request, session_id)
            if leaf == "series":
                return self._series(request, session_id)
            if leaf == "stats":
                if not self.supports_stats:
                    return httpx.Response(404, json={"detail": "Not Found"})
                return self._stats(request, session_id)
        return httpx.Response(404, json={"detail": f"unknown path: {request.url.path}"})

    def _faults(self, request: httpx.Request, parts: list[str]) -> httpx.Response:
        if parts == ["kg", "related"]:
            return self._related(request)
        if not self.supports_faults:
            return httpx.Response(404, json={"detail": "Not Found"})
        if len(parts) == 1:
            subsystem = request.url.params.get("subsystem")
            if subsystem not in {None, "cooling", "brakes", "engine_mechanical"}:
                return httpx.Response(422, json={"detail": f"unknown subsystem: {subsystem}"})
            unconfirmed = request.url.params.get("include_unconfirmed") == "true"
            if unconfirmed and self.refuse_unconfirmed is not None:
                return httpx.Response(self.refuse_unconfirmed, json={"detail": "not allowed"})
            entries = [
                e
                for e in self.fault_entries
                if subsystem in {None, e["subsystem"]} and (unconfirmed or e["displayable"])
            ]
            return httpx.Response(
                200, json={"defs_version": "vtest", "vehicle": "cl250", "entries": entries}
            )
        if len(parts) == 2 and parts[1] == FAULT_ENTRY["id"]:
            return httpx.Response(
                200, json={"defs_version": "vtest", "vehicle": "cl250", "entry": FAULT_ENTRY}
            )
        return httpx.Response(404, json={"detail": f"unknown fault: {parts[-1]}"})

    def _rides(self) -> httpx.Response:
        if not self.supports_rides:
            return httpx.Response(404, json={"detail": "Not Found"})
        if self.rides_error is not None:
            status, detail = self.rides_error
            return httpx.Response(status, json={"detail": detail})
        return httpx.Response(200, json=self.rides_payload)

    def _ride_marks(self, ride_id: str) -> httpx.Response:
        if not self.supports_marks:
            return httpx.Response(404, json={"detail": "Not Found"})
        if ride_id in FAILURES:
            status = FAILURES[ride_id]
            return httpx.Response(status, json={"detail": f"{DETAILS[status]}: {ride_id}"})
        payload = self.marks_by_session.get(ride_id)
        if payload is None:
            return httpx.Response(404, json={"detail": f"unknown session: {ride_id}"})
        return httpx.Response(200, json=payload)

    def _report(self, request: httpx.Request, session_id: str) -> httpx.Response:
        if request.url.params.get("format") == "text":
            return httpx.Response(200, text=f"# Session {session_id}\n\nsynthetic report\n")
        return httpx.Response(
            200,
            json={
                "session_id": session_id,
                "summary": {"packet_count": 1200, "loss_percent": 0.0},
                "notes": ["synthetic test data"],
            },
        )

    def _stats(self, request: httpx.Request, session_id: str) -> httpx.Response:
        params = request.url.params
        available = SERIES_BY_SESSION[session_id]
        by_name = {entry["name"]: entry for entry in available}

        requested = params.get("signals")
        if requested is None:
            entries = available
        else:
            names = requested.split(",")
            unknown = [name for name in names if name not in by_name]
            if unknown:
                return httpx.Response(
                    404,
                    json={"detail": f"unknown or unavailable series: {', '.join(unknown)}"},
                )
            entries = [by_name[name] for name in names]

        series = []
        for entry in entries:
            summary = compute_stats({**entry, "downsampled": False})
            if entry.get("downsampled"):
                summary["count"] = entry.get("points_total", summary["count"])
            times = entry["t_ms"]
            series.append(
                {
                    "name": entry["name"],
                    "kind": entry["kind"],
                    "unit": entry["unit"],
                    "count": summary["count"],
                    "mean": summary["mean"],
                    "std": summary["std"],
                    "min": summary["min"],
                    "max": summary["max"],
                    "p05": summary["p05"],
                    "p50": summary["p50"],
                    "p95": summary["p95"],
                    "t_first_ms": min(times) if times else None,
                    "t_last_ms": max(times) if times else None,
                }
            )
        return httpx.Response(
            200,
            json={
                "session_id": session_id,
                "t0_device_ms": 0,
                "start_ms": params.get("start_ms"),
                "end_ms": params.get("end_ms"),
                "series": series,
            },
        )

    def _series(self, request: httpx.Request, session_id: str) -> httpx.Response:
        params = request.url.params
        max_points = int(params.get("max_points", "2000"))
        available = SERIES_BY_SESSION[session_id]
        by_name = {entry["name"]: entry for entry in available}

        requested = params.get("signals")
        if requested is None:
            entries = available
        else:
            names = requested.split(",")
            unknown = [name for name in names if name not in by_name]
            if unknown:
                return httpx.Response(
                    422,
                    json={"detail": f"unknown or unavailable series: {', '.join(unknown)}"},
                )
            entries = [by_name[name] for name in names]

        return httpx.Response(
            200,
            json={
                "session_id": session_id,
                "t0_device_ms": 0,
                "max_points": max_points,
                "series": entries,
            },
        )
