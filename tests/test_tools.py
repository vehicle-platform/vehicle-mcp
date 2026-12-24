from __future__ import annotations

import copy
import json
from typing import Any

import httpx
import pytest
from mcp.server.mcpserver.exceptions import ToolError

from tests.support import (
    ENGINE_SPEED,
    RIDE_SESSIONS,
    TOKEN,
    FakeVehicleServer,
)
from vehicle_mcp.client import VehicleServerClient
from vehicle_mcp.config import Settings
from vehicle_mcp.tools import VehicleTools, is_position_name
from vehicle_mcp.untrusted import FENCE_CLOSE, FENCE_OPEN


def test_list_sessions_returns_index_metadata(tools: VehicleTools) -> None:
    result = tools.list_sessions()
    assert [session["session_id"] for session in result["sessions"]] == ["s1", "s2"]
    assert result["sessions"][0]["packet_count"] == 1200
    assert result["sessions"][0]["defs_version"] == "0.19.1"


def test_list_series_returns_names_without_samples(
    tools: VehicleTools, fake_server: FakeVehicleServer
) -> None:
    result = tools.list_series("s1")
    assert [entry["name"] for entry in result["series"]] == [
        "did.ENGINE_SPEED",
        "derived.LEAN_ANGLE",
        "did.HAND",
    ]
    for entry in result["series"]:
        assert set(entry) == {"name", "kind", "unit", "points_total"}
    assert fake_server.requests[0].url.params["max_points"] == "10"


def test_list_series_drops_position_looking_names(tools: VehicleTools) -> None:
    result = tools.list_series("s1")
    assert result["dropped_position_series"] == ["sensor.gps_latitude"]
    assert "D-076" in result["note"]
    assert "sensor.gps_latitude" not in [entry["name"] for entry in result["series"]]


def test_list_series_has_no_position_note_when_nothing_was_dropped(tools: VehicleTools) -> None:
    result = tools.list_series("clean")
    assert "dropped_position_series" not in result
    assert "note" not in result


def test_get_session_report_json_passthrough(tools: VehicleTools) -> None:
    result = tools.get_session_report("s1")
    assert isinstance(result, dict)
    assert result["session_id"] == "s1"
    assert result["summary"]["packet_count"] == 1200


def test_get_session_report_text(tools: VehicleTools, fake_server: FakeVehicleServer) -> None:
    result = tools.get_session_report("s1", format="text")
    assert result.startswith(FENCE_OPEN + "\n# Session s1")
    assert result.endswith(FENCE_CLOSE)
    assert fake_server.requests[0].url.params["format"] == "text"


def test_get_ride_summary_returns_stored_scalars_and_binned_cells(
    tools: VehicleTools,
) -> None:
    result = tools.get_ride_summary("s1")
    assert result["session_id"] == "s1"
    assert result["ride_definition"] == "session"
    by_name = {entry["name"]: entry for entry in result["signals"]}
    assert by_name["ride_distance"]["value"] == 12.3
    assert by_name["ride_distance"]["flag"] is None
    assert by_name["ride_fuel_used"] == {
        "name": "ride_fuel_used",
        "status": "missing_inputs",
        "missing": ["did.ENGINE_FUEL_RATE"],
    }
    binned = by_name["ride_coolant_time_at_temp"]
    assert binned["kind"] == "binned"
    assert binned["axes"][0]["edges"] == [[40.0, 60.0], [60.0, 80.0]]
    assert binned["cells"][0] == {"index": 0, "axes": [0], "value": 1.0, "flag": None}
    assert binned["cells"][1] == {"index": 1, "axes": [1], "value": None, "flag": None}
    assert "warnings" not in result


def test_get_ride_summary_warns_about_a_defs_mismatch(
    tools: VehicleTools, fake_server: FakeVehicleServer
) -> None:
    entry = fake_server.summaries["s1"]["signals"][3]
    entry["defs_mismatch"] = True
    result = tools.get_ride_summary("s1")
    binned = next(e for e in result["signals"] if e["name"] == "ride_coolant_time_at_temp")
    assert binned["defs_mismatch"] is True
    assert any("stored bin edges" in warning for warning in result["warnings"])


def test_get_ride_summary_without_a_stored_summary_is_explanatory(
    tools: VehicleTools,
) -> None:
    with pytest.raises(ToolError, match="no ride summary"):
        tools.get_ride_summary("clean")


def test_get_ride_summary_unknown_session_is_explanatory(tools: VehicleTools) -> None:
    with pytest.raises(ToolError, match="unknown session"):
        tools.get_ride_summary("nope")


def test_get_ride_summary_drops_position_looking_names(
    tools: VehicleTools, fake_server: FakeVehicleServer
) -> None:
    fake_server.summaries["position"] = {
        "session_id": "position",
        "ride_definition": "session",
        "defs_version": "vtest",
        "signals": [
            {
                "name": "sensor.gps_latitude",
                "status": "computed",
                "kind": "scalar",
                "unit": "deg",
                "value": 41.0,
            },
            {
                "name": "ride_distance",
                "status": "computed",
                "kind": "scalar",
                "unit": "km",
                "value": 1.0,
            },
        ],
    }
    result = tools.get_ride_summary("position")
    assert [entry["name"] for entry in result["signals"]] == ["ride_distance"]
    assert result["dropped_position_names"] == ["sensor.gps_latitude"]
    assert "D-076" in result["note"]


def test_get_timeseries_slice_passes_window_and_caps_points(
    tools: VehicleTools, fake_server: FakeVehicleServer
) -> None:
    result = tools.get_timeseries_slice(
        "s1", ["did.ENGINE_SPEED"], start_ms=100, end_ms=300, max_points=5000
    )
    assert result["series"][0]["v"] == ENGINE_SPEED["v"]
    params = fake_server.requests[-1].url.params
    assert params["signals"] == "did.ENGINE_SPEED"
    assert params["max_points"] == "2000"
    assert params["from_ms"] == "100"
    assert params["to_ms"] == "300"


def test_get_timeseries_slice_keeps_smaller_cap(
    tools: VehicleTools, fake_server: FakeVehicleServer
) -> None:
    tools.get_timeseries_slice("s1", ["did.ENGINE_SPEED"], max_points=250)
    assert fake_server.requests[-1].url.params["max_points"] == "250"


def test_get_timeseries_slice_deduplicates_signals(
    tools: VehicleTools, fake_server: FakeVehicleServer
) -> None:
    tools.get_timeseries_slice("s1", ["did.ENGINE_SPEED", "did.ENGINE_SPEED"])
    assert fake_server.requests[-1].url.params["signals"] == "did.ENGINE_SPEED"


def test_get_timeseries_slice_multiple_signals(tools: VehicleTools) -> None:
    result = tools.get_timeseries_slice("s1", ["did.ENGINE_SPEED", "derived.LEAN_ANGLE"])
    assert [entry["name"] for entry in result["series"]] == [
        "did.ENGINE_SPEED",
        "derived.LEAN_ANGLE",
    ]


def test_get_timeseries_slice_requires_signals(
    tools: VehicleTools, fake_server: FakeVehicleServer
) -> None:
    with pytest.raises(ToolError, match="at least one"):
        tools.get_timeseries_slice("s1", [])
    assert fake_server.requests == []


def test_get_timeseries_slice_rejects_small_max_points(
    tools: VehicleTools, fake_server: FakeVehicleServer
) -> None:
    with pytest.raises(ToolError, match="at least 10"):
        tools.get_timeseries_slice("s1", ["did.ENGINE_SPEED"], max_points=5)
    assert fake_server.requests == []


def test_get_timeseries_slice_rejects_reversed_window(
    tools: VehicleTools, fake_server: FakeVehicleServer
) -> None:
    with pytest.raises(ToolError, match="start_ms"):
        tools.get_timeseries_slice("s1", ["did.ENGINE_SPEED"], start_ms=300, end_ms=100)
    assert fake_server.requests == []


def test_get_timeseries_slice_rejects_unknown_signal(
    tools: VehicleTools, fake_server: FakeVehicleServer
) -> None:
    with pytest.raises(ToolError, match="unknown series"):
        tools.get_timeseries_slice("s1", ["did.NOPE"])
    assert len(fake_server.requests) == 1


def test_get_timeseries_slice_rejects_position_signal(
    tools: VehicleTools, fake_server: FakeVehicleServer
) -> None:
    with pytest.raises(ToolError, match="D-076"):
        tools.get_timeseries_slice("s1", ["sensor.gps_latitude"])
    assert len(fake_server.requests) == 1


def _values(block: dict[str, Any]) -> dict[str, Any]:
    """Name -> value of a result's labelled quantities."""
    return {q["name"]: q["value"] for q in block["values"]}


def test_compute_signal_stats_hand_computed(tools: VehicleTools) -> None:
    stats = tools.compute_signal_stats("s1", "did.HAND")
    values = _values(stats)
    assert stats["samples"]["value"] == 8
    assert values["hand_min"] == 2
    assert values["hand_max"] == 9
    assert values["hand_mean"] == pytest.approx(5.0)
    assert values["hand_std"] == pytest.approx(2.0)
    assert values["hand_p05"] == pytest.approx(2.7)
    assert values["hand_p50"] == pytest.approx(4.5)
    assert values["hand_p95"] == pytest.approx(8.3)
    assert stats["duration"]["value"] == pytest.approx(0.7)
    assert stats["duration"]["unit"] == "s"
    assert stats["unit"] == "count"
    assert "approximate_reason" not in stats


def test_every_stats_number_is_labelled_with_name_and_unit(tools: VehicleTools) -> None:
    stats = tools.compute_signal_stats("s1", "did.ENGINE_SPEED")
    quantities = [*stats["values"], stats["samples"], stats["duration"]]
    for q in quantities:
        assert list(q) == ["name", "unit", "value", "label"]
        assert q["name"] and q["label"] and q["unit"]
    mean = next(q for q in stats["values"] if q["name"] == "engine_speed_mean")
    assert mean == {
        "name": "engine_speed_mean",
        "unit": "rpm",
        "value": 3000,
        "label": "engine speed average",
    }


def test_stats_are_rounded_at_the_source(tools: VehicleTools) -> None:
    values = _values(tools.compute_signal_stats("s1", "derived.LEAN_ANGLE"))
    assert values["lean_angle_std"] == 7.48  # 7.483314... rounded to 2 decimals


def test_compute_signal_stats_requests_exact_stats_route(
    tools: VehicleTools, fake_server: FakeVehicleServer
) -> None:
    tools.compute_signal_stats("s1", "did.ENGINE_SPEED", start_ms=100, end_ms=300)
    request = fake_server.requests[-1]
    assert request.url.path == "/sessions/s1/stats"
    params = request.url.params
    assert params["signals"] == "did.ENGINE_SPEED"
    assert params["start_ms"] == "100"
    assert params["end_ms"] == "300"
    assert "max_points" not in params


def test_compute_signal_stats_uses_exact_stats_without_approximation(tools: VehicleTools) -> None:
    stats = tools.compute_signal_stats("down", "did.DOWNSAMPLED")
    values = _values(stats)
    assert stats["samples"]["value"] == 10_000
    assert values["downsampled_min"] == 1
    assert values["downsampled_max"] == 9
    assert values["downsampled_mean"] == pytest.approx(5.0)
    assert values["downsampled_std"] == pytest.approx(4.0)
    assert values["downsampled_p05"] == pytest.approx(1.4)
    assert values["downsampled_p50"] == pytest.approx(5.0)
    assert values["downsampled_p95"] == pytest.approx(8.6)
    assert stats["duration"]["value"] == 1
    assert "approximate_reason" not in stats


def test_compute_signal_stats_falls_back_for_old_server(old_tools: VehicleTools) -> None:
    stats = old_tools.compute_signal_stats("down", "did.DOWNSAMPLED")
    values = _values(stats)
    assert stats["samples"]["value"] == 10_000
    assert values == {"downsampled_min": 1, "downsampled_max": 9}
    assert "downsampled" in stats["approximate_reason"]


def test_compute_signal_stats_empty_series(tools: VehicleTools) -> None:
    stats = tools.compute_signal_stats("empty", "did.EMPTY")
    assert stats["samples"]["value"] == 0
    assert stats["values"] == []
    assert stats["duration"]["value"] == 0


def test_compute_signal_stats_rejects_position(tools: VehicleTools) -> None:
    with pytest.raises(ToolError, match="D-076"):
        tools.compute_signal_stats("s1", "sensor.gps_latitude")


def test_compare_sessions_reports_b_minus_a_deltas(tools: VehicleTools) -> None:
    result = tools.compare_sessions("s1", "s2", "did.ENGINE_SPEED")
    assert result["session_a"]["session_id"] == "s1"
    assert result["session_b"]["session_id"] == "s2"
    delta = _values({"values": result["delta_b_minus_a"]})
    assert delta == {
        "engine_speed_min_delta": 500,
        "engine_speed_mean_delta": 500,
        "engine_speed_max_delta": 500,
        "engine_speed_p50_delta": 500,
    }
    assert _values(result["session_a"])["engine_speed_mean_a"] == 3000
    assert _values(result["session_b"])["engine_speed_mean_b"] == 3500
    assert all(q["unit"] == "rpm" for q in result["delta_b_minus_a"])


def test_compare_sessions_uses_exact_stats(tools: VehicleTools) -> None:
    result = tools.compare_sessions("down", "down", "did.DOWNSAMPLED")
    delta = _values({"values": result["delta_b_minus_a"]})
    assert delta["downsampled_min_delta"] == 0
    assert delta["downsampled_mean_delta"] == pytest.approx(0.0)
    assert _values(result["session_a"])["downsampled_mean_a"] == pytest.approx(5.0)


def test_compare_sessions_falls_back_for_old_server(old_tools: VehicleTools) -> None:
    result = old_tools.compare_sessions("down", "down", "did.DOWNSAMPLED")
    delta = _values({"values": result["delta_b_minus_a"]})
    assert delta == {"downsampled_min_delta": 0, "downsampled_max_delta": 0}
    assert "downsampled_mean_a" not in _values(result["session_a"])


def test_compare_sessions_rejects_unit_mismatch(tools: VehicleTools) -> None:
    with pytest.raises(ToolError, match="units differ"):
        tools.compare_sessions("s1", "rad", "derived.LEAN_ANGLE")


def test_compare_sessions_rejects_unknown_signal_in_second_session(tools: VehicleTools) -> None:
    with pytest.raises(ToolError, match="unknown series"):
        tools.compare_sessions("s1", "s2", "did.HAND")


def test_query_ride_history_filters_inclusive_range_and_sorts(ride_tools: VehicleTools) -> None:
    result = ride_tools.query_ride_history("2026-10-01", "2026-10-02")
    assert [session["session_id"] for session in result["sessions"]] == [
        "ride-early",
        "ride-middle",
        "ride-failed",
    ]
    assert result["count"] == 3
    assert result["total_packet_count"] == 700
    assert result["mean_loss_percent"] == pytest.approx((0.1 + 0.2 + 0.4) / 3)
    assert result["status_histogram"] == {"fail": 1, "ok": 2}
    assert result["start_utc"] == "2026-10-01T00:00:00+00:00"
    assert result["end_utc"] == "2026-10-02T23:59:59.999999+00:00"


def test_query_ride_history_date_only_bounds_cover_the_whole_day(
    ride_tools: VehicleTools,
) -> None:
    result = ride_tools.query_ride_history("2026-10-01", "2026-10-01")
    assert [session["session_id"] for session in result["sessions"]] == [
        "ride-early",
        "ride-middle",
    ]


def test_query_ride_history_timestamp_bounds_are_exact(ride_tools: VehicleTools) -> None:
    result = ride_tools.query_ride_history("2026-10-01T10:00:00Z", "2026-10-02T11:59:59Z")
    assert [session["session_id"] for session in result["sessions"]] == ["ride-middle"]


def test_query_ride_history_takes_a_bound_without_offset_as_utc(ride_tools: VehicleTools) -> None:
    result = ride_tools.query_ride_history("2026-10-01T20:00:00", "2026-10-01T20:00:00")
    assert [session["session_id"] for session in result["sessions"]] == ["ride-middle"]
    assert result["start_utc"] == "2026-10-01T20:00:00+00:00"


def test_query_ride_history_reports_undated_sessions(ride_tools: VehicleTools) -> None:
    result = ride_tools.query_ride_history("2026-10-01", "2026-10-03")
    assert [session["session_id"] for session in result["undated"]] == [
        "ride-undated",
        "ride-bad-date",
    ]
    assert all(
        session["session_id"] not in {"ride-undated", "ride-bad-date"}
        for session in result["sessions"]
    )


def test_query_ride_history_empty_range(ride_tools: VehicleTools) -> None:
    result = ride_tools.query_ride_history("2025-01-01", "2025-01-02")
    assert result["sessions"] == []
    assert result["count"] == 0
    assert result["total_packet_count"] == 0
    assert result["mean_loss_percent"] is None
    assert result["status_histogram"] == {}


def test_query_ride_history_rejects_reversed_range(
    ride_tools: VehicleTools, fake_server: FakeVehicleServer
) -> None:
    with pytest.raises(ToolError, match="start_date"):
        ride_tools.query_ride_history("2026-10-03", "2026-10-01")
    assert fake_server.requests == []


def test_query_ride_history_rejects_invalid_date(
    ride_tools: VehicleTools, fake_server: FakeVehicleServer
) -> None:
    with pytest.raises(ToolError, match="ISO 8601"):
        ride_tools.query_ride_history("yesterday", "2026-10-01")
    assert fake_server.requests == []


@pytest.mark.parametrize("bound", ["0001-01-01T00:00:00+05:00", "9999-12-31T23:59:59-05:00"])
def test_query_ride_history_rejects_a_date_out_of_range(
    ride_tools: VehicleTools, bound: str
) -> None:
    with pytest.raises(ToolError, match="ISO 8601"):
        ride_tools.query_ride_history(bound, bound)


def test_query_ride_history_asks_the_server_for_the_range_it_uses(
    ride_tools: VehicleTools, fake_server: FakeVehicleServer
) -> None:
    # vehicle-server reads only YYYY-MM-DD as a whole day, this tool every ISO date.
    result = ride_tools.query_ride_history("20261001", "20261002")
    request = next(r for r in fake_server.requests if r.url.path == "/rides")
    assert request.url.params["from"] == result["start_utc"] == "2026-10-01T00:00:00+00:00"
    assert request.url.params["to"] == result["end_utc"] == "2026-10-02T23:59:59.999999+00:00"


def test_query_ride_history_joins_ride_scalars_and_skipped_sessions(
    ride_tools: VehicleTools,
) -> None:
    result = ride_tools.query_ride_history("2026-10-01", "2026-10-02")
    by_id = {session["session_id"]: session for session in result["sessions"]}
    early = by_id["ride-early"]
    assert early["ride"]["values"] == {"ride_distance": 12.3, "ride_time": 90.0}
    assert early["ride"]["flags"] == {"ride_distance": None, "ride_time": None}
    assert early["ride"]["columns"] == [
        {"name": "ride_distance", "unit": "km"},
        {"name": "ride_time", "unit": "s"},
    ]
    middle = by_id["ride-middle"]
    assert middle["ride"]["flags"]["ride_time"] == "missing_inputs"
    failed = by_id["ride-failed"]
    assert failed["ride"] is None
    assert "no stored ride summary" in failed["ride_reason"]
    assert result["skipped"] == 1


def test_query_ride_history_hides_position_looking_ride_names(
    ride_tools: VehicleTools, fake_server: FakeVehicleServer
) -> None:
    fake_server.rides_payload["columns"].append({"name": "sensor.gps_longitude", "unit": "deg"})
    for row in fake_server.rides_payload["rows"]:
        row["values"]["sensor.gps_longitude"] = 29.0
        row["flags"]["sensor.gps_longitude"] = None
    result = ride_tools.query_ride_history("2026-10-01", "2026-10-02")
    assert result["dropped_position_names"] == ["sensor.gps_longitude"]
    assert "GPS position" in result["note"]
    for session in result["sessions"]:
        ride = session.get("ride")
        if ride is None:
            continue
        assert [column["name"] for column in ride["columns"]] == [
            "ride_distance",
            "ride_time",
        ]
        assert "sensor.gps_longitude" not in ride["values"]
        assert "sensor.gps_longitude" not in ride["flags"]


def test_query_ride_history_hides_a_position_key_without_a_column(
    ride_tools: VehicleTools, fake_server: FakeVehicleServer
) -> None:
    for row in fake_server.rides_payload["rows"]:
        row["flags"]["sensor.gps_latitude"] = "computed"
    result = ride_tools.query_ride_history("2026-10-01", "2026-10-02")
    assert result["dropped_position_names"] == ["sensor.gps_latitude"]
    assert all(
        "sensor.gps_latitude" not in session["ride"]["flags"]
        for session in result["sessions"]
        if session["ride"] is not None
    )


def test_query_ride_history_keeps_undated_sessions_without_ride(
    ride_tools: VehicleTools,
) -> None:
    result = ride_tools.query_ride_history("2026-10-01", "2026-10-03")
    assert [session["session_id"] for session in result["undated"]] == [
        "ride-undated",
        "ride-bad-date",
    ]
    assert all("ride" not in session for session in result["undated"])
    assert all("ride" in session for session in result["sessions"])
    assert "created_utc" in result["undated_ride_reason"]


def test_query_ride_history_keeps_sessions_when_rides_route_is_missing() -> None:
    fake = FakeVehicleServer(sessions=copy.deepcopy(RIDE_SESSIONS), supports_rides=False)
    client = VehicleServerClient(
        Settings(server_url="http://server.test", api_token=TOKEN),
        transport=httpx.MockTransport(fake.handler),
    )
    try:
        result = VehicleTools(client).query_ride_history("2026-10-01", "2026-10-02")
    finally:
        client.close()
    assert result["ride_scalars"] == "unavailable"
    assert "ride scalars route" in result["ride_scalars_reason"]
    assert [session["session_id"] for session in result["sessions"]] == [
        "ride-early",
        "ride-middle",
        "ride-failed",
    ]
    assert all("ride" not in session for session in result["sessions"])


def test_query_ride_history_keeps_sessions_when_rides_errors() -> None:
    fake = FakeVehicleServer(
        sessions=copy.deepcopy(RIDE_SESSIONS),
        rides_error=(503, "ride store unavailable"),
    )
    client = VehicleServerClient(
        Settings(server_url="http://server.test", api_token=TOKEN),
        transport=httpx.MockTransport(fake.handler),
    )
    try:
        result = VehicleTools(client).query_ride_history("2026-10-01", "2026-10-02")
    finally:
        client.close()
    assert result["ride_scalars"] == "unavailable"
    assert "ride store unavailable" in result["ride_scalars_reason"]
    assert result["count"] == 3


@pytest.mark.parametrize(
    ("start", "end", "start_utc", "end_utc"),
    [
        (
            "2026-10-01",
            "2026-10-02",
            "2026-10-01T00:00:00+00:00",
            "2026-10-02T23:59:59.999999+00:00",
        ),
        (
            "2026-10-01T20:00:00",
            "2026-10-01T20:00:00",
            "2026-10-01T20:00:00+00:00",
            "2026-10-01T20:00:00+00:00",
        ),
        (
            "2026-10-01T22:00:00+02:00",
            "2026-10-01T22:00:00+02:00",
            "2026-10-01T20:00:00+00:00",
            "2026-10-01T20:00:00+00:00",
        ),
    ],
)
def test_query_ride_history_bounds_are_utc_like_vehicle_server(
    ride_tools: VehicleTools, start: str, end: str, start_utc: str, end_utc: str
) -> None:
    result = ride_tools.query_ride_history(start, end)
    assert result["start_utc"] == start_utc
    assert result["end_utc"] == end_utc


@pytest.mark.parametrize(
    ("session_id", "status"),
    [
        ("missing", "404"),
        ("bad-request", "422"),
        ("unavailable", "503"),
        ("unauthorized", "401"),
        ("forbidden", "403"),
    ],
)
def test_http_status_errors_are_explanatory(
    tools: VehicleTools, session_id: str, status: str
) -> None:
    with pytest.raises(ToolError) as excinfo:
        tools.list_series(session_id)
    message = str(excinfo.value)
    assert status in message
    assert TOKEN not in message
    assert "Traceback" not in message


def test_report_404_is_explanatory(tools: VehicleTools) -> None:
    with pytest.raises(ToolError, match="404"):
        tools.get_session_report("missing")


def test_connection_error_is_explanatory() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("boom", request=request)

    client = VehicleServerClient(
        Settings(server_url="http://server.test", api_token=TOKEN),
        transport=httpx.MockTransport(handler),
    )
    try:
        with pytest.raises(ToolError) as excinfo:
            VehicleTools(client).list_sessions()
    finally:
        client.close()

    message = str(excinfo.value)
    assert "cannot reach vehicle-server" in message
    assert "http://server.test" in message
    assert TOKEN not in message


def test_every_request_is_an_authenticated_get(
    tools: VehicleTools, fake_server: FakeVehicleServer
) -> None:
    tools.list_sessions()
    tools.get_session_report("s1")
    tools.list_series("s1")
    tools.get_timeseries_slice("s1", ["did.ENGINE_SPEED"])
    tools.compute_signal_stats("s1", "did.ENGINE_SPEED")
    tools.compare_sessions("s1", "s2", "did.ENGINE_SPEED")
    tools.query_ride_history("2026-10-01", "2026-10-02")
    tools.get_ride_summary("s1")

    assert fake_server.requests
    for request in fake_server.requests:
        assert request.method == "GET"
        assert request.headers["Authorization"] == f"Bearer {TOKEN}"
        assert TOKEN not in str(request.url)


def test_tool_results_never_contain_the_token(tools: VehicleTools) -> None:
    results = [
        tools.list_sessions(),
        tools.get_session_report("s1"),
        tools.get_session_report("s1", format="text"),
        tools.list_series("s1"),
        tools.get_timeseries_slice("s1", ["did.ENGINE_SPEED"]),
        tools.compute_signal_stats("s1", "did.ENGINE_SPEED"),
        tools.compare_sessions("s1", "s2", "did.ENGINE_SPEED"),
        tools.query_ride_history("2026-10-01", "2026-10-02"),
        tools.get_ride_summary("s1"),
    ]
    assert TOKEN not in json.dumps(results, default=str)


@pytest.mark.parametrize(
    "name",
    [
        "sensor.gps_latitude",
        "did.LAT",
        "derived.longitude",
        "vehicle.height",
        "gpsLatitude",
        "GPSLongitude",
        "did.ALTITUDE",
        "sensor.alt",
        "sensor.gps_height",
    ],
)
def test_is_position_name_matches_position_components(name: str) -> None:
    assert is_position_name(name)


@pytest.mark.parametrize(
    "name",
    [
        "did.ENGINE_SPEED",
        "derived.LEAN_ANGLE",
        "sensor.related",
        "did.PLATE",
        "sensor.velocity",
        "did.ALTIMETER_OK",
        "derived.altitude_change",
        "derived.road_grade",
    ],
)
def test_is_position_name_ignores_other_names(name: str) -> None:
    assert not is_position_name(name)


def test_error_detail_that_echoes_the_token_is_scrubbed() -> None:
    def echo(request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, json={"detail": request.headers["Authorization"]})

    client = VehicleServerClient(
        Settings(server_url="http://vehicle-server.test", api_token=TOKEN),
        transport=httpx.MockTransport(echo),
    )
    with pytest.raises(ToolError) as excinfo:
        VehicleTools(client).list_sessions()
    assert TOKEN not in str(excinfo.value)
    assert "***" in str(excinfo.value)
