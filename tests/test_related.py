"""get_related (T61): knowledge-graph neighbours over vehicle-server /kg/related."""

from __future__ import annotations

import httpx
import pytest
from mcp.server.mcpserver.exceptions import ToolError

from tests.support import TOKEN, FakeVehicleServer
from vehicle_mcp.client import VehicleServerClient
from vehicle_mcp.config import Settings
from vehicle_mcp.specs import DESCRIPTIONS
from vehicle_mcp.tools import MAX_RELATED, VehicleTools


def _tools(server: FakeVehicleServer) -> VehicleTools:
    client = VehicleServerClient(
        Settings(server_url="http://server.test", api_token=TOKEN),
        transport=httpx.MockTransport(server.handler),
    )
    return VehicleTools(client)


def test_neighbours_carry_edge_and_source() -> None:
    server = FakeVehicleServer()
    out = _tools(server).get_related("signal", "did.COOLANT_TEMP", depth=2)
    assert out["available"] and out["count"] == 2 and out["data_only"] == 1
    assert all(n["edge"] and n["source"].endswith(n["id"]) for n in out["neighbours"])
    sent = server.requests[-1].url.params
    assert (sent["kind"], sent["depth"], sent["limit"]) == ("signal", "2", str(MAX_RELATED))


def test_depth_is_clamped_and_results_capped() -> None:
    server = FakeVehicleServer()
    out = _tools(server).get_related("signal", "BIG", depth=9)
    assert server.requests[-1].url.params["depth"] == "2"
    assert out["count"] == MAX_RELATED and out["truncated"]


def test_bad_arguments_and_unknown_node() -> None:
    tools = _tools(FakeVehicleServer())
    with pytest.raises(ToolError):
        tools.get_related("nonsense", "x")
    with pytest.raises(ToolError):
        tools.get_related("signal", " ")
    out = tools.get_related("fault", "NOPE")
    assert out["available"] is False and "NOPE" in out["reason"]


def test_older_server_is_unavailable_not_an_error() -> None:
    out = _tools(FakeVehicleServer(supports_faults=False)).get_related("signal", "a")
    assert out["available"] is False and "older server" in out["reason"]


def test_spec_is_registered() -> None:
    assert len(DESCRIPTIONS["get_related"]) <= 160
