"""Traceability requirement tests for REQ-MCP-RAG-001 (offline RAG, bounded citations)."""

from __future__ import annotations

import json
import socket
from pathlib import Path
from typing import Any

import pytest

from tests.knowledge_support import built_index
from tests.support import FakeVehicleServer
from vehicle_mcp.knowledge.search import MAX_SNIPPET_CHARS, KnowledgeSearch
from vehicle_mcp.knowledge.settings import RetrievalSettings
from vehicle_mcp.knowledge.store import Chunk
from vehicle_mcp.tools import VehicleTools


def test_req_mcp_rag_001_search_with_fake_embedder_makes_no_network_call_and_bounds_snippets(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """REQ-MCP-RAG-001: with the fake embedder, search and fusion open no socket or host lookup.

    This proves the retrieval path (FTS + vector fusion + citation shaping) is network free; it
    does not prove that a real embedding model loads offline.
    """
    long_text = "coolant fan traffic " + "word " * 200 + "needle " + "tail " * 100
    assert len(long_text) > MAX_SNIPPET_CHARS
    long_chunk = Chunk("manual:long", "Long manual", long_text, license="user-local", kind="manual")
    db, fake = built_index(tmp_path, extra_chunks=[long_chunk])
    tools = VehicleTools(
        FakeVehicleServer(),  # type: ignore[arg-type]
        knowledge=KnowledgeSearch(db, embedder_factory=lambda: fake),
    )

    def _forbid_network(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("REQ-MCP-RAG-001 violation: runtime network call attempted")

    monkeypatch.setattr(socket.socket, "connect", _forbid_network)
    monkeypatch.setattr(socket, "getaddrinfo", _forbid_network)

    result = tools.search_knowledge(query="coolant fan traffic needle", locale="en", k=10)
    assert result["available"] is True
    assert result["kind"] == "knowledge_search"
    hits = result["hits"]
    assert 1 <= len(hits) <= 10
    long_hits = [h for h in hits if h.get("license") == "user-local"]
    assert long_hits, "the chunk longer than the snippet bound must be among the hits"
    for hit in hits:
        snippet = hit["snippet"]
        text = snippet["untrusted_text"] if isinstance(snippet, dict) else snippet
        assert len(text) <= MAX_SNIPPET_CHARS


def test_req_mcp_rag_001_english_query_tool_path_keeps_unconfirmed_hits_data_only(
    tmp_path: Path,
) -> None:
    """REQ-MCP-RAG-001 + D-127: an English tool query never leaks unconfirmed wording."""
    db, fake = built_index(tmp_path)
    tools = VehicleTools(
        FakeVehicleServer(),  # type: ignore[arg-type]
        knowledge=KnowledgeSearch(
            db,
            embedder_factory=lambda: fake,
            retrieval=RetrievalSettings(data_only_weight=1.0),  # keep the hit in a tiny index
        ),
    )
    result = tools.search_knowledge(query="battery keeps going flat", locale="en", k=5)
    assert result["available"] is True
    assert "SECRET-WORDING" not in json.dumps(result)
    assert "CHG-009" not in json.dumps(result)
    data_only_hits = [h for h in result["hits"] if h.get("kind") == "data_only"]
    assert data_only_hits
    for hit in data_only_hits:
        assert "fault_id" not in hit
