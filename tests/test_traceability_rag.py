"""Traceability requirement tests for REQ-MCP-RAG-001 (offline RAG, bounded citations)."""

from __future__ import annotations

import socket
import urllib.request
from pathlib import Path
from typing import Any

import httpx
import pytest

from tests.knowledge_support import FakeEmbedder, catalog_payload, write_docs
from tests.support import FakeVehicleServer
from vehicle_mcp.knowledge.search import MAX_SNIPPET_CHARS, KnowledgeSearch
from vehicle_mcp.knowledge.settings import RetrievalSettings
from vehicle_mcp.knowledge.sources import catalog_chunks, docs_chunks
from vehicle_mcp.knowledge.store import create_index
from vehicle_mcp.tools import VehicleTools


def _build_local_index(tmp_path: Path) -> tuple[Path, FakeEmbedder]:
    db = tmp_path / "rag.sqlite"
    fake = FakeEmbedder()
    index = create_index(db, dim=fake.dim, model_id=fake.model_id)
    chunks = [
        *catalog_chunks(catalog_payload()),
        *docs_chunks(write_docs(tmp_path / "docs")),
    ]
    index.add_chunks(chunks, fake.embed_passages([c.text for c in chunks]))
    index.close()
    return db, fake


def test_req_mcp_rag_001_offline_no_network_and_bounded_citations(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """REQ-MCP-RAG-001: hybrid search runs strictly offline with bounded snippet citations."""
    db, fake = _build_local_index(tmp_path)
    searcher = KnowledgeSearch(db, embedder_factory=lambda: fake)
    tools = VehicleTools(FakeVehicleServer(), knowledge=searcher)

    def _forbid_network(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("REQ-MCP-RAG-001 violation: runtime network call attempted")

    monkeypatch.setattr(socket, "create_connection", _forbid_network)
    monkeypatch.setattr(urllib.request, "urlopen", _forbid_network)
    monkeypatch.setattr(httpx, "get", _forbid_network)
    monkeypatch.setattr(httpx, "post", _forbid_network)
    monkeypatch.setattr(httpx.Client, "send", _forbid_network)

    result = tools.search_knowledge(query="why does coolant rise in traffic", locale="en", k=10)
    assert result["available"] is True
    assert result["kind"] == "knowledge_search"
    hits = result["hits"]
    assert 1 <= len(hits) <= 10
    for hit in hits:
        assert isinstance(hit.get("citation"), dict)
        assert hit["citation"].get("source")
        assert len(str(hit.get("snippet", ""))) <= MAX_SNIPPET_CHARS + 3


def test_req_mcp_rag_001_unconfirmed_hits_stay_data_only(tmp_path: Path) -> None:
    """REQ-MCP-RAG-001 + D-127 addendum: unconfirmed entries never leak wording in RAG hits."""
    db, fake = _build_local_index(tmp_path)
    tools = VehicleTools(
        FakeVehicleServer(),
        knowledge=KnowledgeSearch(
            db,
            embedder_factory=lambda: fake,
            retrieval=RetrievalSettings(
                data_only_weight=1.0
            ),  # keep the hit visible in a tiny index
        ),
    )
    result = tools.search_knowledge(query="battery keeps going flat", locale="en", k=5)
    assert result["available"] is True
    serialized = str(result)
    assert "SECRET-WORDING" not in serialized
    assert "CHG-009" not in serialized
    data_only_hits = [h for h in result["hits"] if h.get("kind") == "data_only"]
    assert data_only_hits
    for hit in data_only_hits:
        assert "advise_stop" not in hit
        assert "severity" not in hit
        assert "root_cause" not in hit
