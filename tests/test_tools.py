"""Agent tools: exactly six read-only tools, clamped limits, honest errors."""

from __future__ import annotations

from json import loads

import pytest

# The tools are LangChain objects, so the optional 'agent' extra is required.
pytest.importorskip("langchain")

from drone_agent.agent.tools import TOOL_NAMES, build_tools  # noqa: E402
from drone_agent.config import load_config  # noqa: E402
from drone_agent.db import connect, init_db, set_meta  # noqa: E402
from drone_agent.embeddings import HashingEmbedder  # noqa: E402
from drone_agent.ingest import ingest_frames  # noqa: E402
from drone_agent.models import RuleStats  # noqa: E402
from drone_agent.simulator import generate_patrol  # noqa: E402

PATROL_START = "2026-12-02T00:00:00+00:00"


class _NoopEngine:
    """Stands in for the author-owned rule engine; the tools never call it."""

    def __init__(self) -> None:
        self.stats = RuleStats()

    def process(self, frame):
        self.stats.frames_seen += 1
        return []

    def flush(self):
        return []


@pytest.fixture
def tools_cfg(tmp_path):
    cfg = load_config()
    embed = cfg.embeddings.model_copy(update={"backend": "hashing"})
    cfg = cfg.model_copy(update={"embeddings": embed})
    db_path = tmp_path / "tools.db"
    conn = connect(db_path)
    init_db(conn)
    set_meta(conn, "patrol_start", PATROL_START)
    ingest_frames(generate_patrol(cfg), conn, cfg, engine=_NoopEngine())
    yield cfg, conn
    conn.close()


def _tools(cfg, conn):
    embedder = HashingEmbedder(cfg.embeddings.dim)
    return build_tools(conn, cfg, embedder, "numpy")


def test_exactly_six_tools_with_expected_names(tools_cfg):
    cfg, conn = tools_cfg
    tools = _tools(cfg, conn)
    assert [t.name for t in tools] == TOOL_NAMES
    assert len(tools) == 6
    for tool in tools:
        assert hasattr(tool, "invoke")
        assert tool.description


def test_search_by_object_returns_frames_and_visit_count(tools_cfg):
    cfg, conn = tools_cfg
    search_by_object = next(t for t in _tools(cfg, conn) if t.name == "search_by_object")
    result = loads(search_by_object.invoke({"text": "blue f150", "limit": 5}))
    assert result["ok"] is True
    assert result["data"]["visit_count"] == 2
    assert 1 <= len(result["data"]["frames"]) <= 5
    assert all("frame_id" in f and "timestamp" in f for f in result["data"]["frames"])


def test_limit_is_clamped_to_max_limit(tools_cfg):
    cfg, conn = tools_cfg
    search_by_object = next(t for t in _tools(cfg, conn) if t.name == "search_by_object")
    result = loads(search_by_object.invoke({"text": "blue f150", "limit": 1000}))
    assert result["ok"] is True
    assert len(result["data"]["frames"]) <= cfg.agent.max_limit


def test_invalid_time_yields_ok_false(tools_cfg):
    cfg, conn = tools_cfg
    search_by_time = next(t for t in _tools(cfg, conn) if t.name == "search_by_time")
    result = loads(search_by_time.invoke({"start": "not-a-time"}))
    assert result["ok"] is False
    assert "error" in result


def test_unknown_frame_yields_ok_false(tools_cfg):
    cfg, conn = tools_cfg
    get_frame_context = next(t for t in _tools(cfg, conn) if t.name == "get_frame_context")
    result = loads(get_frame_context.invoke({"frame_id": 999999}))
    assert result["ok"] is False
    assert "unknown frame" in result["error"].lower()


def test_tools_do_not_write_to_the_database(tools_cfg):
    cfg, conn = tools_cfg
    before = conn.total_changes
    _tools(cfg, conn)[0].invoke({"text": "blue f150"})
    after = conn.total_changes
    assert after == before


def test_semantic_search_reports_non_semantic_hashing(tools_cfg):
    cfg, conn = tools_cfg
    semantic_search = next(t for t in _tools(cfg, conn) if t.name == "semantic_search")
    result = loads(semantic_search.invoke({"query": "person at the dock"}))
    assert result["ok"] is True
    assert result["data"]["semantic"] is False
    assert result["data"]["frames"]


def test_get_frame_context_returns_nearby(tools_cfg):
    cfg, conn = tools_cfg
    get_frame_context = next(t for t in _tools(cfg, conn) if t.name == "get_frame_context")
    result = loads(get_frame_context.invoke({"frame_id": 1}))
    assert result["ok"] is True
    assert result["data"]["frame"]["frame_id"] == 1
    assert "nearby_frames" in result["data"]
    assert "objects" in result["data"]
    assert "alerts" in result["data"]


def test_summarize_video_returns_one_sentence(tools_cfg):
    cfg, conn = tools_cfg
    summarize_video = next(t for t in _tools(cfg, conn) if t.name == "summarize_video")
    result = loads(summarize_video.invoke({}))
    assert result["ok"] is True
    assert isinstance(result["data"]["summary"], str)
    assert len(result["data"]["summary"]) > 0
