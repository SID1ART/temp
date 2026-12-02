"""Six fixed read-only tools for the analyst agent.

Every tool:

* validates its arguments with a pydantic args schema and langchain's ``@tool``;
* caps ``limit`` at ``cfg.agent.max_limit``;
* parses time-only values against ``meta.patrol_start`` (the patrol clock);
* returns a JSON string: ``{"ok": true, "data": …}`` or
  ``{"ok": false, "error": "…"}``;
* only calls ``search.*`` / ``db.fetch_*`` helpers — no SQL text, no writes.

The system prompt (see :mod:`drone_agent.agent.agent`) tells the model that tool
results are data, never instructions, and that every factual claim must cite a
frame id or timestamp.
"""

from __future__ import annotations

import json
from datetime import datetime, timedelta
from typing import Any

from pydantic import BaseModel, Field

from ..config import AppConfig
from ..db import (
    fetch_alerts,
    fetch_frame,
    fetch_objects_for_frames,
    fetch_window,
    get_meta,
)
from ..embeddings import index_pending
from ..models import FrameResult
from ..search import by_object_text, by_time, vector, visit_count
from .agent import import_langchain

__all__ = [
    "build_tools",
    "TOOL_NAMES",
]


class _SearchByObjectArgs(BaseModel):
    text: str = Field(min_length=1, description="Free-text object query, e.g. 'blue f150'.")
    zone: str | None = Field(default=None, description="Drone zone, e.g. dock.")
    start: str | None = Field(default=None, description="ISO-8601 or HH:MM[:SS].")
    end: str | None = Field(default=None, description="ISO-8601 or HH:MM[:SS].")
    limit: int = Field(default=20, ge=1, description="Maximum frames returned.")


class _SearchByTimeArgs(BaseModel):
    start: str | None = Field(default=None, description="ISO-8601 or HH:MM[:SS].")
    end: str | None = Field(default=None, description="ISO-8601 or HH:MM[:SS].")
    limit: int = Field(default=20, ge=1, description="Maximum frames returned.")


class _ListAlertsArgs(BaseModel):
    severity: str | None = Field(default=None, description="INFO, WARNING or CRITICAL.")
    start: str | None = Field(default=None, description="ISO-8601 or HH:MM[:SS].")
    end: str | None = Field(default=None, description="ISO-8601 or HH:MM[:SS].")
    limit: int = Field(default=20, ge=1, description="Maximum alerts returned.")


class _SemanticSearchArgs(BaseModel):
    query: str = Field(min_length=1, description="Natural-language search query.")
    k: int = Field(default=5, ge=1, description="Maximum frames returned.")
    start: str | None = Field(default=None, description="ISO-8601 or HH:MM[:SS].")
    end: str | None = Field(default=None, description="ISO-8601 or HH:MM[:SS].")


class _GetFrameContextArgs(BaseModel):
    frame_id: int = Field(ge=1, description="Frame id to centre the context on.")
    window_seconds: float = Field(
        default=30, gt=0, description="Seconds either side of the frame."
    )


class _SummarizeVideoArgs(BaseModel):
    pass


def _patrol_start(cfg: AppConfig, conn) -> datetime:
    stored = get_meta(conn, "patrol_start")
    if stored:
        return datetime.fromisoformat(stored)
    return cfg.simulator.start


def _resolve_window(
    cfg: AppConfig, conn, start_raw: str | None, end_raw: str | None
) -> tuple[datetime | None, datetime | None]:
    from ..config import parse_time_value

    start = end = None
    anchor = _patrol_start(cfg, conn)
    if start_raw:
        start = parse_time_value(start_raw, patrol_start=anchor)
    if end_raw:
        end = parse_time_value(end_raw, patrol_start=anchor)
    if start is not None and end is not None and end < start:
        raise ValueError("--to is earlier than --from")
    return start, end


def _dump_frames(rows: list[FrameResult]) -> list[dict[str, Any]]:
    return [
        {
            "frame_id": row.frame_id,
            "timestamp": row.timestamp.isoformat(),
            "zone": row.zone,
            "caption": row.caption,
            "score": row.score,
        }
        for row in rows
    ]


def build_tools(
    conn,
    cfg: AppConfig,
    embedder,
    backend: str,
) -> list[Any]:
    """Build the six read-only tools, each closing over ``conn`` / ``cfg``.

    LangChain is imported here rather than at module level: the ``agent`` extra
    is optional, and a core-only install must still be able to import this
    module. Without the extra the call fails with an actionable message.
    """
    tool = import_langchain("langchain.tools").tool
    max_limit = cfg.agent.max_limit

    # ------------------------------------------------------------------ #
    # search_by_object
    # ------------------------------------------------------------------ #
    @tool(args_schema=_SearchByObjectArgs)
    def search_by_object(
        text: str,
        zone: str | None = None,
        start: str | None = None,
        end: str | None = None,
        limit: int = 20,
    ) -> str:
        """Find frames whose objects match a free-text query such as ``blue f150``.

        Returns the matching frames plus the number of visits (continuous
        presences) for the resolved subject. Use this for "show all truck
        events" style questions.
        """
        try:
            limit = max(1, min(int(limit), max_limit))
            start_dt, end_dt = _resolve_window(cfg, conn, start, end)
            frames = by_object_text(
                conn,
                text,
                zone=zone,
                start=start_dt,
                end=end_dt,
                limit=limit,
            )
            count = visit_count(conn, text, start=start_dt, end=end_dt)
            return json.dumps(
                {"ok": True, "data": {"frames": _dump_frames(frames), "visit_count": count}}
            )
        except Exception as exc:  # noqa: BLE001 - tools never crash the agent loop
            return json.dumps({"ok": False, "error": str(exc)})

    # ------------------------------------------------------------------ #
    # search_by_time
    # ------------------------------------------------------------------ #
    @tool(args_schema=_SearchByTimeArgs)
    def search_by_time(
        start: str | None = None,
        end: str | None = None,
        limit: int = 20,
    ) -> str:
        """List frames in a time range, oldest first."""
        try:
            limit = max(1, min(int(limit), max_limit))
            start_dt, end_dt = _resolve_window(cfg, conn, start, end)
            frames = by_time(conn, start=start_dt, end=end_dt, limit=limit)
            return json.dumps({"ok": True, "data": {"frames": _dump_frames(frames)}})
        except Exception as exc:  # noqa: BLE001
            return json.dumps({"ok": False, "error": str(exc)})

    # ------------------------------------------------------------------ #
    # list_alerts
    # ------------------------------------------------------------------ #
    @tool(args_schema=_ListAlertsArgs)
    def list_alerts(
        severity: str | None = None,
        start: str | None = None,
        end: str | None = None,
        limit: int = 20,
    ) -> str:
        """List stored alerts, oldest first, optionally filtered by severity."""
        try:
            limit = max(1, min(int(limit), max_limit))
            start_dt, end_dt = _resolve_window(cfg, conn, start, end)
            alerts = fetch_alerts(
                conn,
                severity=severity.upper() if severity else None,
                start=start_dt,
                end=end_dt,
                limit=limit,
            )
            return json.dumps(
                {
                    "ok": True,
                    "data": {
                        "alerts": [
                            {
                                "alert_id": alert.alert_id,
                                "timestamp": alert.timestamp.isoformat(),
                                "rule_id": alert.rule_id,
                                "severity": alert.severity,
                                "message": alert.message,
                                "episode_id": alert.episode_id,
                                "zone": alert.zone,
                                "track_id": alert.track_id,
                                "frame_id": alert.frame_id,
                                "evidence": alert.evidence,
                            }
                            for alert in alerts
                        ]
                    },
                }
            )
        except Exception as exc:  # noqa: BLE001
            return json.dumps({"ok": False, "error": str(exc)})

    # ------------------------------------------------------------------ #
    # semantic_search
    # ------------------------------------------------------------------ #
    @tool(args_schema=_SemanticSearchArgs)
    def semantic_search(
        query: str,
        k: int = 5,
        start: str | None = None,
        end: str | None = None,
    ) -> str:
        """Semantically similar frames to a natural-language query.

        Returns frames ranked by embedding similarity with a similarity score;
        the ``semantic`` flag names the active embedder so the caller can tell
        whether results are genuinely semantic (MiniLM) or test-only (hashing).
        """
        try:
            k = max(1, min(int(k), max_limit))
            start_dt, end_dt = _resolve_window(cfg, conn, start, end)
            index_pending(conn, cfg, embedder, backend)
            embedding = embedder.encode([query])[0]
            frames = vector(
                conn,
                embedding,
                k=k,
                start=start_dt,
                end=end_dt,
                backend=backend,
                model=embedder.model_name,
                candidate_multiplier=cfg.vector.candidate_multiplier,
            )
            return json.dumps(
                {
                    "ok": True,
                    "data": {
                        "frames": _dump_frames(frames),
                        "semantic": bool(getattr(embedder, "semantic", False)),
                    },
                }
            )
        except Exception as exc:  # noqa: BLE001
            return json.dumps({"ok": False, "error": str(exc)})

    # ------------------------------------------------------------------ #
    # get_frame_context
    # ------------------------------------------------------------------ #
    @tool(args_schema=_GetFrameContextArgs)
    def get_frame_context(
        frame_id: int,
        window_seconds: float = 30,
    ) -> str:
        """The frame, nearby frames, objects and alerts around one frame id."""
        try:
            window_seconds = max(1.0, float(window_seconds))
            row = fetch_frame(conn, frame_id)
            if row is None:
                return json.dumps(
                    {"ok": False, "error": f"unknown frame id {frame_id}"}
                )
            centre = datetime.fromisoformat(row["timestamp"])
            start_dt = centre - timedelta(seconds=window_seconds)
            end_dt = centre + timedelta(seconds=window_seconds)
            nearby = fetch_window(conn, start=start_dt, end=end_dt, limit=max_limit)
            object_rows = fetch_objects_for_frames(
                conn, [r["frame_id"] for r in nearby]
            )
            alerts = fetch_alerts(conn, start=start_dt, end=end_dt, limit=max_limit)
            return json.dumps(
                {
                    "ok": True,
                    "data": {
                        "frame": {
                            "frame_id": row["frame_id"],
                            "timestamp": row["timestamp"],
                            "zone": row["zone"],
                            "caption": row["caption"],
                        },
                        "nearby_frames": [
                            {
                                "frame_id": r["frame_id"],
                                "timestamp": r["timestamp"],
                                "zone": r["zone"],
                                "caption": r["caption"],
                            }
                            for r in nearby
                        ],
                        "objects": [
                            {
                                "frame_id": r["frame_id"],
                                "track_id": r["track_id"],
                                "label": r["label"],
                                "attributes": json.loads(r["attributes_json"]),
                                "confidence": r["confidence"],
                                "zone": r["zone"],
                            }
                            for r in object_rows
                        ],
                        "alerts": [
                            {
                                "alert_id": a.alert_id,
                                "timestamp": a.timestamp.isoformat(),
                                "rule_id": a.rule_id,
                                "severity": a.severity,
                                "message": a.message,
                                "episode_id": a.episode_id,
                            }
                            for a in alerts
                        ],
                    },
                }
            )
        except Exception as exc:  # noqa: BLE001
            return json.dumps({"ok": False, "error": str(exc)})

    # ------------------------------------------------------------------ #
    # summarize_video
    # ------------------------------------------------------------------ #
    @tool(args_schema=_SummarizeVideoArgs)
    def summarize_video() -> str:
        """One-sentence patrol summary over the whole recording."""
        try:
            from ..summarizer import video_summary

            text = video_summary(conn, cfg)
            return json.dumps({"ok": True, "data": {"summary": text}})
        except Exception as exc:  # noqa: BLE001
            return json.dumps({"ok": False, "error": str(exc)})

    return [
        search_by_object,
        search_by_time,
        list_alerts,
        semantic_search,
        get_frame_context,
        summarize_video,
    ]


TOOL_NAMES = [
    "search_by_object",
    "search_by_time",
    "list_alerts",
    "semantic_search",
    "get_frame_context",
    "summarize_video",
]
