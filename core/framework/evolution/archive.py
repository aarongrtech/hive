"""SQLite-backed append-only archive for GEA evolution candidates."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Self

from framework.evolution.schemas import CandidateRecord

_CREATE_TABLE = """
CREATE TABLE IF NOT EXISTS agents (
    id TEXT PRIMARY KEY,
    iteration INTEGER NOT NULL,
    parent_ids TEXT NOT NULL,
    config_hash TEXT NOT NULL,
    graph_spec_json TEXT NOT NULL,
    performance_score REAL NOT NULL DEFAULT 0.0,
    performance_vector TEXT NOT NULL,
    created_at TEXT NOT NULL,
    metadata TEXT
)
"""


def _row_to_record(row: sqlite3.Row) -> CandidateRecord:
    return CandidateRecord(
        id=row["id"],
        iteration=row["iteration"],
        parent_ids=json.loads(row["parent_ids"]),
        config_hash=row["config_hash"],
        graph_spec_json=row["graph_spec_json"],
        performance_score=row["performance_score"],
        performance_vector=json.loads(row["performance_vector"]),
        created_at=row["created_at"],
        metadata=json.loads(row["metadata"]) if row["metadata"] else {},
    )


class EvolutionArchive:
    """Append-only SQLite archive for candidate agent records."""

    def __init__(self, db_path: str | Path) -> None:
        self._db_path = Path(db_path)
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(self._db_path))
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute(_CREATE_TABLE)
        self._conn.commit()

    def add_agent(self, record: CandidateRecord) -> str:
        self._conn.execute(
            """INSERT INTO agents
            (id, iteration, parent_ids, config_hash, graph_spec_json,
             performance_score, performance_vector, created_at, metadata)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                record.id,
                record.iteration,
                json.dumps(record.parent_ids),
                record.config_hash,
                record.graph_spec_json,
                record.performance_score,
                json.dumps(record.performance_vector),
                record.created_at,
                json.dumps(record.metadata),
            ),
        )
        self._conn.commit()
        return record.id

    def get_agent(self, agent_id: str) -> CandidateRecord | None:
        row = self._conn.execute("SELECT * FROM agents WHERE id = ?", (agent_id,)).fetchone()
        return _row_to_record(row) if row else None

    def list_agents(self, iteration: int | None = None) -> list[CandidateRecord]:
        if iteration is not None:
            rows = self._conn.execute(
                "SELECT * FROM agents WHERE iteration = ? ORDER BY created_at",
                (iteration,),
            ).fetchall()
        else:
            rows = self._conn.execute("SELECT * FROM agents ORDER BY created_at").fetchall()
        return [_row_to_record(r) for r in rows]

    def get_lineage(self, agent_id: str) -> list[CandidateRecord]:
        visited: set[str] = set()
        result: list[CandidateRecord] = []

        def _walk(aid: str) -> None:
            if aid in visited:
                return
            visited.add(aid)
            record = self.get_agent(aid)
            if record is None:
                return
            for pid in record.parent_ids:
                _walk(pid)
            result.append(record)

        agent = self.get_agent(agent_id)
        if agent is None:
            return []
        for pid in agent.parent_ids:
            _walk(pid)
        return result

    def get_top_k(self, k: int = 5, metric: str = "performance_score") -> list[CandidateRecord]:
        if metric != "performance_score":
            raise ValueError(
                f"Unsupported metric: {metric!r}. Only 'performance_score' is allowed."
            )
        rows = self._conn.execute(
            "SELECT * FROM agents ORDER BY performance_score DESC LIMIT ?",
            (k,),
        ).fetchall()
        return [_row_to_record(r) for r in rows]

    def get_archive_stats(self) -> dict:
        row = self._conn.execute(
            """SELECT
                COUNT(*) AS cnt,
                COALESCE(AVG(performance_score), 0.0) AS avg_score,
                COALESCE(MAX(performance_score), 0.0) AS best_score,
                COALESCE(MIN(performance_score), 0.0) AS worst_score,
                MIN(iteration) AS min_iter,
                MAX(iteration) AS max_iter
            FROM agents"""
        ).fetchone()
        return {
            "count": row["cnt"],
            "avg_score": row["avg_score"],
            "best_score": row["best_score"],
            "worst_score": row["worst_score"],
            "iteration_range": (row["min_iter"], row["max_iter"]),
        }

    def config_hash_exists(self, config_hash: str) -> bool:
        row = self._conn.execute(
            "SELECT 1 FROM agents WHERE config_hash = ? LIMIT 1",
            (config_hash,),
        ).fetchone()
        return row is not None

    def close(self) -> None:
        self._conn.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()
