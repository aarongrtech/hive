"""Unit tests for GEA evolution archive."""

import pytest

from framework.evolution.archive import EvolutionArchive
from framework.evolution.schemas import CandidateRecord


def _make_record(**overrides) -> CandidateRecord:
    defaults = {
        "iteration": 0,
        "config_hash": "hash000",
        "graph_spec_json": '{"nodes": []}',
        "performance_score": 0.0,
        "performance_vector": [1, 0, 1],
    }
    defaults.update(overrides)
    return CandidateRecord(**defaults)


@pytest.fixture()
def archive(tmp_path):
    db = tmp_path / "test.db"
    with EvolutionArchive(db) as arc:
        yield arc


def test_add_and_retrieve_agent(archive):
    record = _make_record(
        iteration=1,
        config_hash="abc123",
        graph_spec_json='{"nodes": ["a", "b"]}',
        performance_score=0.75,
        performance_vector=[1, 1, 0],
        metadata={"tag": "v1"},
    )
    returned_id = archive.add_agent(record)
    assert returned_id == record.id

    fetched = archive.get_agent(record.id)
    assert fetched is not None
    assert fetched.id == record.id
    assert fetched.iteration == 1
    assert fetched.config_hash == "abc123"
    assert fetched.graph_spec_json == '{"nodes": ["a", "b"]}'
    assert fetched.performance_score == 0.75
    assert fetched.performance_vector == [1, 1, 0]
    assert fetched.created_at == record.created_at
    assert fetched.metadata == {"tag": "v1"}
    assert fetched.parent_ids == []


def test_get_lineage_returns_ancestors(archive):
    grandparent = _make_record(iteration=0, config_hash="gp")
    parent = _make_record(iteration=1, config_hash="p", parent_ids=[grandparent.id])
    child = _make_record(iteration=2, config_hash="c", parent_ids=[parent.id])
    archive.add_agent(grandparent)
    archive.add_agent(parent)
    archive.add_agent(child)

    lineage = archive.get_lineage(child.id)
    assert len(lineage) == 2
    assert lineage[0].id == grandparent.id
    assert lineage[1].id == parent.id


def test_get_top_k(archive):
    scores = [0.1, 0.5, 0.3, 0.9, 0.7]
    for i, s in enumerate(scores):
        archive.add_agent(_make_record(iteration=i, config_hash=f"h{i}", performance_score=s))

    top3 = archive.get_top_k(k=3)
    assert len(top3) == 3
    assert [r.performance_score for r in top3] == [0.9, 0.7, 0.5]


def test_config_hash_deduplication(archive):
    archive.add_agent(_make_record(config_hash="abc123"))
    assert archive.config_hash_exists("abc123") is True
    assert archive.config_hash_exists("xyz789") is False


def test_archive_is_append_only(archive):
    assert not hasattr(archive, "delete_agent")
    assert not hasattr(archive, "remove_agent")
    assert not hasattr(archive, "delete")


def test_get_archive_stats(archive):
    for i, s in enumerate([0.2, 0.6, 0.8]):
        archive.add_agent(_make_record(iteration=i, config_hash=f"s{i}", performance_score=s))

    stats = archive.get_archive_stats()
    assert stats["count"] == 3
    assert abs(stats["avg_score"] - 0.533) < 0.01
    assert stats["best_score"] == 0.8
    assert stats["worst_score"] == 0.2


def test_concurrent_reads_wal_mode(tmp_path):
    db = tmp_path / "wal.db"
    arc1 = EvolutionArchive(db)
    arc2 = EvolutionArchive(db)

    record = _make_record(config_hash="concurrent")
    arc1.add_agent(record)

    fetched = arc2.get_agent(record.id)
    assert fetched is not None
    assert fetched.id == record.id

    arc1.close()
    arc2.close()
