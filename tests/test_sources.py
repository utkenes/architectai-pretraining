"""Tests for source ingestion abstractions and manifest loading."""

from architectai_pretraining.sources import (
    LocalDirectorySourceAdapter,
    SourceConfig,
    load_source_manifest,
)


def test_load_source_manifest():
    manifest = load_source_manifest("configs/sources.yaml")
    assert len(manifest) >= 1
    source = manifest[0]
    assert source.id == "test_fixtures_local"
    assert source.enabled is True
    assert source.metadata.get("is_test_fixture") is True


def test_local_directory_source_adapter(tmp_path):
    # Setup mock local directory with markdown files
    (tmp_path / "pattern_a.md").write_text("# Pattern A\nContent of pattern A.", encoding="utf-8")
    (tmp_path / "pattern_b.txt").write_text("Plain text pattern B content.", encoding="utf-8")

    cfg = SourceConfig(
        id="test_dir_source",
        name="Test Dir Source",
        category="architecture_patterns",
        enabled=True,
        type="local_directory",
        path=str(tmp_path),
        license_id="MIT",
        language="en",
    )

    adapter = LocalDirectorySourceAdapter(cfg)
    docs = adapter.ingest()

    assert len(docs) == 2
    titles = {d.title for d in docs}
    assert "Pattern A" in titles
    assert "Pattern B" in titles
    for d in docs:
        assert d.license_id == "MIT"
        assert d.source_id == "test_dir_source"
