"""Integration test for end-to-end CorpusPipeline execution."""

from architectai_pretraining.io import read_jsonl
from architectai_pretraining.pipeline import CorpusPipeline, PipelineConfig


def test_pipeline_end_to_end(tmp_path):
    output_dir = tmp_path / "final"
    cleaned_dir = tmp_path / "cleaned"

    config = PipelineConfig(
        manifest_path="configs/sources.yaml",
        raw_dir="data/raw",
        cleaned_dir=cleaned_dir,
        final_dir=output_dir,
        train_ratio=0.75,
        seed=42,
    )

    pipeline = CorpusPipeline(config)
    stats, train_path, val_path = pipeline.run()

    assert train_path.exists()
    assert val_path.exists()

    train_docs = read_jsonl(train_path)
    val_docs = read_jsonl(val_path)

    assert len(train_docs) + len(val_docs) == stats.accepted_documents
    assert stats.input_documents == 4
    assert stats.accepted_documents == 4
    assert stats.rejected_documents == 0
    assert stats.duplicates_removed == 0

    # Ensure complete preservation and zero overlap
    train_ids = {d.id for d in train_docs}
    val_ids = {d.id for d in val_docs}
    assert len(train_ids.intersection(val_ids)) == 0

    report = stats.to_formatted_report()
    assert "ArchitectAI Corpus Pipeline Report" in report
    assert "Input Documents:                  4" in report
