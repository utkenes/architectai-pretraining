"""End-to-end corpus building pipeline orchestration."""

from dataclasses import dataclass
from pathlib import Path

from architectai_pretraining.cleaner import BaseCleaner, TextCleaner
from architectai_pretraining.dedup import BaseDeduplicator, ExactDeduplicator
from architectai_pretraining.io import stream_write_jsonl
from architectai_pretraining.models import CorpusDocument
from architectai_pretraining.quality import QualityGate, QualityGateConfig
from architectai_pretraining.sources import (
    BaseSourceAdapter,
    LocalDirectorySourceAdapter,
    load_source_manifest,
)
from architectai_pretraining.splitter import CorpusSplitter
from architectai_pretraining.stats import CorpusStats, calculate_stats


@dataclass
class PipelineConfig:
    """Configuration for running the pretraining corpus pipeline."""

    manifest_path: str | Path = "configs/sources.yaml"
    raw_dir: str | Path = "data/raw"
    cleaned_dir: str | Path = "data/cleaned"
    final_dir: str | Path = "data/final"
    train_ratio: float = 0.98
    seed: int = 42
    quality_config: QualityGateConfig | None = None


class CorpusPipeline:
    """Orchestrates ingestion, cleaning, deduplication, quality filtering, and splitting."""

    def __init__(
        self,
        config: PipelineConfig | None = None,
        cleaner: BaseCleaner | None = None,
        deduplicator: BaseDeduplicator | None = None,
        quality_gate: QualityGate | None = None,
    ):
        self.config = config or PipelineConfig()
        self.cleaner = cleaner or TextCleaner()
        self.deduplicator = deduplicator or ExactDeduplicator()
        self.quality_gate = quality_gate or QualityGate(self.config.quality_config)
        self.splitter = CorpusSplitter(train_ratio=self.config.train_ratio, seed=self.config.seed)

    def run(self) -> tuple[CorpusStats, Path, Path]:
        """Execute the full pipeline.

        Returns:
            Tuple of (CorpusStats, train_jsonl_path, validation_jsonl_path)
        """
        manifest_path = Path(self.config.manifest_path)
        source_configs = load_source_manifest(manifest_path)
        enabled_sources = [s for s in source_configs if s.enabled]

        # 1. Raw Ingestion
        raw_documents: list[CorpusDocument] = []
        for s_cfg in enabled_sources:
            adapter: BaseSourceAdapter
            if s_cfg.type in {"local_directory", "markdown_directory"}:
                adapter = LocalDirectorySourceAdapter(s_cfg)
                raw_documents.extend(adapter.ingest())

        input_count = len(raw_documents)

        # 2. Cleaning
        cleaned_documents = [self.cleaner.clean_document(doc) for doc in raw_documents]

        # Optionally save intermediate cleaned documents if cleaned_dir specified
        if self.config.cleaned_dir:
            cleaned_path = Path(self.config.cleaned_dir) / "cleaned_all.jsonl"
            stream_write_jsonl(cleaned_documents, cleaned_path)

        # 3. Exact Deduplication
        dedup_result = self.deduplicator.deduplicate(cleaned_documents)

        # 4. Quality Gate Filtering
        accepted_docs, rejected_info = self.quality_gate.filter_documents(
            dedup_result.deduplicated_documents
        )
        rejected_count = len(rejected_info)

        # 5. Deterministic Train/Validation Split
        split_result = self.splitter.split(accepted_docs)

        # 6. JSONL Export
        final_dir = Path(self.config.final_dir)
        final_dir.mkdir(parents=True, exist_ok=True)
        train_path = final_dir / "train.jsonl"
        val_path = final_dir / "validation.jsonl"

        stream_write_jsonl(split_result.train_documents, train_path)
        stream_write_jsonl(split_result.validation_documents, val_path)

        # 7. Statistics Report
        stats = calculate_stats(
            train_docs=split_result.train_documents,
            val_docs=split_result.validation_documents,
            input_count=input_count,
            rejected_count=rejected_count,
            duplicates_removed=dedup_result.duplicates_removed,
        )

        return stats, train_path, val_path
