"""Command Line Interface for ArchitectAI Domain Pretraining Corpus Pipeline."""

import argparse
import sys
from pathlib import Path
from typing import Any

from architectai_pretraining.curation import CurationConfig, CurationPipeline
from architectai_pretraining.diagnostics import SourceDiagnosticsEngine
from architectai_pretraining.io import read_jsonl
from architectai_pretraining.pipeline import CorpusPipeline, PipelineConfig
from architectai_pretraining.sources import load_source_manifest
from architectai_pretraining.stats import calculate_stats


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="architectai-pretraining",
        description="Domain-adaptive pretraining (DAPT) corpus preparation tool",
    )
    subparsers = parser.add_subparsers(dest="command", help="Sub-commands")

    # Command: build
    build_parser = subparsers.add_parser("build", help="Build pretraining corpus from sources")
    build_parser.add_argument(
        "--manifest",
        default="configs/sources.yaml",
        help="Path to sources.yaml manifest (default: configs/sources.yaml)",
    )
    build_parser.add_argument(
        "--raw-dir",
        default="data/raw",
        help="Path to raw source directory (default: data/raw)",
    )
    build_parser.add_argument(
        "--cache-dir",
        default=None,
        help="Path to Git repository cache directory (defaults to temp directory)",
    )
    build_parser.add_argument(
        "--final-dir",
        default="data/final",
        help="Output directory for final JSONL splits (default: data/final)",
    )
    build_parser.add_argument(
        "--train-ratio",
        type=float,
        default=0.98,
        help="Ratio of documents assigned to training split (default: 0.98)",
    )
    build_parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for deterministic split (default: 42)",
    )
    build_parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Preview sources and candidate files without downloading or writing corpus outputs",
    )

    # Command: dry-run
    dry_parser = subparsers.add_parser(
        "dry-run", help="Preview source manifest and candidate ingestion files without downloading"
    )
    dry_parser.add_argument(
        "--manifest",
        default="configs/sources.yaml",
        help="Path to sources.yaml manifest (default: configs/sources.yaml)",
    )

    # Command: source-diagnostics
    diag_parser = subparsers.add_parser(
        "source-diagnostics", help="Diagnose catalog source ingestion status and zero-doc root causes"
    )
    diag_parser.add_argument(
        "--manifest", default="configs/sources.yaml", help="Path to sources.yaml manifest"
    )

    # Command: curate / prepare-training-corpus
    curate_parser = subparsers.add_parser(
        "curate", help="Run Stage 3 end-to-end corpus curation, balancing, and tokenization"
    )
    curate_parser.add_argument(
        "--manifest", default="configs/sources.yaml", help="Path to sources.yaml manifest"
    )
    curate_parser.add_argument(
        "--raw-accepted-dir", default="data/final/raw_accepted", help="Raw accepted input directory"
    )
    curate_parser.add_argument(
        "--curated-dir", default="data/final/curated", help="Curated output directory"
    )
    curate_parser.add_argument(
        "--tokenizer", default="Qwen/Qwen3-8B", help="Pinned Qwen family tokenizer identifier"
    )
    curate_parser.add_argument(
        "--allow-mock-fallback", action="store_true", help="Allow mock token counter fallback (test-only)"
    )

    subparsers.add_parser(
        "prepare-training-corpus",
        parents=[curate_parser],
        add_help=False,
        help="Alias for curate (runs Stage 3 pipeline)",
    )

    # Command: token-stats / audit
    subparsers.add_parser(
        "token-stats", help="Compute exact tokenizer counts across curated splits"
    )
    subparsers.add_parser(
        "audit", help="Generate pre/post curation audit reports"
    )

    # Command: sequence-analysis
    subparsers.add_parser(
        "sequence-analysis",
        help="Analyze document length percentiles and sequence packing efficiency",
    )

    # Command: validate-curated
    val_curated_parser = subparsers.add_parser(
        "validate-curated", help="Validate integrity of curated JSONL output splits"
    )
    val_curated_parser.add_argument(
        "--curated-dir", default="data/final/curated", help="Directory containing curated splits"
    )

    # Command: stats
    stats_parser = subparsers.add_parser(
        "stats", help="Inspect corpus statistics of raw final output"
    )
    stats_parser.add_argument(
        "--final-dir",
        default="data/final",
        help="Directory containing train.jsonl and validation.jsonl (default: data/final)",
    )

    # Command: validate
    val_parser = subparsers.add_parser(
        "validate", help="Validate integrity of exported JSONL splits"
    )
    val_parser.add_argument(
        "--final-dir",
        default="data/final",
        help="Directory containing train.jsonl and validation.jsonl (default: data/final)",
    )

    args = parser.parse_args()

    if args.command == "dry-run" or (args.command == "build" and getattr(args, "dry_run", False)):
        manifest_path = getattr(args, "manifest", "configs/sources.yaml")
        cache_dir = getattr(args, "cache_dir", None)

        kwargs: dict[str, Any] = {"manifest_path": manifest_path}
        if cache_dir is not None:
            kwargs["cache_dir"] = cache_dir

        config = PipelineConfig(**kwargs)
        pipeline = CorpusPipeline(config)
        preview = pipeline.dry_run()

        print("==================================================")
        print("    ArchitectAI Corpus Pipeline Ingestion Dry-Run ")
        print("==================================================")
        print(f"Total Sources Configured: {preview['total_sources']}")
        print(f"Enabled Sources:          {preview['enabled_sources']}")
        print(f"Disabled Sources:         {preview['disabled_sources']}")
        print(f"Total Candidate Files:    {preview['total_candidate_files']}")
        print("--------------------------------------------------")

        for s in preview["sources"]:
            status = "ENABLED" if s["enabled"] else "DISABLED"
            lic = s["license_id"] or "Unverified/None"
            print(f"Source ID: {s['id']} [{status}]")
            print(f"  Name:       {s['name']}")
            print(f"  Category:   {s['category']}")
            print(f"  Type:       {s['type']}")
            print(f"  License:    {lic}")
            print(f"  URL/Path:   {s['url'] or s['path']}")
            if s["enabled"]:
                print(f"  Candidates: {s['candidate_count']} files")
            print()
        print("Dry-run complete. No files downloaded or modified.")
        sys.exit(0)

    elif args.command == "source-diagnostics":
        manifest_path = Path(getattr(args, "manifest", "configs/sources.yaml"))
        sources = load_source_manifest(manifest_path)
        from tempfile import gettempdir
        cache_p = Path(gettempdir()) / "architectai_git_cache"
        engine = SourceDiagnosticsEngine(sources, cache_p)
        res = engine.generate_report(Path("data/final/curated/source_diagnostics.json"))
        print("==================================================")
        print("     ArchitectAI Catalog Source Diagnostics       ")
        print("==================================================")
        print(f"Total Catalog Sources:  {res['total_catalog_sources']}")
        print(f"Active Sources:         {res['active_sources_count']}")
        print(f"Disabled Sources:       {res['disabled_sources_count']}")
        print("--------------------------------------------------")
        for d in res["diagnostics"]:
            st = d["status"].upper()
            print(f"[{st}] {d['source_id']} ({d['name']})")
            print(f"  Category:       {d['category']}")
            print(f"  Classification: {d['classification']}")
            print(f"  Explanation:    {d['explanation']}")
            print()

    elif args.command in ("curate", "prepare-training-corpus"):
        manifest_path = getattr(args, "manifest", "configs/sources.yaml")
        raw_dir = getattr(args, "raw_accepted_dir", "data/final/raw_accepted")
        curated_dir = getattr(args, "curated_dir", "data/final/curated")
        tok_id = getattr(args, "tokenizer", "Qwen/Qwen3-8B")
        allow_mock = getattr(args, "allow_mock_fallback", False)

        c_config = CurationConfig(
            manifest_path=manifest_path,
            raw_accepted_dir=raw_dir,
            curated_dir=curated_dir,
            tokenizer_identifier=tok_id,
            fallback_allowed_in_prod=allow_mock,
        )
        cur_pipeline = CurationPipeline(c_config)
        print("Starting ArchitectAI Stage 3 Corpus Curation Pipeline...\n")
        manifest, report_text = cur_pipeline.run()

        print("==================================================")
        print("    Stage 3 Curation Pipeline Execution Complete  ")
        print("==================================================")
        print(f"Input Raw Documents:       {manifest.input_documents_count:,}")
        print(f"Curated Output Documents:  {manifest.curated_documents_count:,}")
        print(f"Total Curated Tokens:      {manifest.total_curated_tokens:,}")
        print(f"Train Split Tokens:        {manifest.train_tokens:,}")
        print(f"Validation Split Tokens:   {manifest.validation_tokens:,}")
        print(f"Output Corpus Fingerprint: {manifest.output_corpus_fingerprint}")
        print("--------------------------------------------------")
        print(f"Curation Manifest: {curated_dir}/curation_manifest.json")
        print(f"Audit Report:      {curated_dir}/corpus_audit_report.md")

    elif args.command in ("validate-curated", "validate"):
        cur_dir = Path(getattr(args, "curated_dir", getattr(args, "final_dir", "data/final/curated")))
        train_p = cur_dir / "train.jsonl"
        val_p = cur_dir / "validation.jsonl"

        if not train_p.exists():
            cur_dir = Path("data/final")
            train_p = cur_dir / "train.jsonl"
            val_p = cur_dir / "validation.jsonl"

        total = 0
        for p in [train_p, val_p]:
            if p.exists():
                docs = read_jsonl(p)
                total += len(docs)
                print(f"Validated {len(docs)} documents in {p.name} successfully.")

        if total > 0:
            print("\nValidation PASSED: All corpus records are valid CorpusDocument objects.")
        else:
            print("\nValidation FAILED: No JSONL records found.")
            sys.exit(1)

    elif args.command == "build" or args.command is None:
        manifest_path = getattr(args, "manifest", "configs/sources.yaml")
        final_dir = getattr(args, "final_dir", "data/final")
        cache_dir = getattr(args, "cache_dir", None)
        train_ratio = getattr(args, "train_ratio", 0.98)
        seed = getattr(args, "seed", 42)

        build_kwargs: dict[str, Any] = {
            "manifest_path": manifest_path,
            "final_dir": final_dir,
            "train_ratio": train_ratio,
            "seed": seed,
        }
        if cache_dir is not None:
            build_kwargs["cache_dir"] = cache_dir

        config = PipelineConfig(**build_kwargs)
        pipeline = CorpusPipeline(config)

        print("Starting ArchitectAI Domain Pretraining Corpus Build...\n")
        stats, train_path, val_path = pipeline.run()

        print(stats.to_formatted_report())
        print("\nCorpus build complete.")
        print(f"  Train Output:      {train_path}")
        print(f"  Validation Output: {val_path}")

    elif args.command == "stats":
        final_dir_path = Path(args.final_dir)
        train_path = final_dir_path / "train.jsonl"
        val_path = final_dir_path / "validation.jsonl"

        train_docs = read_jsonl(train_path) if train_path.exists() else []
        val_docs = read_jsonl(val_path) if val_path.exists() else []

        if not train_docs and not val_docs:
            print(f"No corpus files found in {final_dir_path}. Run 'build' first.")
            sys.exit(1)

        stats = calculate_stats(train_docs, val_docs)
        print(stats.to_formatted_report())


if __name__ == "__main__":
    main()


# Qwen3 update
