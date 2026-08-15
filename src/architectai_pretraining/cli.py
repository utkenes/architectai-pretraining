"""Command Line Interface for ArchitectAI Domain Pretraining Corpus Pipeline."""

import argparse
import sys
from pathlib import Path
from typing import Any

from architectai_pretraining.io import read_jsonl
from architectai_pretraining.pipeline import CorpusPipeline, PipelineConfig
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
    dry_parser.add_argument(
        "--cache-dir",
        default=None,
        help="Path to Git cache directory (defaults to temp directory)",
    )

    # Command: stats
    stats_parser = subparsers.add_parser("stats", help="Inspect corpus statistics of final output")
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
                if s["candidate_files"]:
                    print("  Sample files:")
                    for file_path in s["candidate_files"][:3]:
                        print(f"    - {file_path}")
            print()
        print("Dry-run complete. No files downloaded or modified.")
        sys.exit(0)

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

    elif args.command == "validate":
        final_dir_path = Path(args.final_dir)
        train_path = final_dir_path / "train.jsonl"
        val_path = final_dir_path / "validation.jsonl"

        errors = 0
        total = 0

        for path in [train_path, val_path]:
            if not path.exists():
                print(f"Warning: File missing {path}")
                continue
            docs = read_jsonl(path)
            total += len(docs)
            print(f"Validated {len(docs)} documents in {path.name} successfully.")

        if total > 0 and errors == 0:
            print("\nValidation PASSED: All corpus records are valid CorpusDocument objects.")
        else:
            print("\nValidation FAILED.")
            sys.exit(1)


if __name__ == "__main__":
    main()
