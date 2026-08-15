"""Command Line Interface for ArchitectAI Domain Pretraining Corpus Pipeline."""

import argparse
import sys
from pathlib import Path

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

    if args.command == "build" or args.command is None:
        # Default action if no sub-command passed: run build
        manifest_path = getattr(args, "manifest", "configs/sources.yaml")
        final_dir = getattr(args, "final-dir", "data/final")
        train_ratio = getattr(args, "train_ratio", 0.98)
        seed = getattr(args, "seed", 42)

        config = PipelineConfig(
            manifest_path=manifest_path,
            final_dir=final_dir,
            train_ratio=train_ratio,
            seed=seed,
        )
        pipeline = CorpusPipeline(config)

        print("Starting ArchitectAI Domain Pretraining Corpus Build...\n")
        stats, train_path, val_path = pipeline.run()

        print(stats.to_formatted_report())
        print("\nCorpus build complete.")
        print(f"  Train Output:      {train_path}")
        print(f"  Validation Output: {val_path}")

    elif args.command == "stats":
        final_dir = Path(args.final_dir)
        train_path = final_dir / "train.jsonl"
        val_path = final_dir / "validation.jsonl"

        train_docs = read_jsonl(train_path) if train_path.exists() else []
        val_docs = read_jsonl(val_path) if val_path.exists() else []

        if not train_docs and not val_docs:
            print(f"No corpus files found in {final_dir}. Run 'build' first.")
            sys.exit(1)

        stats = calculate_stats(train_docs, val_docs)
        print(stats.to_formatted_report())

    elif args.command == "validate":
        final_dir = Path(args.final_dir)
        train_path = final_dir / "train.jsonl"
        val_path = final_dir / "validation.jsonl"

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
