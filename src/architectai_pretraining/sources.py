"""Raw source ingestion abstractions and YAML source manifest loader."""

import hashlib
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from architectai_pretraining.models import CorpusDocument


@dataclass
class SourceConfig:
    """Configuration definition for a source defined in configs/sources.yaml."""

    id: str
    name: str
    category: str
    enabled: bool = True
    type: str = "local_directory"
    path: str | None = None
    url: str | None = None
    license_id: str | None = None
    language: str = "en"
    metadata: dict[str, Any] = field(default_factory=dict)


class BaseSourceAdapter(ABC):
    """Abstract base class for data ingestion adapters."""

    def __init__(self, config: SourceConfig):
        self.config = config

    @abstractmethod
    def ingest(self) -> list[CorpusDocument]:
        """Ingest raw documents and return candidate CorpusDocument objects."""
        pass


class LocalDirectorySourceAdapter(BaseSourceAdapter):
    """Ingests Markdown (.md) and plain text (.txt) files from a local directory."""

    def ingest(self) -> list[CorpusDocument]:
        if not self.config.path:
            raise ValueError(f"Source '{self.config.id}' of type local_directory requires 'path'")

        dir_path = Path(self.config.path)
        if not dir_path.is_absolute():
            # Treat relative paths relative to current working directory
            dir_path = Path.cwd() / dir_path

        if not dir_path.exists() or not dir_path.is_dir():
            return []

        documents: list[CorpusDocument] = []
        supported_extensions = {".md", ".markdown", ".txt"}

        # Sort paths for deterministic ingestion order
        filepaths = sorted(
            [
                p
                for p in dir_path.rglob("*")
                if p.is_file() and p.suffix.lower() in supported_extensions
            ]
        )

        for filepath in filepaths:
            try:
                content = filepath.read_text(encoding="utf-8")
            except Exception:
                # Fallback to UTF-8 with replace if invalid encodings occur
                content = filepath.read_text(encoding="utf-8", errors="replace")

            if not content.strip():
                continue

            # Deterministic document ID derived from source_id and relative file path
            rel_path = filepath.relative_to(dir_path).as_posix()
            doc_id_input = f"{self.config.id}:{rel_path}"
            doc_id = hashlib.sha256(doc_id_input.encode("utf-8")).hexdigest()[:16]

            # Title extraction: first H1 line in markdown or filename
            title = None
            for line in content.splitlines():
                stripped = line.strip()
                if stripped.startswith("# "):
                    title = stripped[2:].strip()
                    break
            if not title:
                title = filepath.stem.replace("_", " ").replace("-", " ").title()

            doc = CorpusDocument(
                id=doc_id,
                source_id=self.config.id,
                source_url=self.config.url or f"file://{filepath.as_posix()}",
                license_id=self.config.license_id,
                category=self.config.category,
                title=title,
                text=content,
                language=self.config.language,
                metadata={
                    "file_name": filepath.name,
                    "relative_path": rel_path,
                    "source_name": self.config.name,
                    **self.config.metadata,
                },
            )
            documents.append(doc)

        return documents


def load_source_manifest(config_path: str | Path) -> list[SourceConfig]:
    """Load and parse the sources.yaml manifest file.

    Returns:
        List of configured SourceConfig objects.
    """
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Source manifest not found at: {path}")

    with path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f)

    if not data or "sources" not in data:
        return []

    configs: list[SourceConfig] = []
    for s_dict in data.get("sources", []):
        config = SourceConfig(
            id=s_dict["id"],
            name=s_dict.get("name", s_dict["id"]),
            category=s_dict["category"],
            enabled=s_dict.get("enabled", True),
            type=s_dict.get("type", "local_directory"),
            path=s_dict.get("path"),
            url=s_dict.get("url"),
            license_id=s_dict.get("license_id"),
            language=s_dict.get("language", "en"),
            metadata=s_dict.get("metadata", {}),
        )
        configs.append(config)

    return configs
