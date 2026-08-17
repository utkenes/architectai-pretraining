"""Source diagnostic classification and machine-readable audit report generator."""

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from architectai_pretraining.sources import SourceConfig, verify_repository_license


@dataclass
class SourceDiagnosticResult:
    source_id: str
    name: str
    category: str
    enabled: bool
    status: str  # "active", "disabled_license_restriction", "disabled_unclear_license", "disabled_user_config"
    classification: str
    license_id: str | None
    verified_license: str | None
    explanation: str


class SourceDiagnosticsEngine:
    """Diagnoses source ingestion status and classifies zero-doc root causes."""

    def __init__(self, manifest_sources: list[SourceConfig], cache_dir: Path) -> None:
        self.sources = manifest_sources
        self.cache_dir = cache_dir

    def diagnose_all(self) -> list[SourceDiagnosticResult]:
        results: list[SourceDiagnosticResult] = []
        for src in self.sources:
            res = self.diagnose_source(src)
            results.append(res)
        return results

    def diagnose_source(self, src: SourceConfig) -> SourceDiagnosticResult:
        if not src.enabled:
            reason = src.metadata.get("disabled_reason", "Disabled by manifest configuration.")
            if "NC" in (src.license_id or "") or "non-commercial" in reason.lower():
                classification = "license_non_commercial_restriction"
                status = "disabled_license_restriction"
            else:
                classification = "disabled_user_config"
                status = "disabled_user_config"
            return SourceDiagnosticResult(
                source_id=src.id,
                name=src.name,
                category=src.category,
                enabled=False,
                status=status,
                classification=classification,
                license_id=src.license_id,
                verified_license=None,
                explanation=reason,
            )

        if src.type == "git_repository":
            repo_dir = self.cache_dir / "git" / src.id
            if repo_dir.exists():
                lic_res = verify_repository_license(repo_dir, src.license_id)
                if not lic_res.is_valid:
                    return SourceDiagnosticResult(
                        source_id=src.id,
                        name=src.name,
                        category=src.category,
                        enabled=False,
                        status="disabled_unclear_license",
                        classification="license_verification_failed",
                        license_id=src.license_id,
                        verified_license=None,
                        explanation=lic_res.error_message or "License verification failed.",
                    )
                return SourceDiagnosticResult(
                    source_id=src.id,
                    name=src.name,
                    category=src.category,
                    enabled=True,
                    status="active",
                    classification="verified_active",
                    license_id=src.license_id,
                    verified_license=lic_res.verified_license_id,
                    explanation="Repository license verified successfully.",
                )

        return SourceDiagnosticResult(
            source_id=src.id,
            name=src.name,
            category=src.category,
            enabled=True,
            status="active",
            classification="verified_active",
            license_id=src.license_id,
            verified_license=src.license_id,
            explanation="Source active.",
        )

    def generate_report(self, output_path: Path) -> dict[str, Any]:
        diag_results = self.diagnose_all()
        active_count = sum(1 for r in diag_results if r.enabled)
        disabled_count = sum(1 for r in diag_results if not r.enabled)

        report_data = {
            "total_catalog_sources": len(diag_results),
            "active_sources_count": active_count,
            "disabled_sources_count": disabled_count,
            "diagnostics": [asdict(r) for r in diag_results],
        }

        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(report_data, indent=2), encoding="utf-8")
        return report_data
