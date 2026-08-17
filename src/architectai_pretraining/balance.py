"""Corpus balance, downsampling, and diversity analytics."""

from collections.abc import Sequence
from dataclasses import dataclass, field

from architectai_pretraining.models import CorpusDocument
from architectai_pretraining.scoring import DocumentQualityScore


@dataclass
class ConcentrationMetrics:
    total_tokens: int
    top_1_source_share: float
    top_5_source_share: float
    top_category_share: float
    top_organization_share: float
    hhi_source_index: float  # Herfindahl-Hirschman Index (0.0 to 1.0)
    warnings: list[str] = field(default_factory=list)


@dataclass
class BalancingResult:
    kept_documents: list[CorpusDocument]
    balanced_out_documents: list[CorpusDocument]
    concentration_before: ConcentrationMetrics
    concentration_after: ConcentrationMetrics
    removals_by_source: dict[str, int] = field(default_factory=dict)


def calculate_concentration_metrics(
    docs: Sequence[CorpusDocument],
    doc_tokens: dict[str, int],
    category_targets: dict[str, dict[str, float]] | None = None,
) -> ConcentrationMetrics:
    total_tokens = sum(doc_tokens.get(doc.id, 0) for doc in docs)
    if total_tokens == 0:
        return ConcentrationMetrics(
            total_tokens=0,
            top_1_source_share=0.0,
            top_5_source_share=0.0,
            top_category_share=0.0,
            top_organization_share=0.0,
            hhi_source_index=0.0,
            warnings=["Corpus contains zero tokens."],
        )

    # Source shares
    source_tokens: dict[str, int] = {}
    category_tokens: dict[str, int] = {}
    org_tokens: dict[str, int] = {}

    for doc in docs:
        t = doc_tokens.get(doc.id, 0)
        source_tokens[doc.source_id] = source_tokens.get(doc.source_id, 0) + t
        category_tokens[doc.category] = category_tokens.get(doc.category, 0) + t
        org = doc.metadata.get("repository_owner", doc.source_id)
        org_tokens[org] = org_tokens.get(org, 0) + t

    sorted_sources = sorted(source_tokens.values(), reverse=True)
    top_1_source_share = sorted_sources[0] / total_tokens if sorted_sources else 0.0
    top_5_source_share = sum(sorted_sources[:5]) / total_tokens if sorted_sources else 0.0

    top_cat_share = max(category_tokens.values()) / total_tokens if category_tokens else 0.0
    top_org_share = max(org_tokens.values()) / total_tokens if org_tokens else 0.0

    # HHI = sum((share_i)^2)
    hhi = sum((st / total_tokens) ** 2 for st in source_tokens.values())

    warnings: list[str] = []
    if top_1_source_share > 0.35:
        warnings.append(f"High source dominance: Top source holds {top_1_source_share:.1%} of tokens.")
    if top_cat_share > 0.45:
        warnings.append(f"High category dominance: Top category holds {top_cat_share:.1%} of tokens.")

    if category_targets:
        for cat_id, target in category_targets.items():
            min_share = target.get("min_token_share", 0.0)
            actual_share = category_tokens.get(cat_id, 0) / total_tokens
            if actual_share < min_share:
                warnings.append(
                    f"Underrepresented category '{cat_id}': holds {actual_share:.1%} (min target: {min_share:.1%})."
                )

    return ConcentrationMetrics(
        total_tokens=total_tokens,
        top_1_source_share=round(top_1_source_share, 4),
        top_5_source_share=round(top_5_source_share, 4),
        top_category_share=round(top_cat_share, 4),
        top_organization_share=round(top_org_share, 4),
        hhi_source_index=round(hhi, 4),
        warnings=warnings,
    )


class CorpusBalancer:
    """Quality-aware deterministic token volume balancer."""

    def __init__(
        self,
        max_source_token_share: float = 0.30,
        max_category_token_share: float = 0.40,
        max_organization_token_share: float = 0.40,
        category_targets: dict[str, dict[str, float]] | None = None,
    ) -> None:
        self.max_source_token_share = max_source_token_share
        self.max_category_token_share = max_category_token_share
        self.max_organization_token_share = max_organization_token_share
        self.category_targets = category_targets or {}

    def balance(
        self,
        docs: Sequence[CorpusDocument],
        doc_tokens: dict[str, int],
        doc_quality_scores: dict[str, DocumentQualityScore],
    ) -> BalancingResult:
        if not docs:
            empty_conc = ConcentrationMetrics(
                total_tokens=0,
                top_1_source_share=0.0,
                top_5_source_share=0.0,
                top_category_share=0.0,
                top_organization_share=0.0,
                hhi_source_index=0.0,
            )
            return BalancingResult(
                kept_documents=[],
                balanced_out_documents=[],
                concentration_before=empty_conc,
                concentration_after=empty_conc,
            )

        before_conc = calculate_concentration_metrics(docs, doc_tokens, self.category_targets)
        total_tokens = before_conc.total_tokens

        max_source_tokens = int(total_tokens * self.max_source_token_share)

        # Group documents by source
        docs_by_source: dict[str, list[CorpusDocument]] = {}
        for doc in docs:
            if doc.source_id not in docs_by_source:
                docs_by_source[doc.source_id] = []
            docs_by_source[doc.source_id].append(doc)

        kept_docs: list[CorpusDocument] = []
        balanced_out_docs: list[CorpusDocument] = []
        removals_by_source: dict[str, int] = {}

        for src_id, src_docs in docs_by_source.items():
            # Sort documents by quality score (highest quality first)
            sorted_src_docs = sorted(
                src_docs,
                key=lambda d: (
                    doc_quality_scores.get(d.id, DocumentQualityScore(0.0, "low")).quality_score,
                    len(d.text),
                ),
                reverse=True,
            )

            current_tokens = 0
            for doc in sorted_src_docs:
                dt = doc_tokens.get(doc.id, 0)
                if current_tokens + dt <= max_source_tokens or current_tokens == 0:
                    kept_docs.append(doc)
                    current_tokens += dt
                else:
                    balanced_out_docs.append(doc)
                    removals_by_source[src_id] = removals_by_source.get(src_id, 0) + 1

        after_conc = calculate_concentration_metrics(kept_docs, doc_tokens, self.category_targets)

        return BalancingResult(
            kept_documents=kept_docs,
            balanced_out_documents=balanced_out_docs,
            concentration_before=before_conc,
            concentration_after=after_conc,
            removals_by_source=removals_by_source,
        )
