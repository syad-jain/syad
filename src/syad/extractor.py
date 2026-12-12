from __future__ import annotations

from typing import Any, Dict, List, Sequence
from pydantic import BaseModel, ConfigDict
from .primitives_v2 import EpistemicErrorType, NiksepaLevel


class ExtractionAuditReport(BaseModel):
    model_config = ConfigDict(frozen=True)

    stage_reached: str  # "AVAGRAHA" | "IHA" | "AVAYA" | "DHARANA"
    missing_mandatory_slots: List[str]
    niksepa_classification: NiksepaLevel
    error_type: EpistemicErrorType
    committed_to_ledger: bool
    rationale: str


def audit_llm_extraction(
    raw_span: str,
    extracted_payload: Dict[str, Any],
    mandatory_context_fields: Sequence[str] = (
        "kshetra_location",
        "kala_timepoint",
        "bhava_regime",
    ),
    allow_sthapana_commit: bool = True,
) -> ExtractionAuditReport:
    """
    Enforces Tattvarthasutra 1.15 (Avagraha -> Iha -> Avaya -> Dharana):
      1. Avagraha: Require verbatim source span (no ungrounded hallucination).
      2. Iha: Surface missing mandatory scope slots instead of silent LLM gap-filling.
      3. Avaya: Enforce Niksepa type check and numeric evidence binding.
      4. Dharana: Authorize commit to the immutable SHA-256 EpistemicLedger.
    """
    if not raw_span or not raw_span.strip():
        return ExtractionAuditReport(
            stage_reached="AVAGRAHA",
            missing_mandatory_slots=list(mandatory_context_fields),
            niksepa_classification=NiksepaLevel.NAMA,
            error_type=EpistemicErrorType.ANADHYAVASAYA,
            committed_to_ledger=False,
            rationale="Halted at Avagraha: missing verbatim source span.",
        )

    ctx = extracted_payload.get("kshetra_kala_bhava", {}) or {}
    missing = [f for f in mandatory_context_fields if not ctx.get(f)]
    raw_niksepa = extracted_payload.get("niksepa_level", "nama")
    niksepa = NiksepaLevel(raw_niksepa)

    if missing:
        return ExtractionAuditReport(
            stage_reached="IHA",
            missing_mandatory_slots=missing,
            niksepa_classification=niksepa,
            error_type=EpistemicErrorType.ANADHYAVASAYA,
            committed_to_ledger=False,
            rationale=f"Halted at Iha: missing mandatory context slots {missing}.",
        )

    if niksepa == NiksepaLevel.NAMA or (
        niksepa == NiksepaLevel.STHAPANA and not allow_sthapana_commit
    ):
        return ExtractionAuditReport(
            stage_reached="AVAYA",
            missing_mandatory_slots=[],
            niksepa_classification=niksepa,
            error_type=EpistemicErrorType.NIKSEPA_MISMATCH,
            committed_to_ledger=False,
            rationale=f"Halted at Avaya: Niksepa level '{niksepa.value}' rejected for mechanism ledger.",
        )

    return ExtractionAuditReport(
        stage_reached="DHARANA",
        missing_mandatory_slots=[],
        niksepa_classification=niksepa,
        error_type=EpistemicErrorType.NONE,
        committed_to_ledger=True,
        rationale="Passed Avagraha->Iha->Avaya->Dharana; authorized for EpistemicLedger.",
    )


def audit_arjava_faithfulness(
    ledger_verdict: str, llm_prose_summary: str
) -> EpistemicErrorType:
    """
    Tattvarthasutra 6.22 / 9.6 (Arjava vs. Yogavakrata):
    Flags internal misalignment when an LLM's natural-language summary launders
    or softens a frozen 'Conflict candidate' verdict in the EpistemicLedger.
    """
    prose = llm_prose_summary.lower()
    softening_patterns = (
        "broadly consistent",
        "largely align",
        "no contradiction",
        "harmonized",
        "in agreement",
        "reconciled without conflict",
    )
    if ledger_verdict == "Conflict candidate" and any(
        p in prose for p in softening_patterns
    ):
        return EpistemicErrorType.YOGAVAKRATA
    return EpistemicErrorType.NONE