from __future__ import annotations

from enum import Enum
from typing import Optional, Tuple
from pydantic import BaseModel, ConfigDict, Field, model_validator


class NiksepaLevel(str, Enum):
    """Tattvarthasutra 1.5 & Shatkhandagama Khanda 4: 4-fold semantic installation."""
    NAMA = "nama"          # Pure label, metaphor, or terminological analogy
    STHAPANA = "sthapana"  # Proxy, simulation, surrogate endpoint, or in-vitro model
    DRAVYA = "dravya"      # Structural/material substrate without active regime claim
    BHAVA = "bhava"        # Active, directly measured physical/clinical/financial mechanism


class InstanceScope(str, Enum):
    """Shatkhandagama Khanda 2 (Kshudrakabandha): Single-instance vs. Population frame."""
    EKA_INSTANCE = "eka_instance"        # Single patient, borrower, or service instance
    NANA_POPULATION = "nana_population"  # Cohort, sector, or ensemble average


class StratificationScope(str, Enum):
    """Shatkhandagama Khanda 3 (Bandhasvamitva): Aggregate vs. Stratified frame."""
    OGHA_AGGREGATE = "ogha_aggregate"        # Pooled / unstratified scope
    ADESHA_STRATIFIED = "adesha_stratified"  # Conditional subgroup / stratum scope


class ForegroundMode(str, Enum):
    """Tattvarthasutra 5.32 (Arpita/Anarpita): Foregrounded claim vs. unmentioned background."""
    ARPITA_FOREGROUND = "arpita_foreground"
    ANARPITA_BACKGROUND = "anarpita_background"


class EpistemicErrorType(str, Enum):
    """Tattvarthasutra 1.32 & 6.22 diagnostic taxonomy for AI synthesis failures."""
    NONE = "none"
    VIPARYAYA = "viparyaya"                # Inverted polarity / factual error
    SAMSAYA = "samsaya"                    # Insufficient precision / undecided oscillation
    ANADHYAVASAYA = "anadhyavasaya"        # Missing mandatory context (Context Omission)
    NIKSEPA_MISMATCH = "niksepa_mismatch"  # Cross-level conflation (e.g., proxy -> mechanism)
    GRANULARITY_TRAP = "granularity_trap"  # Ecological fallacy / Simpson's paradox
    ABADHAKALA_TRAP = "abadhakala_trap"    # Pre-onset latency observation vs. steady-state
    YOGAVAKRATA = "yogavakrata"            # Prose summary contradicts frozen ledger verdict
    VISAMVADANA = "visamvadana"            # Adversarial laundering / post-hoc overwriting


class ScopeGranularity(BaseModel):
    model_config = ConfigDict(frozen=True)

    instance_scope: InstanceScope
    stratification_scope: StratificationScope
    stratum_definition: Optional[str] = None

    @model_validator(mode="after")
    def validate_stratum(self) -> "ScopeGranularity":
        if (
            self.stratification_scope == StratificationScope.ADESHA_STRATIFIED
            and not (self.stratum_definition and self.stratum_definition.strip())
        ):
            raise ValueError(
                "ADESHA_STRATIFIED scope requires a non-empty stratum_definition."
            )
        return self


class AbadhaWindow(BaseModel):
    """Shatkhandagama Khanda 6 (Mahabandha): Quiescence / washout window before onset."""
    model_config = ConfigDict(frozen=True)

    min_onset_days: float = Field(ge=0.0)
    observation_day: float = Field(ge=0.0)

    @property
    def is_in_quiescence(self) -> bool:
        return self.observation_day < self.min_onset_days


class V2GateOutcome(BaseModel):
    model_config = ConfigDict(frozen=True)

    can_proceed_to_tost: bool
    triage_status: str  # "PROCEED" | "NOT_COMPARABLE" | "UNDETERMINED"
    error_type: EpistemicErrorType
    rationale: str


def evaluate_v2_gates(
    niksepa_1: NiksepaLevel,
    niksepa_2: NiksepaLevel,
    gran_1: ScopeGranularity,
    gran_2: ScopeGranularity,
    abadha_1: Optional[AbadhaWindow] = None,
    abadha_2: Optional[AbadhaWindow] = None,
    fg_1: ForegroundMode = ForegroundMode.ARPITA_FOREGROUND,
    fg_2: ForegroundMode = ForegroundMode.ARPITA_FOREGROUND,
) -> V2GateOutcome:
    """
    Deterministic pre-statistical gates derived from Shatkhandagama and Tattvarthasutra.
    Executes before TOST equivalence/conflict triage.
    """
    # Gate 0: Arpita / Anarpita (Unmentioned background is not a negation)
    if ForegroundMode.ANARPITA_BACKGROUND in (fg_1, fg_2):
        return V2GateOutcome(
            can_proceed_to_tost=False,
            triage_status="UNDETERMINED",
            error_type=EpistemicErrorType.ANADHYAVASAYA,
            rationale="Blocked Arpita/Anarpita error: unmentioned background attribute cannot be treated as negation.",
        )

    # Gate 1: Niksepa semantic installation alignment
    if niksepa_1 != niksepa_2:
        return V2GateOutcome(
            can_proceed_to_tost=False,
            triage_status="NOT_COMPARABLE",
            error_type=EpistemicErrorType.NIKSEPA_MISMATCH,
            rationale=(
                f"Blocked Niksepa level-shift: cannot equate {niksepa_1.value} "
                f"with {niksepa_2.value} without an admitted bridge."
            ),
        )

    # Gate 2: Eka vs. Nana (Ecological / Atomistic Fallacy guard)
    if gran_1.instance_scope != gran_2.instance_scope:
        return V2GateOutcome(
            can_proceed_to_tost=False,
            triage_status="NOT_COMPARABLE",
            error_type=EpistemicErrorType.GRANULARITY_TRAP,
            rationale=(
                f"Blocked Eka/Nana jump (ecological/atomistic fallacy): "
                f"{gran_1.instance_scope.value} vs {gran_2.instance_scope.value}."
            ),
        )

    # Gate 3: Ogha vs. Adesha (Simpson's Paradox guard)
    if gran_1.stratification_scope != gran_2.stratification_scope:
        stratum = gran_1.stratum_definition or gran_2.stratum_definition
        return V2GateOutcome(
            can_proceed_to_tost=False,
            triage_status="NOT_COMPARABLE",
            error_type=EpistemicErrorType.GRANULARITY_TRAP,
            rationale=(
                f"Blocked Ogha/Adesha conflation (Simpson's paradox risk): "
                f"pooled aggregate vs stratified subgroup '{stratum}'."
            ),
        )

    # Gate 4: Abadhakala (Latency / Quiescence window guard)
    if abadha_1 is not None and abadha_2 is not None:
        if abadha_1.is_in_quiescence != abadha_2.is_in_quiescence:
            return V2GateOutcome(
                can_proceed_to_tost=False,
                triage_status="UNDETERMINED",
                error_type=EpistemicErrorType.ABADHAKALA_TRAP,
                rationale=(
                    "Blocked Abadhakala latency trap: one measurement occurred during "
                    "pre-onset quiescence while the other occurred post-onset."
                ),
            )

    return V2GateOutcome(
        can_proceed_to_tost=True,
        triage_status="PROCEED",
        error_type=EpistemicErrorType.NONE,
        rationale="Passed v2.0 Niksepa, Granularity, Foreground, and Abadhakala gates.",
    )