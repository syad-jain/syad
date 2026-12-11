"""
syad_core.py — Reference Epistemic Control Plane for CQMS (Phase 2 Prototype)
Requires: Python 3.10+, pydantic>=2.0
"""

from __future__ import annotations

import hashlib
import json
import math
from datetime import datetime, timezone
from enum import Enum
from typing import Dict, List, Optional, Set, Tuple
from pydantic import BaseModel, ConfigDict, Field, model_validator


# ---------------------------------------------------------------------------
# 1. Controlled Vocabularies & Epistemic States
# ---------------------------------------------------------------------------

class Polarity(str, Enum):
    AFFIRM = "+"
    DENY = "-"


class StandpointStatus(str, Enum):
    ADMITTED = "Admitted"
    PROVISIONAL = "Provisional"
    REJECTED = "Rejected"


class TransformationClass(str, Enum):
    PRE_REGISTERED = "pre_registered"
    EXPLORATORY = "exploratory"
    INDEPENDENTLY_VALIDATED = "independently_validated"
    ANALYTICAL_FILTER = "analytical_filter"


class TriageVerdict(str, Enum):
    NO_DIRECT_CONFLICT = "No direct conflict"
    NOT_COMPARABLE = "Not comparable"
    UNDETERMINED = "Undetermined"
    COMPATIBLE_WITHIN_TOLERANCE = "Compatible within tolerance"
    CONFLICT_CANDIDATE = "Conflict candidate"
    EXPRESSIVE_BOUNDARY = "Expressive boundary (B4)"


class BhangaMode(str, Enum):
    B1 = "B1: syad-asti"
    B2 = "B2: syad-nasti"
    B3 = "B3: syad-asti-nasti"
    B4 = "B4: syad-avaktavya"
    B5 = "B5: syad-asti-avaktavya"
    B6 = "B6: syad-nasti-avaktavya"
    B7 = "B7: syad-asti-nasti-avaktavya"


# ---------------------------------------------------------------------------
# 2. Immutable Canonical Assertion Models (frozen=True)
# ---------------------------------------------------------------------------

class Estimand(BaseModel):
    """Structured scientific target inspired by ICH E9(R1)."""
    model_config = ConfigDict(frozen=True)

    treatment: str
    target_population: str
    endpoint: str
    intercurrent_event_strategy: str = "treatment_policy"
    summary_measure: str = "mean_percent_change"


class SignedClaim(BaseModel):
    """π = (p, pol): Canonical estimand/proposition separated from polarity."""
    model_config = ConfigDict(frozen=True)

    estimand: Estimand
    threshold_rule: str
    polarity: Polarity


class Context(BaseModel):
    """κ: Typed contextual bounds (TS 1.8), strictly separated from analytical standpoint."""
    model_config = ConfigDict(frozen=True)

    kshetra_location: Optional[str] = None       # Exact site / lab / clinic
    sparsana_extent: Optional[str] = None        # Cohort / spatial support
    kala_timepoint: Optional[str] = None         # Reference timepoint (e.g., "Day 7")
    antara_duration: Optional[str] = None        # Observation window
    bhava_regime: Optional[str] = None           # Species, dosage, study design (e.g., "Phase I, 10mg/kg")
    mana_assay_model: Optional[str] = None       # Instrument / assay / statistical model


class Standpoint(BaseModel):
    """ν (Naya): Analytical perspective (e.g., intention_to_treat, per_protocol), NOT study stage."""
    model_config = ConfigDict(frozen=True)

    name: str
    analytical_basis: str
    pre_registered: bool = False
    has_traceable_evidence: bool = True
    is_reproducible: bool = True
    applied_consistently: bool = True


class Evidence(BaseModel):
    """μ (Pramana): Immutable empirical measurement & provenance."""
    model_config = ConfigDict(frozen=True)

    source_id: str
    estimate_theta: Optional[float] = None       # Point estimate θ
    std_error: Optional[float] = None            # Standard error SE(θ)
    sample_size: Optional[int] = None
    units: str = "percent"
    assay_id: Optional[str] = None
    exceeds_resolution_boundary: bool = False    # True only for genuine B4 resolution limits


class SyadVakya(BaseModel):
    """
    Canonical immutable assertion σ = (δ, π, κ, ν, μ).
    Derived classifications (β) and conflict verdicts live OUTSIDE this frozen record.
    """
    model_config = ConfigDict(frozen=True)

    dravya_id: str = Field(..., description="δ: Persistent entity / drug / material identity")
    paryaya_claim: SignedClaim = Field(..., description="π: Canonical estimand + polarity")
    kshetra_kala_bhava: Context = Field(..., description="κ: Typed space, time, regime, assay bounds")
    naya_standpoint: Standpoint = Field(..., description="ν: Analytical standpoint")
    pramana_evidence: Evidence = Field(..., description="μ: Immutable evidence & provenance")
    assertion_id: str = ""

    @model_validator(mode="after")
    def _compute_content_hash(self) -> "SyadVakya":
        if not self.assertion_id:
            payload = self.model_dump(exclude={"assertion_id"}, mode="json")
            digest = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:16]
            object.__setattr__(self, "assertion_id", f"syad-{digest}")
        return self


# ---------------------------------------------------------------------------
# 3. Versioned Governing Protocol (Π)
# ---------------------------------------------------------------------------

class Protocol(BaseModel):
    """Versioned, deterministic governance policy Π."""
    model_config = ConfigDict(frozen=True)

    protocol_id: str
    version: str
    admitted_standpoints: Set[str]
    equivalence_margin_eps: float = 10.0         # Practical equivalence margin ε
    pairwise_conversion_tolerance: float = 0.015 # 1.5% max pairwise conversion error
    z_alpha_95: float = 1.96                     # 95% CI multiplier (difference test)
    z_tost_90: float = 1.645                     # 90% CI multiplier (TOST equivalence at α=0.05)
    # Directed/undirected pairwise assay conversion errors: {(assayA, assayB): error_fraction}
    assay_conversion_errors: Dict[Tuple[str, str], float] = Field(default_factory=dict)

    def lookup_conversion_error(self, a1: str, a2: str) -> Optional[float]:
        if a1 == a2:
            return 0.0
        if (a1, a2) in self.assay_conversion_errors:
            return self.assay_conversion_errors[(a1, a2)]
        if (a2, a1) in self.assay_conversion_errors:
            return self.assay_conversion_errors[(a2, a1)]
        return None


# ---------------------------------------------------------------------------
# 4. Derived Adjudication & Append-Only Transformation Records
# ---------------------------------------------------------------------------

class AdjudicationRecord(BaseModel):
    """Derived pairwise conflict verdict — kept strictly separate from frozen SyadVakya."""
    model_config = ConfigDict(frozen=True)

    assertion_a_id: str
    assertion_b_id: str
    protocol_version: str
    standpoint_statuses: Tuple[StandpointStatus, StandpointStatus]
    instance_overlap: str                        # "Overlapping" | "Disjoint" | "Undetermined"
    estimand_aligned: bool
    commensurable: Optional[bool]
    delta_12: Optional[float] = None
    ci_95_diff: Optional[Tuple[float, float]] = None
    tost_90_ci: Optional[Tuple[float, float]] = None
    verdict: TriageVerdict
    derived_bhanga: Optional[BhangaMode] = None
    rationale: str


class ContextTransformation(BaseModel):
    """Authorized transformation T_Π(σ_i, κ_i -> κ_j, Δ) -> σ_j."""
    model_config = ConfigDict(frozen=True)

    parent_assertion_id: str
    child_assertion_id: str
    transformation_class: TransformationClass
    actor: str
    changed_fields: List[str]
    standpoint_status: StandpointStatus
    warrant_preserved: bool
    timestamp_utc: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    rationale: str


# ---------------------------------------------------------------------------
# 5. Core CQMS Adjudication Engine & Epistemic Control Plane
# ---------------------------------------------------------------------------

class EpistemicLedger:
    """
    Append-only Scientific Epistemic Control Plane.
    Guarantees Invariants 8 & 9: raw assertions and confirmatory conflicts
    are never overwritten or retroactively erased by exploratory qualifications.
    """

    def __init__(self, protocol: Protocol):
        self.protocol = protocol
        self._assertions: Dict[str, SyadVakya] = {}
        self._adjudications: List[AdjudicationRecord] = []
        self._transformations: List[ContextTransformation] = []

    def register(self, assertion: SyadVakya) -> str:
        self._assertions[assertion.assertion_id] = assertion
        return assertion.assertion_id

    @property
    def adjudications(self) -> Tuple[AdjudicationRecord, ...]:
        return tuple(self._adjudications)

    @property
    def transformations(self) -> Tuple[ContextTransformation, ...]:
        return tuple(self._transformations)

    # --- Stage 1: Standpoint Admissibility (Sādhu_Π / Adm) ---
    def evaluate_standpoint(self, standpoint: Standpoint) -> StandpointStatus:
        # Non-waivable structural/methodological checks
        if not standpoint.has_traceable_evidence or not standpoint.applied_consistently:
            return StandpointStatus.REJECTED
        if standpoint.name in self.protocol.admitted_standpoints and standpoint.pre_registered:
            return StandpointStatus.ADMITTED
        if standpoint.is_reproducible:
            return StandpointStatus.PROVISIONAL
        return StandpointStatus.REJECTED

    # --- Stage 2a: Instance-Level Overlap (Ω_12) ---
    @staticmethod
    def check_instance_overlap(c1: Context, c2: Context) -> str:
        required_pairs = [
            (c1.kshetra_location, c2.kshetra_location),
            (c1.kala_timepoint, c2.kala_timepoint),
            (c1.bhava_regime, c2.bhava_regime),
        ]
        if any(a is None or b is None for a, b in required_pairs):
            return "Undetermined"
        if all(a == b for a, b in required_pairs):
            return "Overlapping"
        return "Disjoint"

    # --- Stage 2b: Estimand-Level Alignment (Align_Π) ---
    @staticmethod
    def check_estimand_alignment(s1: SyadVakya, s2: SyadVakya) -> bool:
        if s1.dravya_id != s2.dravya_id:
            return False
        e1 = s1.paryaya_claim.estimand
        e2 = s2.paryaya_claim.estimand
        return (
            e1 == e2
            and s1.kshetra_kala_bhava.bhava_regime == s2.kshetra_kala_bhava.bhava_regime
            and s1.kshetra_kala_bhava.kala_timepoint == s2.kshetra_kala_bhava.kala_timepoint
        )

    # --- Stage 3: Non-Transitive Commensurability (Tulya_Π / Comp) ---
    def check_commensurability(self, e1: Evidence, e2: Evidence) -> Optional[bool]:
        if e1.units != e2.units:
            return False
        if e1.assay_id is None or e2.assay_id is None:
            return None  # Undetermined
        err = self.protocol.lookup_conversion_error(e1.assay_id, e2.assay_id)
        if err is None:
            return False
        return err <= self.protocol.pairwise_conversion_tolerance

    # --- Stages 1–5: Full Pairwise Adjudication ---
    def adjudicate(
        self,
        s1: SyadVakya,
        s2: SyadVakya,
        covariance: float = 0.0,
    ) -> AdjudicationRecord:
        self.register(s1)
        self.register(s2)

        st1 = self.evaluate_standpoint(s1.naya_standpoint)
        st2 = self.evaluate_standpoint(s2.naya_standpoint)

        # Missing core context check
        overlap = self.check_instance_overlap(s1.kshetra_kala_bhava, s2.kshetra_kala_bhava)
        aligned = self.check_estimand_alignment(s1, s2)

        if overlap == "Undetermined" and not aligned:
            rec = AdjudicationRecord(
                assertion_a_id=s1.assertion_id,
                assertion_b_id=s2.assertion_id,
                protocol_version=self.protocol.version,
                standpoint_statuses=(st1, st2),
                instance_overlap=overlap,
                estimand_aligned=False,
                commensurable=None,
                verdict=TriageVerdict.UNDETERMINED,
                rationale="Missing required context metadata; never silently treated as Disjoint.",
            )
            self._adjudications.append(rec)
            return rec

        # Disjoint scopes and distinct estimands -> No direct conflict (B3 synthesis)
        if overlap == "Disjoint" and not aligned:
            bhanga = (
                BhangaMode.B3
                if s1.paryaya_claim.polarity != s2.paryaya_claim.polarity
                else (BhangaMode.B1 if s1.paryaya_claim.polarity == Polarity.AFFIRM else BhangaMode.B2)
            )
            rec = AdjudicationRecord(
                assertion_a_id=s1.assertion_id,
                assertion_b_id=s2.assertion_id,
                protocol_version=self.protocol.version,
                standpoint_statuses=(st1, st2),
                instance_overlap=overlap,
                estimand_aligned=False,
                commensurable=None,
                verdict=TriageVerdict.NO_DIRECT_CONFLICT,
                derived_bhanga=bhanga,
                rationale="Disjoint physical contexts and distinct target estimands.",
            )
            self._adjudications.append(rec)
            return rec

        # Stage 3: Non-transitive commensurability
        comm = self.check_commensurability(s1.pramana_evidence, s2.pramana_evidence)
        if comm is None:
            rec = AdjudicationRecord(
                assertion_a_id=s1.assertion_id,
                assertion_b_id=s2.assertion_id,
                protocol_version=self.protocol.version,
                standpoint_statuses=(st1, st2),
                instance_overlap=overlap,
                estimand_aligned=aligned,
                commensurable=None,
                verdict=TriageVerdict.UNDETERMINED,
                rationale="Missing assay/instrument metadata prevents commensurability check.",
            )
            self._adjudications.append(rec)
            return rec

        if comm is False:
            rec = AdjudicationRecord(
                assertion_a_id=s1.assertion_id,
                assertion_b_id=s2.assertion_id,
                protocol_version=self.protocol.version,
                standpoint_statuses=(st1, st2),
                instance_overlap=overlap,
                estimand_aligned=aligned,
                commensurable=False,
                verdict=TriageVerdict.NOT_COMPARABLE,
                rationale="Assays or units fail pairwise commensurability under protocol tolerance.",
            )
            self._adjudications.append(rec)
            return rec

        # Expressive / observational resolution boundary check (strict B4)
        if s1.pramana_evidence.exceeds_resolution_boundary or s2.pramana_evidence.exceeds_resolution_boundary:
            rec = AdjudicationRecord(
                assertion_a_id=s1.assertion_id,
                assertion_b_id=s2.assertion_id,
                protocol_version=self.protocol.version,
                standpoint_statuses=(st1, st2),
                instance_overlap=overlap,
                estimand_aligned=aligned,
                commensurable=True,
                verdict=TriageVerdict.EXPRESSIVE_BOUNDARY,
                derived_bhanga=BhangaMode.B4,
                rationale="Simultaneous determination exceeds observational/specification resolution.",
            )
            self._adjudications.append(rec)
            return rec

        # Stage 4 & 5: Difference-of-Estimates (Δ_12) & TOST Equivalence Test
        e1, e2 = s1.pramana_evidence, s2.pramana_evidence
        if e1.estimate_theta is None or e2.estimate_theta is None or e1.std_error is None or e2.std_error is None:
            rec = AdjudicationRecord(
                assertion_a_id=s1.assertion_id,
                assertion_b_id=s2.assertion_id,
                protocol_version=self.protocol.version,
                standpoint_statuses=(st1, st2),
                instance_overlap=overlap,
                estimand_aligned=aligned,
                commensurable=True,
                verdict=TriageVerdict.UNDETERMINED,
                rationale="Quantitative estimate or standard error missing.",
            )
            self._adjudications.append(rec)
            return rec

        delta = e1.estimate_theta - e2.estimate_theta
        var_diff = (e1.std_error ** 2) + (e2.std_error ** 2) - (2.0 * covariance)
        if var_diff < 0:
            raise ValueError("Invalid covariance: resulting variance of difference is negative.")
        se_diff = math.sqrt(var_diff)

        ci_95 = (round(delta - self.protocol.z_alpha_95 * se_diff, 3),
                 round(delta + self.protocol.z_alpha_95 * se_diff, 3))
        tost_90 = (round(delta - self.protocol.z_tost_90 * se_diff, 3),
                   round(delta + self.protocol.z_tost_90 * se_diff, 3))
        eps = self.protocol.equivalence_margin_eps

        # 1) TOST equivalence: entire 90% CI of difference lies inside [-ε, +ε]
        if tost_90[0] >= -eps and tost_90[1] <= eps:
            bhanga = BhangaMode.B1 if s1.paryaya_claim.polarity == Polarity.AFFIRM else BhangaMode.B2
            verdict = TriageVerdict.COMPATIBLE_WITHIN_TOLERANCE
            rationale = f"TOST equivalence established: 90% CI {tost_90} lies within ±{eps}."
        # 2) Statistically & practically incompatible: 95% CI excludes 0 and |Δ| > ε
        elif (ci_95[0] > 0 or ci_95[1] < 0) and abs(delta) > eps:
            verdict = TriageVerdict.CONFLICT_CANDIDATE
            bhanga = None  # Empirical conflict is kept distinct from B3/B4
            rationale = (
                f"Unexplained cross-study conflict candidate: Δ12={delta:.2f}, "
                f"95% CI {ci_95} excludes 0 and exceeds margin ±{eps}."
            )
        # 3) Noisy / inconclusive: neither equivalence nor conflict established
        else:
            verdict = TriageVerdict.UNDETERMINED
            bhanga = None
            rationale = (
                f"Insufficient precision: Δ12={delta:.2f}, 90% CI {tost_90} fails TOST ±{eps} "
                f"without establishing a conflict."
            )

        rec = AdjudicationRecord(
            assertion_a_id=s1.assertion_id,
            assertion_b_id=s2.assertion_id,
            protocol_version=self.protocol.version,
            standpoint_statuses=(st1, st2),
            instance_overlap=overlap,
            estimand_aligned=aligned,
            commensurable=True,
            delta_12=round(delta, 3),
            ci_95_diff=ci_95,
            tost_90_ci=tost_90,
            verdict=verdict,
            derived_bhanga=bhanga,
            rationale=rationale,
        )
        self._adjudications.append(rec)
        return rec

    # --- Authorized Context Transformation (T_Π) & Anti-Laundering Gate ---
    def apply_transformation(
        self,
        parent: SyadVakya,
        new_context: Context,
        new_standpoint: Standpoint,
        transformation_class: TransformationClass,
        actor: str,
        rationale: str,
        explicit_preservation_proof: bool = False,
    ) -> Tuple[SyadVakya, ContextTransformation]:
        """
        Creates a new child assertion branch without mutating `parent` or erasing
        any prior ConflictCandidate in `_adjudications`.
        """
        self.register(parent)
        st_status = self.evaluate_standpoint(new_standpoint)

        # Identify changed context fields for immutable audit log Δ
        old_d = parent.kshetra_kala_bhava.model_dump()
        new_d = new_context.model_dump()
        changed = [k for k in old_d if old_d[k] != new_d[k]]
        if parent.naya_standpoint != new_standpoint:
            changed.append("naya_standpoint")

        # Invariant 6: Warrant never transfers automatically across contexts
        warrant_preserved = (
            explicit_preservation_proof
            and st_status == StandpointStatus.ADMITTED
            and transformation_class in {
                TransformationClass.PRE_REGISTERED,
                TransformationClass.INDEPENDENTLY_VALIDATED,
            }
        )

        child = SyadVakya(
            dravya_id=parent.dravya_id,
            paryaya_claim=parent.paryaya_claim,
            kshetra_kala_bhava=new_context,
            naya_standpoint=new_standpoint,
            pramana_evidence=parent.pramana_evidence,
        )
        self.register(child)

        tx = ContextTransformation(
            parent_assertion_id=parent.assertion_id,
            child_assertion_id=child.assertion_id,
            transformation_class=transformation_class,
            actor=actor,
            changed_fields=changed,
            standpoint_status=st_status,
            warrant_preserved=warrant_preserved,
            rationale=rationale,
        )
        self._transformations.append(tx)
        return child, tx