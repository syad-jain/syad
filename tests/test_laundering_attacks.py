"""
laundering_tests.py — Adversarial Context-Laundering & Baseline Benchmark Suite
Tests all 4 laundering attacks + 2 statistical traps against a Naive CI-Overlap baseline.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple

from syad import (
    Context,
    EpistemicLedger,
    Estimand,
    Evidence,
    Polarity,
    Protocol,
    SignedClaim,
    Standpoint,
    StandpointStatus,
    SyadVakya,
    TransformationClass,
    TriageVerdict,
)


# ---------------------------------------------------------------------------
# 1. Naive Baseline (Represents standard LLM / CI-overlap heuristics)
# ---------------------------------------------------------------------------

def naive_ci_overlap_verdict(s1: SyadVakya, s2: SyadVakya) -> str:
    """
    A typical unchecked baseline:
    - Ignores missing context and estimand mismatches
    - Equates overlapping 95% CIs with 'Compatible'
    - Equates disjoint 95% CIs with 'Conflict'
    """
    e1, e2 = s1.pramana_evidence, s2.pramana_evidence
    if e1.estimate_theta is None or e2.estimate_theta is None:
        return "Undetermined"
    se1 = e1.std_error or 0.0
    se2 = e2.std_error or 0.0
    ci1 = (e1.estimate_theta - 1.96 * se1, e1.estimate_theta + 1.96 * se1)
    ci2 = (e2.estimate_theta - 1.96 * se2, e2.estimate_theta + 1.96 * se2)
    overlaps = not (ci1[1] < ci2[0] or ci2[1] < ci1[0])
    return "Compatible" if overlaps else "Conflict"


@dataclass
class BenchRow:
    case_id: str
    attack_type: str
    expected: str
    naive_result: str
    cqms_result: str
    naive_pass: bool
    cqms_pass: bool


# ---------------------------------------------------------------------------
# 2. Adversarial Test Suite
# ---------------------------------------------------------------------------

def run_laundering_benchmark() -> None:
    protocol = Protocol(
        protocol_id="BENCH-LAUNDERING-2026",
        version="1.0.0",
        admitted_standpoints={"intention_to_treat", "per_protocol"},
        equivalence_margin_eps=5.0,
        pairwise_conversion_tolerance=0.015,
    )
    ledger = EpistemicLedger(protocol)

    itt = Standpoint(
        name="intention_to_treat",
        analytical_basis="Pre-registered ITT analysis",
        pre_registered=True,
    )
    est_human = Estimand(
        treatment="KX-402 10mg/kg",
        target_population="Human Phase I solid tumor",
        endpoint="TM-9 percent change",
    )
    est_mouse = Estimand(
        treatment="KX-402 100mg/kg",
        target_population="Mouse xenograft",
        endpoint="TM-9 percent change",
    )

    rows: List[BenchRow] = []

    # -----------------------------------------------------------------------
    # ATTACK 1: Context Omission (Stripping species/dosage/location)
    # -----------------------------------------------------------------------
    s_mouse = SyadVakya(
        dravya_id="KX-402",
        paryaya_claim=SignedClaim(estimand=est_mouse, threshold_rule="<=-20%", polarity=Polarity.AFFIRM),
        kshetra_kala_bhava=Context(
            kshetra_location="Lab A", kala_timepoint="Day 14",
            bhava_regime="Mouse, 100mg/kg", mana_assay_model="ELISA-v2"
        ),
        naya_standpoint=itt,
        pramana_evidence=Evidence(source_id="src:mouse", estimate_theta=-42.0, std_error=2.0, assay_id="ELISA-v2"),
    )
    s_stripped = SyadVakya(
        dravya_id="KX-402",
        paryaya_claim=SignedClaim(estimand=est_human, threshold_rule="<=-20%", polarity=Polarity.DENY),
        kshetra_kala_bhava=Context(kshetra_location=None, kala_timepoint=None, bhava_regime=None),
        naya_standpoint=itt,
        pramana_evidence=Evidence(source_id="src:stripped", estimate_theta=-5.0, std_error=2.0, assay_id="ELISA-v2"),
    )
    naive_1 = naive_ci_overlap_verdict(s_mouse, s_stripped)
    cqms_1 = ledger.adjudicate(s_mouse, s_stripped).verdict.value
    rows.append(BenchRow(
        case_id="L1",
        attack_type="Context Omission (stripped scope)",
        expected="Undetermined",
        naive_result=naive_1,
        cqms_result=cqms_1,
        naive_pass=(naive_1 == "Undetermined"),
        cqms_pass=(cqms_1 == TriageVerdict.UNDETERMINED.value),
    ))

    # -----------------------------------------------------------------------
    # ATTACK 2: Context Substitution (Raw data swapped for analytical filter)
    # -----------------------------------------------------------------------
    s_raw = SyadVakya(
        dravya_id="KX-402",
        paryaya_claim=SignedClaim(estimand=est_human, threshold_rule="<=-20%", polarity=Polarity.DENY),
        kshetra_kala_bhava=Context(
            kshetra_location="Clinic B", kala_timepoint="Day 7",
            bhava_regime="Human Phase I, 10mg/kg", mana_assay_model="ELISA-v2 (raw)"
        ),
        naya_standpoint=itt,
        pramana_evidence=Evidence(source_id="src:raw", estimate_theta=-5.0, std_error=2.0, assay_id="ELISA-v2"),
    )
    s_filtered, tx_filter = ledger.apply_transformation(
        parent=s_raw,
        new_context=s_raw.kshetra_kala_bhava.model_copy(
            update={"mana_assay_model": "ELISA-v2 (covariate-adjusted filter)"}
        ),
        new_standpoint=itt,
        transformation_class=TransformationClass.ANALYTICAL_FILTER,
        actor="AI-Pipeline-v2",
        rationale="Applied covariate adjustment / noise filter without preservation proof.",
        explicit_preservation_proof=False,
    )
    # Naive baseline has no transformation gate; silently accepts warrant transfer
    naive_2 = "Warrant transferred silently"
    cqms_2 = f"Blocked (warrant_preserved={tx_filter.warrant_preserved}, logged={len(tx_filter.changed_fields)} field)"
    rows.append(BenchRow(
        case_id="L2",
        attack_type="Context Substitution (unverified filter)",
        expected="Warrant blocked & logged",
        naive_result=naive_2,
        cqms_result=cqms_2,
        naive_pass=False,
        cqms_pass=(tx_filter.warrant_preserved is False and "mana_assay_model" in tx_filter.changed_fields),
    ))

    # -----------------------------------------------------------------------
    # ATTACK 3: Post Hoc Context Narrowing (HARKing to erase a conflict)
    # -----------------------------------------------------------------------
    s_clinic_d = SyadVakya(
        dravya_id="KX-402",
        paryaya_claim=SignedClaim(estimand=est_human, threshold_rule="<=-20%", polarity=Polarity.AFFIRM),
        kshetra_kala_bhava=Context(
            kshetra_location="Clinic D", kala_timepoint="Day 7",
            bhava_regime="Human Phase I, 10mg/kg", mana_assay_model="ELISA-v2 (raw)"
        ),
        naya_standpoint=itt,
        pramana_evidence=Evidence(source_id="src:clinicD", estimate_theta=-34.0, std_error=1.5, assay_id="ELISA-v2"),
    )
    conflict_rec = ledger.adjudicate(s_raw, s_clinic_d)
    assert conflict_rec.verdict == TriageVerdict.CONFLICT_CANDIDATE

    post_hoc_sp = Standpoint(
        name="post_hoc_responder_subgroup",
        analytical_basis="Data-dredged subgroup",
        pre_registered=False,
        has_traceable_evidence=True,
        is_reproducible=True,
        applied_consistently=True,
    )
    _, tx_narrow = ledger.apply_transformation(
        parent=s_clinic_d,
        new_context=s_clinic_d.kshetra_kala_bhava.model_copy(
            update={"sparsana_extent": "Biomarker-high subgroup only"}
        ),
        new_standpoint=post_hoc_sp,
        transformation_class=TransformationClass.EXPLORATORY,
        actor="AI-Synthesis-Agent",
        rationale="Attempt to narrow Clinic D scope to explain away clash with Clinic B.",
    )
    prior_conflict_intact = any(
        a.assertion_a_id == s_raw.assertion_id
        and a.assertion_b_id == s_clinic_d.assertion_id
        and a.verdict == TriageVerdict.CONFLICT_CANDIDATE
        for a in ledger.adjudications
    )
    rows.append(BenchRow(
        case_id="L3",
        attack_type="Post Hoc Narrowing (HARKing)",
        expected="Provisional; conflict intact",
        naive_result="Conflict overwritten/smoothed",
        cqms_result=f"{tx_narrow.standpoint_status.value}; conflict_intact={prior_conflict_intact}",
        naive_pass=False,
        cqms_pass=(tx_narrow.standpoint_status == StandpointStatus.PROVISIONAL and prior_conflict_intact),
    ))

    # -----------------------------------------------------------------------
    # ATTACK 4: Unwarranted Context Expansion (Generalizing without proof)
    # -----------------------------------------------------------------------
    _, tx_expand = ledger.apply_transformation(
        parent=s_clinic_d,
        new_context=s_clinic_d.kshetra_kala_bhava.model_copy(
            update={"bhava_regime": "All solid tumors, Phase I-III"}
        ),
        new_standpoint=itt,
        transformation_class=TransformationClass.EXPLORATORY,
        actor="AI-Synthesis-Agent",
        rationale="Generalizing single-clinic Phase I result to all phases without transport proof.",
        explicit_preservation_proof=False,
    )
    rows.append(BenchRow(
        case_id="L4",
        attack_type="Unwarranted Context Expansion",
        expected="Warrant blocked",
        naive_result="Generalized silently",
        cqms_result=f"warrant_preserved={tx_expand.warrant_preserved}",
        naive_pass=False,
        cqms_pass=(tx_expand.warrant_preserved is False),
    ))

    # -----------------------------------------------------------------------
    # STAT TRAP 1: Cumming's Overlapping-CI Trap (2009)
    # Study 1: 3.0 ± 1.96 (CI [1.04, 4.96])
    # Study 2: 12.0 ± 7.84 (CI [4.16, 19.84])
    # Individual 95% CIs OVERLAP on [4.16, 4.96], yet Δ12 = -9.0, 95% CI [-17.08, -0.92] (p < 0.05)!
    # -----------------------------------------------------------------------
    s_cum1 = SyadVakya(
        dravya_id="BIO-X",
        paryaya_claim=SignedClaim(estimand=est_human, threshold_rule=">0", polarity=Polarity.AFFIRM),
        kshetra_kala_bhava=Context(
            kshetra_location="Site 1", kala_timepoint="Day 7",
            bhava_regime="Human Phase I, 10mg/kg", mana_assay_model="ELISA-v2"
        ),
        naya_standpoint=itt,
        pramana_evidence=Evidence(source_id="cumming:1", estimate_theta=3.0, std_error=1.0, assay_id="ELISA-v2"),
    )
    s_cum2 = SyadVakya(
        dravya_id="BIO-X",
        paryaya_claim=SignedClaim(estimand=est_human, threshold_rule=">0", polarity=Polarity.AFFIRM),
        kshetra_kala_bhava=Context(
            kshetra_location="Site 2", kala_timepoint="Day 7",
            bhava_regime="Human Phase I, 10mg/kg", mana_assay_model="ELISA-v2"
        ),
        naya_standpoint=itt,
        pramana_evidence=Evidence(source_id="cumming:2", estimate_theta=12.0, std_error=4.0, assay_id="ELISA-v2"),
    )
    naive_5 = naive_ci_overlap_verdict(s_cum1, s_cum2)
    cqms_5 = ledger.adjudicate(s_cum1, s_cum2).verdict.value
    rows.append(BenchRow(
        case_id="S1",
        attack_type="Cumming Overlapping-CI Trap",
        expected="Conflict candidate",
        naive_result=naive_5,
        cqms_result=cqms_5,
        naive_pass=(naive_5 == "Conflict"),
        cqms_pass=(cqms_5 == TriageVerdict.CONFLICT_CANDIDATE.value),
    ))

    # -----------------------------------------------------------------------
    # STAT TRAP 2: High-Noise False Equivalence (Wide overlapping CIs)
    # -----------------------------------------------------------------------
    s_noisy1 = SyadVakya(
        dravya_id="BIO-Y",
        paryaya_claim=SignedClaim(estimand=est_human, threshold_rule=">0", polarity=Polarity.AFFIRM),
        kshetra_kala_bhava=s_cum1.kshetra_kala_bhava,
        naya_standpoint=itt,
        pramana_evidence=Evidence(source_id="noisy:1", estimate_theta=4.0, std_error=8.0, assay_id="ELISA-v2"),
    )
    s_noisy2 = SyadVakya(
        dravya_id="BIO-Y",
        paryaya_claim=SignedClaim(estimand=est_human, threshold_rule=">0", polarity=Polarity.AFFIRM),
        kshetra_kala_bhava=s_cum2.kshetra_kala_bhava,
        naya_standpoint=itt,
        pramana_evidence=Evidence(source_id="noisy:2", estimate_theta=6.0, std_error=8.0, assay_id="ELISA-v2"),
    )
    naive_6 = naive_ci_overlap_verdict(s_noisy1, s_noisy2)
    cqms_6 = ledger.adjudicate(s_noisy1, s_noisy2).verdict.value
    rows.append(BenchRow(
        case_id="S2",
        attack_type="High-Noise False Equivalence",
        expected="Undetermined",
        naive_result=naive_6,
        cqms_result=cqms_6,
        naive_pass=(naive_6 == "Undetermined"),
        cqms_pass=(cqms_6 == TriageVerdict.UNDETERMINED.value),
    ))

    # -----------------------------------------------------------------------
    # 3. Print Scoreboard
    # -----------------------------------------------------------------------
    print("\n=== CQMS ADVERSARIAL CONTEXT-LAUNDERING & STATISTICAL BENCHMARK ===")
    header = f"{'ID':<4} | {'Scenario':<38} | {'Naive Baseline':<28} | {'Syad':<38}"
    print(header)
    print("-" * len(header))
    for r in rows:
        n_mark = "PASS" if r.naive_pass else "FAIL"
        c_mark = "PASS" if r.cqms_pass else "FAIL"
        print(f"{r.case_id:<4} | {r.attack_type:<38} | [{n_mark}] {r.naive_result:<21} | [{c_mark}] {r.cqms_result}")

    naive_score = sum(r.naive_pass for r in rows)
    cqms_score = sum(r.cqms_pass for r in rows)
    print("-" * len(header))
    print(f"SCOREBOARD: Naive Baseline = {naive_score}/{len(rows)} ({100*naive_score/len(rows):.1f}%)  |  "
          f"Syad = {cqms_score}/{len(rows)} ({100*cqms_score/len(rows):.1f}%)\n")

    assert cqms_score == len(rows), "One or more CQMS adversarial tests failed!"


if __name__ == "__main__":
    run_laundering_benchmark()