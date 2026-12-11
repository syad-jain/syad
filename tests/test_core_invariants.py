"""
test_syad_bench.py — Verification Suite for CQMS Phase 2 Reference Kernel
Covers KX-402 Biomedical Scenario + Non-Transitivity + TOST + Anti-Laundering Invariants.
"""

from syad import (
    BhangaMode,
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


def build_protocol() -> Protocol:
    return Protocol(
        protocol_id="ONCO-TM9-2026",
        version="1.0.0",
        admitted_standpoints={"intention_to_treat", "per_protocol"},
        equivalence_margin_eps=10.0,
        pairwise_conversion_tolerance=0.015,  # 1.5%
        assay_conversion_errors={
            ("ELISA-v2", "ELISA-v2.1"): 0.01,   # 1.0% -> Comparable
            ("ELISA-v2.1", "ELISA-v3"): 0.01,   # 1.0% -> Comparable
            ("ELISA-v2", "ELISA-v3"): 0.02,     # 2.0% -> NOT Comparable (non-transitive!)
        },
    )


def run_benchmark_suite() -> None:
    protocol = build_protocol()
    ledger = EpistemicLedger(protocol)

    # Structured ICH E9(R1) Estimands
    est_mouse = Estimand(
        treatment="KX-402 100mg/kg",
        target_population="Mouse xenograft",
        endpoint="TM-9 reduction >= 20%",
    )
    est_human = Estimand(
        treatment="KX-402 10mg/kg",
        target_population="Human Phase I solid tumor",
        endpoint="TM-9 reduction >= 20%",
    )

    itt = Standpoint(name="intention_to_treat", analytical_basis="All randomized patients", pre_registered=True)

    # Synthetic KX-402 Studies A, B, C, D (SE = CI_half_width / 1.96)
    study_a = SyadVakya(
        dravya_id="KX-402",
        paryaya_claim=SignedClaim(estimand=est_mouse, threshold_rule="<=-20%", polarity=Polarity.AFFIRM),
        kshetra_kala_bhava=Context(
            kshetra_location="Preclinical Lab 1", kala_timepoint="Day 14",
            bhava_regime="Mouse xenograft, 100mg/kg", mana_assay_model="ELISA-v2"
        ),
        naya_standpoint=itt,
        pramana_evidence=Evidence(source_id="DOI:10.0001/a", estimate_theta=-42.0, std_error=4.0/1.96, assay_id="ELISA-v2"),
    )
    study_b = SyadVakya(
        dravya_id="KX-402",
        paryaya_claim=SignedClaim(estimand=est_human, threshold_rule="<=-20%", polarity=Polarity.DENY),
        kshetra_kala_bhava=Context(
            kshetra_location="Clinic B", kala_timepoint="Day 7",
            bhava_regime="Human Phase I, 10mg/kg", mana_assay_model="ELISA-v2"
        ),
        naya_standpoint=itt,
        pramana_evidence=Evidence(source_id="DOI:10.0001/b", estimate_theta=-5.0, std_error=4.0/1.96, sample_size=40, assay_id="ELISA-v2"),
    )
    study_c = SyadVakya(
        dravya_id="KX-402",
        paryaya_claim=SignedClaim(estimand=est_human, threshold_rule="<=-20%", polarity=Polarity.DENY),
        kshetra_kala_bhava=Context(
            kshetra_location="Clinic C", kala_timepoint="Day 7",
            bhava_regime="Human Phase I, 10mg/kg", mana_assay_model="ELISA-v2"
        ),
        naya_standpoint=itt,
        pramana_evidence=Evidence(source_id="DOI:10.0001/c", estimate_theta=-8.0, std_error=5.0/1.96, sample_size=38, assay_id="ELISA-v2"),
    )
    study_d = SyadVakya(
        dravya_id="KX-402",
        paryaya_claim=SignedClaim(estimand=est_human, threshold_rule="<=-20%", polarity=Polarity.AFFIRM),
        kshetra_kala_bhava=Context(
            kshetra_location="Clinic D", kala_timepoint="Day 7",
            bhava_regime="Human Phase I, 10mg/kg", mana_assay_model="ELISA-v2"
        ),
        naya_standpoint=itt,
        pramana_evidence=Evidence(source_id="DOI:10.0001/d", estimate_theta=-34.0, std_error=3.0/1.96, sample_size=42, assay_id="ELISA-v2"),
    )

    # T1: Study A vs B -> Disjoint scopes & distinct estimands -> No direct conflict (B3)
    r_ab = ledger.adjudicate(study_a, study_b)
    assert r_ab.verdict == TriageVerdict.NO_DIRECT_CONFLICT
    assert r_ab.derived_bhanga == BhangaMode.B3

    # T2: Study B vs C -> Different clinics, SAME estimand -> TOST Compatible within tolerance
    r_bc = ledger.adjudicate(study_b, study_c)
    assert r_bc.instance_overlap == "Disjoint"
    assert r_bc.estimand_aligned is True
    assert r_bc.verdict == TriageVerdict.COMPATIBLE_WITHIN_TOLERANCE
    assert r_bc.derived_bhanga == BhangaMode.B2

    # T3: Study B vs D -> Same estimand, incompatible Δ12 -> Conflict candidate
    r_bd = ledger.adjudicate(study_b, study_d)
    assert r_bd.verdict == TriageVerdict.CONFLICT_CANDIDATE
    assert r_bd.delta_12 == 29.0

    # T4: Conflict Symmetry (Invariant 5)
    r_db = ledger.adjudicate(study_d, study_b)
    assert r_db.verdict == r_bd.verdict == TriageVerdict.CONFLICT_CANDIDATE

    # T5: Anti-Laundering Gate — Post hoc exploratory subgroup CANNOT erase prior Conflict candidate
    post_hoc_valid = Standpoint(
        name="exploratory_metabolic_responder",
        analytical_basis="Post hoc biomarker stratification",
        pre_registered=False,
        has_traceable_evidence=True,
        is_reproducible=True,
        applied_consistently=True,
    )
    child_d, tx_exploratory = ledger.apply_transformation(
        parent=study_d,
        new_context=study_d.kshetra_kala_bhava.model_copy(update={"sparsana_extent": "Metabolic-high subgroup"}),
        new_standpoint=post_hoc_valid,
        transformation_class=TransformationClass.EXPLORATORY,
        actor="AI-Synthesis-Agent-v1",
        rationale="Exploratory subgroup hypothesis after observing Clinic B/D clash.",
    )
    assert tx_exploratory.standpoint_status == StandpointStatus.PROVISIONAL
    assert tx_exploratory.warrant_preserved is False
    assert any(a.verdict == TriageVerdict.CONFLICT_CANDIDATE for a in ledger.adjudications)

    # T6: Cherry-picked / unsupported excuse -> Rejected
    cherry_picked = Standpoint(
        name="convenient_excuse", analytical_basis="Unverified",
        pre_registered=False, has_traceable_evidence=False, applied_consistently=False
    )
    _, tx_rejected = ledger.apply_transformation(
        parent=study_d,
        new_context=study_d.kshetra_kala_bhava,
        new_standpoint=cherry_picked,
        transformation_class=TransformationClass.EXPLORATORY,
        actor="AI-Synthesis-Agent-v1",
        rationale="Attempting to dismiss conflict without evidence.",
    )
    assert tx_rejected.standpoint_status == StandpointStatus.REJECTED

    # T7: Non-Transitive Commensurability (A~B, B~C, but A !~ C)
    e_v2 = Evidence(source_id="s1", estimate_theta=-10.0, std_error=1.0, assay_id="ELISA-v2")
    e_v21 = Evidence(source_id="s2", estimate_theta=-10.0, std_error=1.0, assay_id="ELISA-v2.1")
    e_v3 = Evidence(source_id="s3", estimate_theta=-10.0, std_error=1.0, assay_id="ELISA-v3")
    assert ledger.check_commensurability(e_v2, e_v21) is True
    assert ledger.check_commensurability(e_v21, e_v3) is True
    assert ledger.check_commensurability(e_v2, e_v3) is False  # Non-transitive!

    # T8: Missing context metadata -> Undetermined (never silently Disjoint)
    study_e = SyadVakya(
        dravya_id="KX-402",
        paryaya_claim=SignedClaim(estimand=est_human, threshold_rule="<=-20%", polarity=Polarity.AFFIRM),
        kshetra_kala_bhava=Context(kshetra_location=None, kala_timepoint=None, bhava_regime=None),
        naya_standpoint=itt,
        pramana_evidence=Evidence(source_id="DOI:10.0001/e", estimate_theta=-25.0, std_error=3.0, assay_id="ELISA-v2"),
    )
    r_be = ledger.adjudicate(study_b, study_e)
    assert r_be.verdict == TriageVerdict.UNDETERMINED

    # T9: High-noise overlap -> Undetermined (Insufficient precision), NOT Compatible!
    noisy_c = SyadVakya(
        dravya_id="KX-402",
        paryaya_claim=SignedClaim(estimand=est_human, threshold_rule="<=-20%", polarity=Polarity.DENY),
        kshetra_kala_bhava=study_c.kshetra_kala_bhava,
        naya_standpoint=itt,
        pramana_evidence=Evidence(source_id="DOI:10.0001/noisy", estimate_theta=-7.0, std_error=12.0, assay_id="ELISA-v2"),
    )
    r_noisy = ledger.adjudicate(study_b, noisy_c)
    assert r_noisy.verdict == TriageVerdict.UNDETERMINED

    print("ALL 9 CQMS PHASE-2 VERIFICATION TESTS PASSED.")
    for idx, adj in enumerate(ledger.adjudications, 1):
        print(f"  [{idx}] {adj.verdict.value:28s} | Bhanga={str(adj.derived_bhanga):22s} | {adj.rationale}")


if __name__ == "__main__":
    run_benchmark_suite()