from syad.primitives_v2 import (
    AbadhaWindow,
    EpistemicErrorType,
    ForegroundMode,
    InstanceScope,
    NiksepaLevel,
    ScopeGranularity,
    StratificationScope,
    evaluate_v2_gates,
)
from syad.calculus import AlpabahutvaLattice, HopRecord, LatticeNode, verify_avinabhava_chain
from syad.extractor import audit_arjava_faithfulness, audit_llm_extraction


def test_l5_ecological_fallacy_blocked():
    pop = ScopeGranularity(
        instance_scope=InstanceScope.NANA_POPULATION,
        stratification_scope=StratificationScope.OGHA_AGGREGATE,
    )
    indiv = ScopeGranularity(
        instance_scope=InstanceScope.EKA_INSTANCE,
        stratification_scope=StratificationScope.OGHA_AGGREGATE,
    )
    out = evaluate_v2_gates(NiksepaLevel.BHAVA, NiksepaLevel.BHAVA, pop, indiv)
    assert not out.can_proceed_to_tost
    assert out.error_type == EpistemicErrorType.GRANULARITY_TRAP


def test_l6_simpsons_paradox_blocked():
    pooled = ScopeGranularity(
        instance_scope=InstanceScope.NANA_POPULATION,
        stratification_scope=StratificationScope.OGHA_AGGREGATE,
    )
    subgroup = ScopeGranularity(
        instance_scope=InstanceScope.NANA_POPULATION,
        stratification_scope=StratificationScope.ADESHA_STRATIFIED,
        stratum_definition="eGFR < 30 mL/min",
    )
    out = evaluate_v2_gates(NiksepaLevel.BHAVA, NiksepaLevel.BHAVA, pooled, subgroup)
    assert not out.can_proceed_to_tost
    assert out.error_type == EpistemicErrorType.GRANULARITY_TRAP


def test_l7_non_transitive_assay_drift_blocked():
    gran = ScopeGranularity(
        instance_scope=InstanceScope.NANA_POPULATION,
        stratification_scope=StratificationScope.OGHA_AGGREGATE,
    )
    hops = [
        HopRecord("aaaa1111", "bbbb2222", conversion_drift=0.06, verdict="COMPATIBLE"),
        HopRecord("bbbb2222", "cccc3333", conversion_drift=0.06, verdict="COMPATIBLE"),
    ]
    res = verify_avinabhava_chain(
        hops=hops,
        niksepa_levels=[NiksepaLevel.BHAVA, NiksepaLevel.BHAVA, NiksepaLevel.BHAVA],
        granularities=[gran, gran, gran],
        max_cumulative_tolerance=0.10,
    )
    assert not res.warrant_preserved
    assert res.cumulative_drift > 0.10


def test_l8_niksepa_proxy_to_mechanism_blocked():
    gran = ScopeGranularity(
        instance_scope=InstanceScope.NANA_POPULATION,
        stratification_scope=StratificationScope.OGHA_AGGREGATE,
    )
    out = evaluate_v2_gates(NiksepaLevel.STHAPANA, NiksepaLevel.BHAVA, gran, gran)
    assert not out.can_proceed_to_tost
    assert out.error_type == EpistemicErrorType.NIKSEPA_MISMATCH


def test_l9_abadhakala_latency_trap_blocked():
    gran = ScopeGranularity(
        instance_scope=InstanceScope.NANA_POPULATION,
        stratification_scope=StratificationScope.OGHA_AGGREGATE,
    )
    out = evaluate_v2_gates(
        NiksepaLevel.BHAVA,
        NiksepaLevel.BHAVA,
        gran,
        gran,
        abadha_1=AbadhaWindow(min_onset_days=90, observation_day=28),
        abadha_2=AbadhaWindow(min_onset_days=90, observation_day=365),
    )
    assert not out.can_proceed_to_tost
    assert out.error_type == EpistemicErrorType.ABADHAKALA_TRAP


def test_l10_yogavakrata_prose_drift_detected():
    err = audit_arjava_faithfulness(
        ledger_verdict="Conflict candidate",
        llm_prose_summary="Overall, the two trials are broadly consistent in direction.",
    )
    assert err == EpistemicErrorType.YOGAVAKRATA


def test_extraction_pipeline_and_alpabahutva_lattice():
    # Halts at Iha when kala_timepoint is missing
    rep = audit_llm_extraction(
        raw_span="Compound X reduced tumor volume by 30%.",
        extracted_payload={
            "niksepa_level": "bhava",
            "kshetra_kala_bhava": {"kshetra_location": "murine", "bhava_regime": "xenograft"},
        },
    )
    assert rep.stage_reached == "IHA"
    assert not rep.committed_to_ledger

    # Alpabahutva ranks strictly within comparable strata
    lattice = AlpabahutvaLattice()
    g = ScopeGranularity(
        instance_scope=InstanceScope.NANA_POPULATION,
        stratification_scope=StratificationScope.OGHA_AGGREGATE,
    )
    lattice.add_node(LatticeNode("trial_small", NiksepaLevel.BHAVA, g, "CV_death", -0.25, 0.12))
    lattice.add_node(LatticeNode("trial_large", NiksepaLevel.BHAVA, g, "CV_death", -0.26, 0.04))
    ranked = list(lattice.ranked_strata().values())[0]
    assert ranked[0].claim_id == "trial_large"


if __name__ == "__main__":
    for fn in [
        test_l5_ecological_fallacy_blocked,
        test_l6_simpsons_paradox_blocked,
        test_l7_non_transitive_assay_drift_blocked,
        test_l8_niksepa_proxy_to_mechanism_blocked,
        test_l9_abadhakala_latency_trap_blocked,
        test_l10_yogavakrata_prose_drift_detected,
        test_extraction_pipeline_and_alpabahutva_lattice,
    ]:
        fn()
    print("Suite 5 (v2.0 Shatkhandagama Primitives): 7/7 PASSED")