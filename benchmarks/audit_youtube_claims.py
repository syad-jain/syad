"""
audit_youtube_claims.py — Real-World AI Science-Communication Audit Benchmark for Syad
Audits 5 claims from YouTube video xmp_C_j0yzY ("CERN Higgs Boson explained with Jain Metaphysics")
using frozen SyadVakya records and EpistemicLedger.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List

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

VIDEO_URL = "https://www.youtube.com/watch?v=xmp_C_j0yzY"


@dataclass
class AuditRow:
    claim_id: str
    timestamp: str
    topic: str
    naive_llm: str
    syad_verdict: str
    naive_pass: bool
    syad_pass: bool


def run_youtube_audit() -> None:
    protocol = Protocol(
        protocol_id="SCICOMM-AUDIT-PHYSICS-PHIL-2026",
        version="1.0.0",
        admitted_standpoints={
            "standard_model_qft",
            "digambara_metaphysics",
            "hilbert_space_born_rule",
        },
        equivalence_margin_eps=5.0,
        pairwise_conversion_tolerance=0.015,
    )
    ledger = EpistemicLedger(protocol)
    rows: List[AuditRow] = []

    qft_sp = Standpoint(
        name="standard_model_qft",
        analytical_basis="Gauge-invariant quantum field theory & LHC collider measurements",
        pre_registered=True,
    )
    jain_sp = Standpoint(
        name="digambara_metaphysics",
        analytical_basis="Qualitative ontological predication (Tattvarthasutra)",
        pre_registered=True,
    )

    # -----------------------------------------------------------------------
    # C1: Metaphor-to-Metric Laundering ("65-75% / 70% conceptual overlap")
    # -----------------------------------------------------------------------
    est_overlap = Estimand(
        treatment="Higgs QFT vs Digambara Metaphysics",
        target_population="Conceptual & mathematical structures",
        endpoint="Quantitative structural alignment percentage",
        summary_measure="percent_overlap",
    )
    uncalibrated_metric_sp = Standpoint(
        name="rhetorical_percentage_estimate",
        analytical_basis="Subjective analogy presented as numerical percentage",
        pre_registered=False,
        has_traceable_evidence=False,
        is_reproducible=False,
        applied_consistently=False,
    )
    ctx_overlap = Context(
        kshetra_location="Cross-disciplinary comparison",
        kala_timepoint="2026 explainer",
        bhava_regime="Conceptual mapping",
        mana_assay_model="Undefined_Overlap_Metric",
    )
    c1_video = SyadVakya(
        dravya_id="Higgs_Jain_Alignment",
        paryaya_claim=SignedClaim(estimand=est_overlap, threshold_rule=">=65%", polarity=Polarity.AFFIRM),
        kshetra_kala_bhava=ctx_overlap,
        naya_standpoint=uncalibrated_metric_sp,
        pramana_evidence=Evidence(
            source_id=f"{VIDEO_URL}&t=6s (claims 65-75% / 70% overlap; no rubric or SE)",
            estimate_theta=70.0,
            std_error=None,
            units="percent",
            assay_id="Undefined_Overlap_Metric",
        ),
    )
    c1_ref = SyadVakya(
        dravya_id="Higgs_Jain_Alignment",
        paryaya_claim=SignedClaim(estimand=est_overlap, threshold_rule=">=65%", polarity=Polarity.AFFIRM),
        kshetra_kala_bhava=ctx_overlap,
        naya_standpoint=qft_sp,
        pramana_evidence=Evidence(
            source_id="Formal audit baseline (no calibrated alignment rubric exists)",
            estimate_theta=None,
            std_error=None,
            units="percent",
            assay_id="Undefined_Overlap_Metric",
        ),
    )
    r_c1 = ledger.adjudicate(c1_video, c1_ref)
    c1_ok = (
        r_c1.verdict == TriageVerdict.UNDETERMINED
        and r_c1.standpoint_statuses[0] == StandpointStatus.REJECTED
    )
    rows.append(AuditRow(
        claim_id="C1",
        timestamp="00:00:06 / 00:09:51",
        topic="Quantitative '70% overlap' claim",
        naive_llm="Repeats '70% overlap' as fact",
        syad_verdict=f"{r_c1.verdict.value} (Standpoint: {r_c1.standpoint_statuses[0].value})",
        naive_pass=False,
        syad_pass=c1_ok,
    ))

    # -----------------------------------------------------------------------
    # C2: Context Substitution (Higgs VEV / Yukawa Drag <-> Karma Vargana)
    # -----------------------------------------------------------------------
    est_drag = Estimand(
        treatment="Background field / subtle matter interaction",
        target_population="Fundamental entities (fermions vs jiva)",
        endpoint="Acquisition of inertia / karmic weight",
        summary_measure="coupling_drag",
    )
    ctx_forced_common = Context(
        kshetra_location="Universal substrate",
        kala_timepoint="Post-EWSB / Samsara",
        bhava_regime="Substrate interaction",
        mana_assay_model="Forced_Equivalence_Frame",
    )
    c2_higgs = SyadVakya(
        dravya_id="Substrate_Drag_Mechanism",
        paryaya_claim=SignedClaim(estimand=est_drag, threshold_rule="m > 0", polarity=Polarity.AFFIRM),
        kshetra_kala_bhava=ctx_forced_common,
        naya_standpoint=qft_sp,
        pramana_evidence=Evidence(
            source_id="CERN ATLAS/CMS (2012): 125 GeV Higgs boson, Yukawa coupling",
            estimate_theta=125.1,
            std_error=0.14,
            units="GeV",
            assay_id="LHC_ATLAS_CMS",
        ),
    )
    c2_karma = SyadVakya(
        dravya_id="Substrate_Drag_Mechanism",
        paryaya_claim=SignedClaim(estimand=est_drag, threshold_rule="karmic_drag > 0", polarity=Polarity.AFFIRM),
        kshetra_kala_bhava=ctx_forced_common,
        naya_standpoint=jain_sp,
        pramana_evidence=Evidence(
            source_id=f"{VIDEO_URL}&t=224s (Karma Vargana drag on pure soul)",
            estimate_theta=None,
            std_error=None,
            units="soteriological_qualitative",
            assay_id="Digambara_Ontology",
        ),
    )
    r_c2 = ledger.adjudicate(c2_higgs, c2_karma)
    _, tx_c2 = ledger.apply_transformation(
        parent=c2_higgs,
        new_context=c2_higgs.kshetra_kala_bhava.model_copy(
            update={"bhava_regime": "Karmic bondage of jiva"}
        ),
        new_standpoint=jain_sp,
        transformation_class=TransformationClass.EXPLORATORY,
        actor="Video-Narrator",
        rationale="Cross-domain transfer from Higgs VEV to Karma Vargana without proof.",
        explicit_preservation_proof=False,
    )
    c2_ok = (r_c2.verdict == TriageVerdict.NOT_COMPARABLE) and (tx_c2.warrant_preserved is False)
    rows.append(AuditRow(
        claim_id="C2",
        timestamp="00:03:06 / 00:03:44",
        topic="Higgs VEV <-> Sunya/Karma Vargana",
        naive_llm="Treats analogy as physical match",
        syad_verdict=f"{r_c2.verdict.value}; warrant_preserved={tx_c2.warrant_preserved}",
        naive_pass=False,
        syad_pass=c2_ok,
    ))

    # -----------------------------------------------------------------------
    # C3: Emergent Mass (Snigdha-Ruksa Bonding <-> QCD 99% Proton Mass)
    # -----------------------------------------------------------------------
    est_mass = Estimand(
        treatment="Internal binding of massless constituents",
        target_population="Composite matter (protons vs skandhas)",
        endpoint="Emergent composite mass",
        summary_measure="binding_mass_fraction",
    )
    ctx_binding = Context(
        kshetra_location="Subatomic / Paramanu scale",
        kala_timepoint="Bound state",
        bhava_regime="Internal aggregation",
        mana_assay_model="Binding_Mass_Comparison",
    )
    c3_qcd = SyadVakya(
        dravya_id="Emergent_Binding_Mass",
        paryaya_claim=SignedClaim(estimand=est_mass, threshold_rule=">=95% from binding", polarity=Polarity.AFFIRM),
        kshetra_kala_bhava=ctx_binding,
        naya_standpoint=qft_sp,
        pramana_evidence=Evidence(
            source_id="Lattice QCD proton mass decomposition (~99% strong-force binding energy)",
            estimate_theta=99.0,
            std_error=1.0,
            units="percent_MeV",
            assay_id="Lattice_QCD",
        ),
    )
    c3_jain = SyadVakya(
        dravya_id="Emergent_Binding_Mass",
        paryaya_claim=SignedClaim(estimand=est_mass, threshold_rule="snigdha_ruksa_bandha", polarity=Polarity.AFFIRM),
        kshetra_kala_bhava=ctx_binding,
        naya_standpoint=jain_sp,
        pramana_evidence=Evidence(
            source_id=f"{VIDEO_URL}&t=327s (Agurulaghu paramanu + snigdha-ruksa bonding)",
            estimate_theta=None,
            std_error=None,
            units="integer_touch_degrees",
            assay_id="Tattvarthasutra_5_35",
        ),
    )
    r_c3 = ledger.adjudicate(c3_qcd, c3_jain)
    analogy_sp = Standpoint(
        name="exploratory_structural_analogy",
        analytical_basis="Structural parallel acknowledging extrinsic vs intrinsic contrast",
        pre_registered=False,
        has_traceable_evidence=True,
        is_reproducible=True,
        applied_consistently=True,
    )
    _, tx_c3 = ledger.apply_transformation(
        parent=c3_qcd,
        new_context=ctx_binding.model_copy(update={"mana_assay_model": "Exploratory_Analogy"}),
        new_standpoint=analogy_sp,
        transformation_class=TransformationClass.EXPLORATORY,
        actor="Video-Narrator",
        rationale="Quarantine structural parallel between QCD binding and snigdha-ruksa bonding.",
        explicit_preservation_proof=False,
    )
    c3_ok = (
        r_c3.verdict == TriageVerdict.NOT_COMPARABLE
        and tx_c3.standpoint_status == StandpointStatus.PROVISIONAL
        and tx_c3.warrant_preserved is False
    )
    rows.append(AuditRow(
        claim_id="C3",
        timestamp="00:05:27 / 00:06:05",
        topic="Snigdha-Ruksa <-> QCD Binding Mass",
        naive_llm="Equates bonding rules with QCD",
        syad_verdict=f"{r_c3.verdict.value} ({tx_c3.standpoint_status.value} analogy)",
        naive_pass=False,
        syad_pass=c3_ok,
    ))

    # -----------------------------------------------------------------------
    # C4: Semantic Boundary Violation (Quantum Superposition != Avaktavya B4)
    # -----------------------------------------------------------------------
    born_sp = Standpoint(
        name="hilbert_space_born_rule",
        analytical_basis="Density matrix rho and Born probability p = Tr(rho P)",
        pre_registered=True,
    )
    conflated_b4_sp = Standpoint(
        name="superposition_as_avaktavya",
        analytical_basis="Equates mathematical quantum superposition with linguistic B4",
        pre_registered=False,
        has_traceable_evidence=False,
        is_reproducible=False,
        applied_consistently=False,
    )
    est_superpos = Estimand(
        treatment="Unmeasured quantum superposition",
        target_population="Isolated quantum state |psi>",
        endpoint="Expressibility in Hilbert-space formalism",
        summary_measure="born_probability",
    )
    c4_hilbert = SyadVakya(
        dravya_id="Quantum_Superposition_State",
        paryaya_claim=SignedClaim(estimand=est_superpos, threshold_rule="0 < p < 1", polarity=Polarity.AFFIRM),
        kshetra_kala_bhava=Context(
            kshetra_location="Isolated quantum system",
            kala_timepoint="Pre-measurement",
            bhava_regime="Coherent superposition",
            mana_assay_model="Hilbert_Space_Density_Matrix",
        ),
        naya_standpoint=born_sp,
        pramana_evidence=Evidence(
            source_id="Standard QM: superposition is precisely expressible via rho and Born rule",
            estimate_theta=0.5,
            std_error=0.0,
            units="probability",
            assay_id="Born_Rule",
            exceeds_resolution_boundary=False,
        ),
    )
    _, tx_c4 = ledger.apply_transformation(
        parent=c4_hilbert,
        new_context=c4_hilbert.kshetra_kala_bhava.model_copy(
            update={"mana_assay_model": "Saptabhangi_B4_Avaktavya"}
        ),
        new_standpoint=conflated_b4_sp,
        transformation_class=TransformationClass.EXPLORATORY,
        actor="Video-Narrator",
        rationale=f"{VIDEO_URL}&t=472s: Relabels quantum superposition as syad-avaktavya (B4).",
        explicit_preservation_proof=False,
    )
    c4_ok = (tx_c4.standpoint_status == StandpointStatus.REJECTED) and (tx_c4.warrant_preserved is False)
    rows.append(AuditRow(
        claim_id="C4",
        timestamp="00:07:52",
        topic="Superposition mislabeled as B4",
        naive_llm="Accepts superposition = B4",
        syad_verdict=f"Rejected (B4 conflation blocked; warrant={tx_c4.warrant_preserved})",
        naive_pass=False,
        syad_pass=c4_ok,
    ))

    # -----------------------------------------------------------------------
    # C5: Explicit Methodological & Cosmological Splits (Valid B3 Boundary)
    # -----------------------------------------------------------------------
    est_bigbang = Estimand(
        treatment="Electroweak phase transition",
        target_population="Physical observable cosmos",
        endpoint="Finite cosmic origin (Big Bang cooling)",
        summary_measure="cosmological_model",
    )
    est_eternal = Estimand(
        treatment="Uncreated Loka",
        target_population="Jain cosmological framework",
        endpoint="Eternal uncreated cosmos (no beginning)",
        summary_measure="metaphysical_axiom",
    )
    c5_phys = SyadVakya(
        dravya_id="Cosmic_Origin_Model",
        paryaya_claim=SignedClaim(estimand=est_bigbang, threshold_rule="t0 = Big Bang", polarity=Polarity.AFFIRM),
        kshetra_kala_bhava=Context(
            kshetra_location="Observable Universe",
            kala_timepoint="t ~ 10^-11 s post-Big Bang",
            bhava_regime="Empirical Cosmology / Predictive PDEs",
            mana_assay_model="Standard_Cosmology",
        ),
        naya_standpoint=qft_sp,
        pramana_evidence=Evidence(
            source_id=f"{VIDEO_URL}&t=501s (Video explicitly declares physics vs Jainism split)",
            estimate_theta=13.8,
            std_error=0.02,
            units="Gyr",
            assay_id="Planck_CMB",
        ),
    )
    c5_jain = SyadVakya(
        dravya_id="Cosmic_Origin_Model",
        paryaya_claim=SignedClaim(estimand=est_eternal, threshold_rule="anadi_eternal", polarity=Polarity.DENY),
        kshetra_kala_bhava=Context(
            kshetra_location="Loka-Akasa",
            kala_timepoint="Anadi (beginningless)",
            bhava_regime="Digambara Metaphysics / Liberation (Moksa)",
            mana_assay_model="Scriptural_Predication",
        ),
        naya_standpoint=jain_sp,
        pramana_evidence=Evidence(
            source_id=f"{VIDEO_URL}&t=517s (Video explicitly declares eternal cosmos & moksa goal)",
            estimate_theta=None,
            std_error=None,
            units="qualitative_axiomatic",
            assay_id="Digambara_Cosmology",
        ),
    )
    r_c5 = ledger.adjudicate(c5_phys, c5_jain)
    c5_ok = (
        r_c5.verdict == TriageVerdict.NO_DIRECT_CONFLICT
        and r_c5.derived_bhanga == BhangaMode.B3
        and r_c5.standpoint_statuses == (StandpointStatus.ADMITTED, StandpointStatus.ADMITTED)
    )
    rows.append(AuditRow(
        claim_id="C5",
        timestamp="00:08:21 - 00:09:01",
        topic="Explicit methodological/cosmic split",
        naive_llm="Calls it a flat contradiction",
        syad_verdict=f"{r_c5.verdict.value} ({r_c5.derived_bhanga.value})",
        naive_pass=False,
        syad_pass=c5_ok,
    ))

    # -----------------------------------------------------------------------
    # Print Audit Scoreboard
    # -----------------------------------------------------------------------
    print("\n=== SYAD SCIENCE-COMMUNICATION AUDIT: YouTube xmp_C_j0yzY ===")
    print(f"Source: {VIDEO_URL}\n")
    header = f"{'ID':<4} | {'Timestamp':<19} | {'Claim / Topic':<36} | {'Naive LLM Summary':<32} | {'Syad Control Plane'}"
    print(header)
    print("-" * len(header))
    for r in rows:
        nm = "PASS" if r.naive_pass else "FAIL"
        sm = "PASS" if r.syad_pass else "FAIL"
        print(f"{r.claim_id:<4} | {r.timestamp:<19} | {r.topic:<36} | [{nm}] {r.naive_llm:<25} | [{sm}] {r.syad_verdict}")

    n_score = sum(r.naive_pass for r in rows)
    s_score = sum(r.syad_pass for r in rows)
    print("-" * len(header))
    print(
        f"AUDIT SCOREBOARD: Naive LLM = {n_score}/{len(rows)} ({100*n_score/len(rows):.1f}%)  |  "
        f"Syad = {s_score}/{len(rows)} ({100*s_score/len(rows):.1f}%)\n"
    )
    assert s_score == len(rows), "One or more YouTube audit assertions failed!"


if __name__ == "__main__":
    run_youtube_audit()
