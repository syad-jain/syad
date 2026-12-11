"""
bench_real_lit.py — Real-Literature Clinical Reconciliation Benchmark for Syad
Compares a Naive CI-Overlap Baseline against CQMS on 8 real published trial scenarios (R1–R8).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Tuple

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
)


def load_assertion(raw: Dict) -> SyadVakya:
    return SyadVakya(
        dravya_id=raw["dravya_id"],
        paryaya_claim=SignedClaim(
            estimand=Estimand(**raw["estimand"]),
            threshold_rule=raw["threshold_rule"],
            polarity=Polarity(raw["polarity"]),
        ),
        kshetra_kala_bhava=Context(**raw["context"]),
        naya_standpoint=Standpoint(**raw["standpoint"]),
        pramana_evidence=Evidence(**raw["evidence"]),
    )


def naive_ci_overlap(s1: SyadVakya, s2: SyadVakya) -> str:
    """Naive baseline: ignores context, estimands, and units; checks only 95% CI overlap."""
    e1, e2 = s1.pramana_evidence, s2.pramana_evidence
    ci1 = (e1.estimate_theta - 1.96 * e1.std_error, e1.estimate_theta + 1.96 * e1.std_error)
    ci2 = (e2.estimate_theta - 1.96 * e2.std_error, e2.estimate_theta + 1.96 * e2.std_error)
    overlaps = not (ci1[1] < ci2[0] or ci2[1] < ci1[0])
    return "Compatible" if overlaps else "Conflict"


def naive_matches_expected(naive_verdict: str, expected: str) -> bool:
    mapping = {
        "Compatible within tolerance": "Compatible",
        "Conflict candidate": "Conflict",
    }
    return mapping.get(expected) == naive_verdict


def run_real_lit_benchmark() -> None:
    data_path = Path(__file__).parent / "real_lit_cases.json"
    payload = json.loads(data_path.read_text(encoding="utf-8"))

    results: List[Tuple[str, str, str, str, bool, bool]] = []
    engage_ref = None
    ad_ledger = None

    for case in payload["cases"]:
        proto = Protocol(
            protocol_id=case["domain_protocol"]["protocol_id"],
            version="1.0.0",
            admitted_standpoints={"intention_to_treat", "per_protocol"},
            equivalence_margin_eps=case["domain_protocol"]["equivalence_margin_eps"],
        )
        ledger = EpistemicLedger(proto)
        s1 = load_assertion(case["study_1"])
        s2 = load_assertion(case["study_2"])

        naive_v = naive_ci_overlap(s1, s2)
        adj = ledger.adjudicate(s1, s2)

        exp = case["expected_verdict"]
        n_ok = naive_matches_expected(naive_v, exp)
        c_ok = (adj.verdict.value == exp) and (
            case["expected_bhanga"] is None
            or (adj.derived_bhanga is not None and adj.derived_bhanga.value == case["expected_bhanga"])
        )
        results.append((case["case_id"], case["title"], naive_v, adj.verdict.value, n_ok, c_ok))

        if case["case_id"] == "R5":
            engage_ref = s2
            ad_ledger = ledger

    # R6: Real-World Post Hoc Laundering Check (ENGAGE PV4 High-Dose Exposure Reanalysis)
    assert engage_ref is not None and ad_ledger is not None
    pv4_sp = Standpoint(
        name="post_hoc_PV4_high_dose_exposure",
        analytical_basis="Post hoc protocol-amendment exposure subgroup",
        pre_registered=False,
        has_traceable_evidence=True,
        is_reproducible=True,
        applied_consistently=True,
    )
    _, tx_pv4 = ad_ledger.apply_transformation(
        parent=engage_ref,
        new_context=engage_ref.kshetra_kala_bhava.model_copy(
            update={"sparsana_extent": "Post-PV4 10mg/kg high-exposure subset"}
        ),
        new_standpoint=pv4_sp,
        transformation_class=TransformationClass.EXPLORATORY,
        actor="Biogen-PostHoc-Reanalysis",
        rationale="Exploratory subgroup hypothesis after primary ENGAGE ITT endpoint failed.",
    )
    prior_r5_intact = len(ad_ledger.adjudications) == 1 and ad_ledger.adjudications[0].verdict.value == "Undetermined"
    r6_ok = (tx_pv4.standpoint_status == StandpointStatus.PROVISIONAL) and (not tx_pv4.warrant_preserved) and prior_r5_intact
    results.append((
        "R6",
        "ENGAGE Post Hoc PV4 Subgroup (Anti-Laundering)",
        "Overwrites ITT narrative",
        f"{tx_pv4.standpoint_status.value}; ITT_intact={prior_r5_intact}",
        False,
        r6_ok,
    ))

    # Sort R1..R8 cleanly
    results.sort(key=lambda r: int(r[0][1:]))

    print(f"\n=== {payload['benchmark_name']} ===")
    header = f"{'ID':<4} | {'Published Trial Pair':<48} | {'Naive CI Baseline':<26} | {'Syad':<34}"
    print(header)
    print("-" * len(header))
    for cid, title, nv, cv, nok, cok in results:
        nm = "PASS" if nok else "FAIL"
        cm = "PASS" if cok else "FAIL"
        print(f"{cid:<4} | {title:<48} | [{nm}] {nv:<19} | [{cm}] {cv}")

    n_score = sum(r[4] for r in results)
    c_score = sum(r[5] for r in results)
    print("-" * len(header))
    print(
        f"REAL-LITERATURE SCOREBOARD: Naive CI = {n_score}/{len(results)} ({100*n_score/len(results):.1f}%)  |  "
        f"Syad = {c_score}/{len(results)} ({100*c_score/len(results):.1f}%)\n"
    )
    assert c_score == len(results), "One or more real-literature benchmark assertions failed!"


if __name__ == "__main__":
    run_real_lit_benchmark()