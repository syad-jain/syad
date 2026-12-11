"""
cli.py — Lightweight CLI runner for Syad (`syad audit <file.json>`).
Supports both multi-case benchmark files (`{"cases": [...]}`) and single-pair JSON files.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

from syad import (
    Context,
    EpistemicLedger,
    Estimand,
    Evidence,
    Polarity,
    Protocol,
    SignedClaim,
    Standpoint,
    SyadVakya,
)


def _build_assertion(raw: Dict[str, Any]) -> SyadVakya:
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


def audit_file(path: Path, as_json: bool = False) -> int:
    if not path.exists():
        print(f"Error: File not found: {path}", file=sys.stderr)
        return 1

    payload = json.loads(path.read_text(encoding="utf-8"))
    cases: List[Dict[str, Any]] = payload["cases"] if "cases" in payload else [payload]

    results = []
    for idx, case in enumerate(cases, start=1):
        proto_cfg = case.get("domain_protocol", case.get("protocol", {}))
        proto = Protocol(
            protocol_id=proto_cfg.get("protocol_id", f"CLI-AUDIT-{idx}"),
            version=proto_cfg.get("version", "1.0.0"),
            admitted_standpoints=set(
                proto_cfg.get("admitted_standpoints", ["intention_to_treat", "per_protocol"])
            ),
            equivalence_margin_eps=float(proto_cfg.get("equivalence_margin_eps", 0.25)),
            pairwise_conversion_tolerance=float(
                proto_cfg.get("pairwise_conversion_tolerance", 0.015)
            ),
        )
        ledger = EpistemicLedger(proto)
        s1 = _build_assertion(case["study_1"])
        s2 = _build_assertion(case["study_2"])
        adj = ledger.adjudicate(s1, s2)

        results.append({
            "case_id": case.get("case_id", f"C{idx}"),
            "title": case.get("title", f"{s1.dravya_id} comparison"),
            "verdict": adj.verdict.value,
            "bhanga": adj.derived_bhanga.value if adj.derived_bhanga else None,
            "standpoints": [st.value for st in adj.standpoint_statuses],
            "rationale": adj.rationale,
            "hashes": [s1.assertion_id[:12], s2.assertion_id[:12]],
        })

    if as_json:
        print(json.dumps({"source": str(path), "results": results}, indent=2))
        return 0

    print(f"\n=== SYAD EPISTEMIC AUDIT: {path} ===")
    header = f"{'ID':<5} | {'Verdict':<28} | {'Bhanga':<20} | {'Title'}"
    print(header)
    print("-" * len(header))
    for r in results:
        bhanga = r["bhanga"] or "-"
        print(f"{r['case_id']:<5} | {r['verdict']:<28} | {bhanga:<20} | {r['title']}")
    print("-" * len(header))
    print(f"Audited {len(results)} claim pair(s). Use --json for full provenance & SHA-256 hashes.\n")
    return 0


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="syad",
        description="Syad — Epistemic Control Plane CLI for AI Science",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_audit = sub.add_parser("audit", help="Adjudicate claim pairs from a JSON file")
    p_audit.add_argument("file", type=Path, help="Path to JSON claim file")
    p_audit.add_argument("--json", action="store_true", help="Output machine-readable JSON")

    args = parser.parse_args()
    if args.command == "audit":
        sys.exit(audit_file(args.file, as_json=args.json))


if __name__ == "__main__":
    main()
