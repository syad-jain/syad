"""
llm_extract_and_audit.py — 5-Minute LLM-to-Syad Structured Extraction Example

Demonstrates how to:
1. Export SyadVakya's JSON Schema for any LLM structured-output API (Gemini, OpenAI, Anthropic).
2. Validate raw extracted JSON into frozen, SHA-256 hashed SyadVakya objects.
3. Gate the extracted claims through EpistemicLedger before downstream synthesis.

Run out of the box (no API key required):
    python3 examples/llm_extract_and_audit.py
"""

from __future__ import annotations

import json
from typing import Tuple

from syad import (
    EpistemicLedger,
    Protocol,
    SyadVakya,
)

# Example raw scientific abstracts a researcher might feed to an LLM extractor
ABSTRACT_A = (
    "In a pre-registered ITT murine xenograft study (Lab A, Day 14, 100 mg/kg), "
    "KX-402 reduced TM-9 by -42.0% (SE = 2.0%, ELISA-v2), meeting the <= -20% efficacy threshold."
)
ABSTRACT_B = (
    "In a Phase I human solid-tumor trial (Clinic B, Day 7, 10 mg/kg, pre-registered ITT), "
    "KX-402 showed a -5.0% change in TM-9 (SE = 2.0%, ELISA-v2), failing the <= -20% threshold."
)


def mock_llm_structured_extract(abstract_a: str, abstract_b: str) -> Tuple[str, str]:
    """
    Simulated structured JSON output from an LLM constrained by `SyadVakya.model_json_schema()`.

    To plug in a live model (e.g., Google GenAI / OpenAI):
        schema = SyadVakya.model_json_schema()
        response = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=f"Extract a SyadVakya JSON record from: {abstract_a}",
            config={"response_mime_type": "application/json", "response_schema": SyadVakya},
        )
    """
    json_a = json.dumps({
        "dravya_id": "KX-402",
        "paryaya_claim": {
            "estimand": {
                "treatment": "KX-402 100mg/kg",
                "target_population": "Mouse xenograft",
                "endpoint": "TM-9 percent change",
                "summary_measure": "mean_percent_change",
            },
            "threshold_rule": "<=-20%",
            "polarity": "+",
        },
        "kshetra_kala_bhava": {
            "kshetra_location": "Lab A",
            "kala_timepoint": "Day 14",
            "bhava_regime": "Mouse xenograft, 100mg/kg",
            "mana_assay_model": "ELISA-v2",
        },
        "naya_standpoint": {
            "name": "intention_to_treat",
            "analytical_basis": "Pre-registered ITT",
            "pre_registered": True,
        },
        "pramana_evidence": {
            "source_id": "abstract:A",
            "estimate_theta": -42.0,
            "std_error": 2.0,
            "units": "percent",
            "assay_id": "ELISA-v2",
        },
    })

    json_b = json.dumps({
        "dravya_id": "KX-402",
        "paryaya_claim": {
            "estimand": {
                "treatment": "KX-402 10mg/kg",
                "target_population": "Human Phase I solid tumor",
                "endpoint": "TM-9 percent change",
                "summary_measure": "mean_percent_change",
            },
            "threshold_rule": "<=-20%",
            "polarity": "-",
        },
        "kshetra_kala_bhava": {
            "kshetra_location": "Clinic B",
            "kala_timepoint": "Day 7",
            "bhava_regime": "Human Phase I, 10mg/kg",
            "mana_assay_model": "ELISA-v2",
        },
        "naya_standpoint": {
            "name": "intention_to_treat",
            "analytical_basis": "Pre-registered ITT",
            "pre_registered": True,
        },
        "pramana_evidence": {
            "source_id": "abstract:B",
            "estimate_theta": -5.0,
            "std_error": 2.0,
            "units": "percent",
            "assay_id": "ELISA-v2",
        },
    })
    return json_a, json_b


def main() -> None:
    print("1. Exporting Pydantic JSON Schema for LLM structured outputs...")
    schema = SyadVakya.model_json_schema()
    print(f"   Schema title: {schema['title']} ({len(schema['properties'])} top-level fields)")

    print("\n2. Validating LLM-extracted JSON into immutable SyadVakya records...")
    raw_a, raw_b = mock_llm_structured_extract(ABSTRACT_A, ABSTRACT_B)
    claim_a = SyadVakya.model_validate_json(raw_a)
    claim_b = SyadVakya.model_validate_json(raw_b)
    print(f"   Claim A hash: {claim_a.assertion_id[:16]}... ({claim_a.kshetra_kala_bhava.bhava_regime})")
    print(f"   Claim B hash: {claim_b.assertion_id[:16]}... ({claim_b.kshetra_kala_bhava.bhava_regime})")

    print("\n3. Adjudicating through EpistemicLedger...")
    protocol = Protocol(
        protocol_id="LLM-PIPELINE-DEMO-2026",
        version="1.0.0",
        admitted_standpoints={"intention_to_treat", "per_protocol"},
        equivalence_margin_eps=5.0,
    )
    ledger = EpistemicLedger(protocol)
    record = ledger.adjudicate(claim_a, claim_b)

    print(f"   Verdict : {record.verdict.value}")
    print(f"   Bhanga  : {record.derived_bhanga.value if record.derived_bhanga else 'None'}")
    print(f"   Reason  : {record.rationale}\n")


if __name__ == "__main__":
    main()
