# Stopping Context Laundering in AI Science — Try Syad

**Syad** is a formally governed epistemic control plane for AI-assisted scientific research. It prevents AI agents from committing two opposite synthesis failures:
1. **Context Omission:** Stripping experimental conditions so compatible findings across different species, dosages, or regimes look like contradictions.
2. **Context Laundering:** Inventing *post hoc* excuses or shifting scope to quietly erase genuine scientific disagreements.

Inspired by classic Jain epistemology—where *Syādvāda* (*Saptabhaṅgī*) supplies the sevenfold predication grammar operating over the orthogonal axes of *Anekāntavāda* (open-ended attributes) and *Nayavāda* (governed standpoints)—**Syad** translates these distinctions into an executable, auditable Python library.

## 5-Minute Quickstart

```bash
git clone https://github.com/syad-jain/syad.git
cd syad
python3 -m venv .venv && source .venv/bin/activate
pip install -e .

# 1. Audit claim pairs from JSON using the CLI (add --json for SHA-256 provenance)
syad audit benchmarks/real_lit_cases.json

# 2. Run the LLM structured-extraction + EpistemicLedger demo (no API key needed)
python3 examples/llm_extract_and_audit.py
```

## Core Architecture

- **Immutable Assertions (`SyadVakya`):** Frozen Pydantic models with SHA-256 content hashes separating entity identity, ICH E9(R1)-style structured estimands, typed context bounds, analytical standpoints, and immutable empirical evidence.
- **Instance Overlap vs. Estimand Alignment:** Separates physical instance overlap from target-estimand comparability across studies.
- **Statistical Conflict Triage:** Replaces naive confidence-interval overlap with direct difference-of-estimates testing ($\Delta_{12} = \theta_1 - \theta_2$), TOST practical equivalence margins, and non-transitive assay commensurability.
- **Anti-Laundering Principle (`EpistemicLedger`):** An append-only ledger where exploratory or *post hoc* qualifications are quarantined as `Provisional` (or `Rejected`) and can never retroactively erase a prior confirmatory `Conflict candidate`.

## Verified Benchmark Results (28/28 Passing)

| Suite | Domain / Scope | Baseline | Syad |
| :--- | :--- | :---: | :---: |
| `tests/test_core_invariants.py` | Core invariants, KX-402, TOST, non-transitivity | — | **9/9 (100%)** |
| `tests/test_laundering_attacks.py` | 4 context-laundering attacks + 2 statistical traps | 0/6 (0.0%) | **6/6 (100%)** |
| `benchmarks/bench_real_lit.py` | 8 landmark clinical trials (*NEJM*, *Lancet*, *JPAD*) | 3/8 (37.5%) | **8/8 (100%)** |
| `benchmarks/audit_youtube_claims.py` | Real-world science-communication audit (`xmp_C_j0yzY`) | 0/5 (0.0%) | **5/5 (100%)** |

```bash
python3 tests/test_core_invariants.py
python3 tests/test_laundering_attacks.py
python3 benchmarks/bench_real_lit.py
python3 benchmarks/audit_youtube_claims.py
```

## License

MIT
