# Stopping Context Laundering in AI Science — Try Syad

**Syad** is a lightweight, formally governed epistemic control plane for AI scientific reasoning. It prevents AI agents from stripping experimental context (false contradictions) or inventing *post hoc* excuses to hide genuine disagreements (context laundering).

## Quickstart

    pip install -e .
    python3 tests/test_core_invariants.py
    python3 tests/test_laundering_attacks.py
    python3 benchmarks/bench_real_lit.py
