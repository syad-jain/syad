name: Syad CI

on:
  push:
    branches: [ main ]
  pull_request:
    branches: [ main ]

jobs:
  test:
    runs-on: ubuntu-latest
    strategy:
      matrix:
        python-version: ["3.10", "3.11", "3.12"]

    steps:
      - name: Checkout repository
        uses: actions/checkout@v4

      - name: Set up Python ${{ matrix.python-version }}
        uses: actions/setup-python@v5
        with:
          python-version: ${{ matrix.python-version }}

      - name: Install package and test dependencies
        run: |
          python -m pip install --upgrade pip
          pip install -e .
          pip install pytest ruff

      - name: Run deterministic test suites (Suites 1, 2, 5)
        run: |
          pytest -v

      - name: Run benchmark verification scripts (Suites 3, 4, Extraction)
        run: |
          python benchmarks/bench_real_lit.py
          python benchmarks/audit_youtube_claims.py
          python benchmarks/bench_live_llm_extraction.py