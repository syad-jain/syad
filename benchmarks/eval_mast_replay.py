"""
Paper 2 (syad.mas / LedgerMAS) v0.2 Evaluation on MAST-Data (1,642 traces).
Skips unannotated (None) traces and reports:
  1. Framework-level Failure Interception vs. Clean-Trace Preservation.
  2. Mode-Aligned Precision / Recall / Specificity for targeted MAST modes.
  3. Per-trace latency (ms).

Usage:
  python3 -m benchmarks.eval_mast_replay --split dev
  python3 -m benchmarks.eval_mast_replay --split holdout
"""
from __future__ import annotations

import argparse
import time
from collections import Counter, defaultdict
from typing import Dict, List, Set

from datasets import load_dataset

from benchmarks.mast_adapter import (
    build_default_contract,
    get_framework_split,
    parse_trajectory_to_turns,
)
from syad.mas import MASCoordinationLedger


ALL_MODES = ("1.1", "1.2", "1.3", "1.4", "1.5", "2.1", "2.2", "2.3", "2.4", "2.5", "2.6", "3.1", "3.2", "3.3")


def pct(vals: List[float], p: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    return s[min(len(s) - 1, int(round((p / 100.0) * (len(s) - 1))))]


def run_eval(split: str) -> None:
    ds = load_dataset("mcemri/MAST-Data", split="train")

    by_framework = defaultdict(Counter)
    block_codes = Counter()
    mode_align = defaultdict(Counter)
    latencies_ms: List[float] = []
    totals = Counter()

    for row in ds:
        mas = str(row["mas_name"])
        if split != "all" and get_framework_split(mas) != split:
            continue

        ann: Dict[str, int] = row["mast_annotation"] or {}
        # Skip the 4 unannotated rows containing None
        if any(ann.get(m) is None for m in ALL_MODES):
            totals["skipped_unannotated"] += 1
            continue

        traj = str(row["trace"].get("trajectory") or "")
        turns = parse_trajectory_to_turns(traj)

        t0 = time.perf_counter()
        ledger = MASCoordinationLedger(build_default_contract(f"{mas}_{row['trace_id']}"))
        fired_codes: Set[str] = set()
        for turn in turns:
            dec = ledger.submit_turn(turn)
            if not dec.allowed:
                fired_codes.add(dec.block_code.value)
                block_codes[dec.block_code.value] += 1
        if turns and not ledger.is_completed and ledger._has_unresolved_error:
            dec_end = ledger.finalize_session()
            if not dec_end.allowed:
                fired_codes.add(dec_end.block_code.value)
                block_codes[dec_end.block_code.value] += 1
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

        blocked_any = bool(fired_codes)
        active_modes = {m for m in ALL_MODES if ann.get(m) == 1}
        has_failure = bool(active_modes)

        totals["traces"] += 1
        by_framework[mas]["traces"] += 1

        if has_failure:
            totals["fail_traces"] += 1
            by_framework[mas]["fail_traces"] += 1
            if blocked_any:
                totals["fail_intercepted"] += 1
                by_framework[mas]["fail_intercepted"] += 1
        else:
            totals["clean_traces"] += 1
            by_framework[mas]["clean_traces"] += 1
            if not blocked_any:
                totals["clean_preserved"] += 1
                by_framework[mas]["clean_preserved"] += 1

        # Mode-aligned confusion counters
        checks = [
            ("step_repetition -> FM-1.3", "step_repetition" in fired_codes, "1.3" in active_modes),
            ("unverified/premature_term -> FM-3.1/3.2", bool(fired_codes & {"premature_termination", "unverified_completion"}), bool(active_modes & {"3.1", "3.2"})),
            ("unacked_handoff -> FM-2.4/2.5", "unacknowledged_handoff" in fired_codes, bool(active_modes & {"2.4", "2.5"})),
        ]
        for label, pred, truth in checks:
            if pred and truth:
                mode_align[label]["tp"] += 1
            elif pred and not truth:
                mode_align[label]["fp"] += 1
            elif not pred and truth:
                mode_align[label]["fn"] += 1
            else:
                mode_align[label]["tn"] += 1

    print(f"### MAST-Data Replay v0.2 (`split={split}`, N={totals['traces']} traces, skipped={totals['skipped_unannotated']})\n")
    print("| Framework | Traces | Fail Traces | Fail Intercepted (%) | Clean Traces | Clean Preserved (%) |")
    print("| :--- | ---: | ---: | ---: | ---: | ---: |")
    for fw, c in sorted(by_framework.items()):
        fi = 100.0 * c["fail_intercepted"] / max(c["fail_traces"], 1)
        cp = 100.0 * c["clean_preserved"] / max(c["clean_traces"], 1)
        print(f"| {fw} | {c['traces']} | {c['fail_traces']} | **{fi:.2f}%** ({c['fail_intercepted']}/{c['fail_traces']}) | {c['clean_traces']} | **{cp:.2f}%** ({c['clean_preserved']}/{c['clean_traces']}) |")

    tot_fi = 100.0 * totals["fail_intercepted"] / max(totals["fail_traces"], 1)
    tot_cp = 100.0 * totals["clean_preserved"] / max(totals["clean_traces"], 1)
    print(f"| **Total** | **{totals['traces']}** | **{totals['fail_traces']}** | **{tot_fi:.2f}%** ({totals['fail_intercepted']}/{totals['fail_traces']}) | **{totals['clean_traces']}** | **{tot_cp:.2f}%** ({totals['clean_preserved']}/{totals['clean_traces']}) |")

    print("\n### Mode-Aligned Gate Performance (TP / FP / FN / TN)")
    print("| Gate -> Target MAST Mode | TP | FP | FN | TN | Precision (%) | Recall (%) | Specificity (%) |")
    print("| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for label, c in mode_align.items():
        tp, fp, fn, tn = c["tp"], c["fp"], c["fn"], c["tn"]
        prec = 100.0 * tp / max(tp + fp, 1)
        rec = 100.0 * tp / max(tp + fn, 1)
        spec = 100.0 * tn / max(tn + fp, 1)
        print(f"| {label} | {tp} | {fp} | {fn} | {tn} | {prec:.1f} | {rec:.1f} | {spec:.1f} |")

    print(f"\nBlockCode counts: {dict(block_codes.most_common())}")
    print(f"Per-trace ledger latency: p50={pct(latencies_ms, 50):.3f} ms, p99={pct(latencies_ms, 99):.3f} ms")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=["dev", "holdout", "all"], default="dev")
    args = parser.parse_args()
    run_eval(args.split)
