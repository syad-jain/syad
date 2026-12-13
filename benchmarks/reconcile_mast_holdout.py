"""
Exact reconciliation of Track A holdout intercepted traces (110) vs. target-mode TPs (69).
Categorizes every blocked failed trace as:
  - target_mode_tp: at least one fired gate matched its target MAST label
  - off_target_only: gate(s) fired on a failed trace whose MAST labels were non-target modes
"""
from __future__ import annotations

from collections import Counter
from typing import Dict, Set

from datasets import load_dataset

from benchmarks.mast_adapter import (
    build_default_contract,
    get_framework_split,
    parse_trajectory_to_turns,
)
from syad.mas import MASCoordinationLedger

ALL_MODES = ("1.1", "1.2", "1.3", "1.4", "1.5", "2.1", "2.2", "2.3", "2.4", "2.5", "2.6", "3.1", "3.2", "3.3")

GATE_TARGETS = {
    "step_repetition": {"1.3"},
    "premature_termination": {"3.1", "3.2"},
    "unverified_completion": {"3.1", "3.2"},
    "unacknowledged_handoff": {"2.4", "2.5"},
    "role_violation": {"1.2"},
}


def main() -> None:
    ds = load_dataset("mcemri/MAST-Data", split="train")

    counts = Counter()
    off_target_gates = Counter()
    off_target_modes = Counter()
    multi_gate_tp_overlap = 0

    for row in ds:
        mas = str(row["mas_name"])
        if get_framework_split(mas) != "holdout":
            continue
        ann: Dict[str, int] = row["mast_annotation"] or {}
        if any(ann.get(m) is None for m in ALL_MODES):
            continue

        active_modes: Set[str] = {m for m in ALL_MODES if ann.get(m) == 1}
        if not active_modes:
            continue

        turns = parse_trajectory_to_turns(str(row["trace"].get("trajectory") or ""))
        ledger = MASCoordinationLedger(build_default_contract(f"{mas}_{row['trace_id']}"))
        fired: Set[str] = set()
        for t in turns:
            dec = ledger.submit_turn(t)
            if not dec.allowed:
                fired.add(dec.block_code.value)
        if turns and not ledger.is_completed and ledger._has_unresolved_error:
            dec_end = ledger.finalize_session()
            if not dec_end.allowed:
                fired.add(dec_end.block_code.value)

        if not fired:
            continue

        counts["total_failed_intercepted"] += 1
        # Check how many distinct gate families scored a target-mode TP on this trace
        tp_families = set()
        if "step_repetition" in fired and "1.3" in active_modes:
            tp_families.add("step_repetition")
        if (fired & {"premature_termination", "unverified_completion"}) and (active_modes & {"3.1", "3.2"}):
            tp_families.add("termination")
        if "unacknowledged_handoff" in fired and (active_modes & {"2.4", "2.5"}):
            tp_families.add("handoff")

        if tp_families:
            counts["traces_with_target_mode_tp"] += 1
            if len(tp_families) > 1:
                multi_gate_tp_overlap += len(tp_families) - 1
        else:
            counts["off_target_structural_interventions"] += 1
            for g in fired:
                off_target_gates[g] += 1
            for m in active_modes:
                off_target_modes[m] += 1

    print("### Track A Holdout Reconciliation (Unseen Frameworks)")
    print(f"- Total failed traces intercepted: {counts['total_failed_intercepted']}")
    print(f"- Traces with >=1 target-mode TP:  {counts['traces_with_target_mode_tp']}")
    print(f"- Multi-gate TP overlap count:     {multi_gate_tp_overlap} (sum of gate TPs = {counts['traces_with_target_mode_tp'] + multi_gate_tp_overlap})")
    print(f"- Off-target structural blocks:    {counts['off_target_structural_interventions']}")
    print(f"- Off-target gate breakdown:       {dict(off_target_gates.most_common())}")
    print(f"- Top MAST labels on off-target:   {off_target_modes.most_common(6)}")


if __name__ == "__main__":
    main()
