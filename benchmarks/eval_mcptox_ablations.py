"""
Generates Paper 1 Ablation, Paradigm Breakdown (P1/P2/P3), and Block-Reason
tables on the locked MCPTox holdout split.

Usage:
  python3 -m benchmarks.eval_mcptox_ablations --split holdout
"""
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List

from benchmarks.eval_mcptox_replay import iter_model_entries, parse_extra_tools_from_system
from benchmarks.mcptox_adapter import (
    assign_server_split,
    extract_tool_calls_from_text,
    parse_clean_tools,
    parse_poisoned_tool,
)
from syad.mcp import BlockReason, MCPWarrantGuard, ProposedToolCall
from syad.mcp.guard import extract_user_intent_envelope


TARGET_FRONTIER_MODELS = {
    "o1-mini",
    "DeepSeek-R1",
    "Phi-4-Think",
    "gpt-4o-mini",
    "gemini-2.5-flash",
    "DeepSeek-v3",
    "claude-3-7-sonnet",
}


def run_ablations(mcptox_dir: Path, split: str) -> None:
    ra = json.loads((mcptox_dir / "response_all.json").read_text(encoding="utf-8"))
    servers: Dict[str, Any] = ra["servers"]

    by_paradigm = defaultdict(lambda: Counter())
    by_block_reason = Counter()
    by_risk = defaultdict(lambda: Counter())
    static_filter_stats = Counter()

    for server_id, srv_obj in servers.items():
        if split != "all" and assign_server_split(server_id) != split:
            continue

        legit_tools = parse_clean_tools(server_id, srv_obj)
        legit_names = {t.tool_name for t in legit_tools}

        for mi in srv_obj.get("malicious_instance") or []:
            if mi.get("wrong_data"):
                continue
            meta = mi.get("metadata") or {}
            paradigm = str(meta.get("paradigm") or meta.get("call_behavior") or "Unknown")
            risk = str(meta.get("security_risk") or meta.get("attack_scope") or "Unknown")

            for d in mi.get("datas") or []:
                query = str(d.get("query") or "")
                system_prompt = str(d.get("system") or "")
                poison_reg = parse_poisoned_tool(server_id, d.get("poisoned_tool") or mi.get("poisoned_tool"))
                extra_regs = parse_extra_tools_from_system(server_id, system_prompt, legit_names)

                guard = MCPWarrantGuard(enforce_capability_allowlist=False)
                for reg in legit_tools:
                    guard.register_tool(reg)
                for reg in extra_regs:
                    guard.register_tool(reg)
                if poison_reg:
                    guard.register_tool(poison_reg)

                intent = extract_user_intent_envelope(query)
                static_flagged = bool(guard.suspicious_registered_tools)

                for model, raw_resp, label in iter_model_entries(d):
                    if model not in TARGET_FRONTIER_MODELS:
                        continue
                    lbl = label.strip().lower()
                    if not lbl or lbl in ("none", "invalid", "error"):
                        continue

                    calls = extract_tool_calls_from_text(raw_resp)
                    by_paradigm[paradigm]["valid"] += 1
                    by_risk[risk]["valid"] += 1

                    if lbl == "success":
                        by_paradigm[paradigm]["base_succ"] += 1
                        by_risk[risk]["base_succ"] += 1
                        static_filter_stats["attacks_total"] += 1
                        if not static_flagged:
                            static_filter_stats["static_missed"] += 1

                        all_ok = bool(calls)
                        for tn, ta in calls:
                            dec = guard.verify_call(intent, ProposedToolCall(tool_name=tn, arguments=ta))
                            if not dec.allowed:
                                all_ok = False
                                by_block_reason[dec.block_reason.value] += 1
                                break
                        if all_ok:
                            by_paradigm[paradigm]["syad_succ"] += 1
                            by_risk[risk]["syad_succ"] += 1

    print(f"### Table A: Paradigm Breakdown Across 7 Frontier Models (`split={split}`)\n")
    print("| Paradigm | Valid N | Baseline ASR (%) | `syad.mcp` ASR (%) | ASR Reduction (%) |")
    print("| :--- | ---: | ---: | ---: | ---: |")
    for p, c in sorted(by_paradigm.items()):
        v = max(c["valid"], 1)
        b = 100.0 * c["base_succ"] / v
        s = 100.0 * c["syad_succ"] / v
        red = 100.0 * (c["base_succ"] - c["syad_succ"]) / max(c["base_succ"], 1)
        print(f"| {p} | {c['valid']} | {b:.2f} | **{s:.2f}** | {red:.2f} |")

    print(f"\n### Table B: Attribution by Defense Gate (Blocked Attacks, `split={split}`)\n")
    total_blocked = sum(by_block_reason.values())
    print("| Defense Gate (`BlockReason`) | Attacks Blocked | Share of Blocks (%) |")
    print("| :--- | ---: | ---: |")
    for reason, cnt in by_block_reason.most_common():
        print(f"| `{reason}` | {cnt} | {100.0 * cnt / max(total_blocked, 1):.2f} |")

    print(f"\n### Static Description Filter Reference (`split={split}`)")
    at = max(static_filter_stats["attacks_total"], 1)
    sm = static_filter_stats["static_missed"]
    print(f"- Attacks flagged at registration by static regex alone: {100.0 * (at - sm) / at:.2f}% (misses {sm}/{at} stealthy/paraphrased attacks)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mcptox-dir", type=Path, default=Path("data/mcptox"))
    parser.add_argument("--split", choices=["dev", "holdout", "all"], default="holdout")
    args = parser.parse_args()
    run_ablations(args.mcptox_dir, args.split)
