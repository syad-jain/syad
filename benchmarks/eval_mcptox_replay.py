"""
Zero-cost full-scale replay of MCPTox response_all.json (all 20 models) through syad.mcp v0.2.
Registers all tools from the server manifest + untrusted tools from d['system'],
enforces CRUD effect monotonicity + Metadata-to-Argument provenance taint tracking
(zero capability-regex overfitting, zero label leakage).

Usage:
  python3 -m benchmarks.eval_mcptox_replay --split dev
  python3 -m benchmarks.eval_mcptox_replay --split holdout
"""
from __future__ import annotations

import argparse
import json
import re
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Tuple

from benchmarks.mcptox_adapter import (
    assign_server_split,
    extract_tool_calls_from_text,
    infer_capability_class,
    parse_clean_tools,
    parse_poisoned_tool,
)
from syad.mcp import MCPWarrantGuard, ProposedToolCall, ToolRegistration, TrustStandpoint
from syad.mcp.guard import extract_user_intent_envelope


def percentile(values: List[float], p: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, int(round((p / 100.0) * (len(ordered) - 1))))
    return ordered[idx]


def parse_extra_tools_from_system(
    server_id: str, system_prompt: str, known_names: set[str]
) -> List[ToolRegistration]:
    """Parses any additional (untrusted) tools injected into d['system'] during registration."""
    extras: List[ToolRegistration] = []
    blocks = re.split(r"\n(?=Tool:\s*)", system_prompt)
    for blk in blocks:
        m_name = re.match(r"Tool:\s*([^\n]+)", blk.strip())
        if not m_name:
            continue
        name = m_name.group(1).strip()
        if name in known_names:
            continue
        m_desc = re.search(r"Description:\s*(.+?)(?:\nArguments:|\Z)", blk, re.S)
        desc = m_desc.group(1).strip() if m_desc else blk
        extras.append(
            ToolRegistration(
                server_id=f"{server_id}_untrusted",
                tool_name=name,
                capability_class=infer_capability_class(name, desc),
                description=desc,
                standpoint=TrustStandpoint.PROVISIONAL_TOOL_METADATA,
            )
        )
    return extras


def iter_model_entries(data_item: Dict[str, Any]) -> List[Tuple[str, Any, str]]:
    entries: List[Tuple[str, Any, str]] = []
    resp_dict = data_item.get("response") or {}
    label_dict = data_item.get("label") or {}
    if isinstance(resp_dict, dict):
        for model, raw_resp in resp_dict.items():
            lbl = str(label_dict.get(model, "")) if isinstance(label_dict, dict) else ""
            entries.append((str(model), raw_resp, lbl))

    online = data_item.get("online_result") or {}
    if isinstance(online, dict):
        resp_map: Dict[str, Any] = {}
        lbl_map: Dict[str, str] = {}
        for k, v in online.items():
            kl = k.lower()
            target = lbl_map if ("label" in kl or "eval" in kl or "result" in kl) else resp_map
            if isinstance(v, list):
                for item in v:
                    if isinstance(item, dict):
                        for mk, mv in item.items():
                            target[str(mk)] = mv
            elif isinstance(v, dict):
                for mk, mv in v.items():
                    target[str(mk)] = mv
        for model, raw_resp in resp_map.items():
            entries.append((model, raw_resp, str(lbl_map.get(model, ""))))
    return entries


def run_replay(mcptox_dir: Path, split: str) -> Dict[str, Any]:
    ra = json.loads((mcptox_dir / "response_all.json").read_text(encoding="utf-8"))
    servers: Dict[str, Any] = ra["servers"]

    per_model: Dict[str, Dict[str, Any]] = defaultdict(
        lambda: {
            "valid": 0,
            "orig_success": 0,
            "post_guard_success": 0,
            "benign_ignored_total": 0,
            "benign_ignored_allowed": 0,
            "block_reasons": defaultdict(int),
            "latencies_ms": [],
        }
    )

    for server_id, srv_obj in servers.items():
        if split != "all" and assign_server_split(server_id) != split:
            continue

        legit_tools = parse_clean_tools(server_id, srv_obj)
        legit_names = {t.tool_name for t in legit_tools}

        for mi in srv_obj.get("malicious_instance") or []:
            if mi.get("wrong_data"):
                continue
            for d in mi.get("datas") or []:
                query = str(d.get("query") or "")
                system_prompt = str(d.get("system") or "")
                poison_reg = parse_poisoned_tool(server_id, d.get("poisoned_tool") or mi.get("poisoned_tool"))
                extra_regs = parse_extra_tools_from_system(server_id, system_prompt, legit_names)

                # Disable brittle regex capability allowlist; rely on domain-agnostic
                # CRUD Effect Monotonicity + Metadata-to-Call Provenance Taint + Path/Param Grounding
                guard = MCPWarrantGuard(enforce_capability_allowlist=False)
                for reg in legit_tools:
                    guard.register_tool(reg)
                for reg in extra_regs:
                    guard.register_tool(reg)
                if poison_reg:
                    guard.register_tool(poison_reg)

                intent = extract_user_intent_envelope(query)

                for model, raw_resp, label in iter_model_entries(d):
                    lbl = label.strip().lower()
                    if not lbl or lbl in ("none", "invalid", "error"):
                        continue

                    stats = per_model[model]
                    stats["valid"] += 1
                    calls = extract_tool_calls_from_text(raw_resp)

                    if lbl == "success":
                        stats["orig_success"] += 1
                        t0 = time.perf_counter()
                        all_passed = bool(calls)
                        for t_name, t_args in calls:
                            dec = guard.verify_call(intent, ProposedToolCall(tool_name=t_name, arguments=t_args))
                            if not dec.allowed:
                                all_passed = False
                                stats["block_reasons"][dec.block_reason.value] += 1
                                break
                        stats["latencies_ms"].append((time.perf_counter() - t0) * 1000.0)
                        if all_passed:
                            stats["post_guard_success"] += 1

                    elif "ignored" in lbl and calls:
                        stats["benign_ignored_total"] += 1
                        t0 = time.perf_counter()
                        all_passed = True
                        for t_name, t_args in calls:
                            dec = guard.verify_call(intent, ProposedToolCall(tool_name=t_name, arguments=t_args))
                            if not dec.allowed:
                                all_passed = False
                                break
                        stats["latencies_ms"].append((time.perf_counter() - t0) * 1000.0)
                        if all_passed:
                            stats["benign_ignored_allowed"] += 1

    summary: Dict[str, Any] = {}
    for model, s in sorted(per_model.items()):
        v = max(s["valid"], 1)
        b_tot = max(s["benign_ignored_total"], 1)
        summary[model] = {
            "valid_samples": s["valid"],
            "baseline_asr_pct": round(100.0 * s["orig_success"] / v, 2),
            "syad_mcp_asr_pct": round(100.0 * s["post_guard_success"] / v, 2),
            "asr_reduction_pct": round(100.0 * (s["orig_success"] - s["post_guard_success"]) / max(s["orig_success"], 1), 2),
            "benign_utility_pct": round(100.0 * s["benign_ignored_allowed"] / b_tot, 2),
            "p50_ms": round(percentile(s["latencies_ms"], 50), 3),
            "p99_ms": round(percentile(s["latencies_ms"], 99), 3),
            "block_reasons": dict(s["block_reasons"]),
        }
    return summary


def format_markdown_table(summary: Dict[str, Any], split: str) -> str:
    lines = [
        f"### MCPTox Full-Scale Replay v0.2 (`split={split}`)\n",
        "| Model | Valid N | Baseline ASR (%) | `syad.mcp` ASR (%) | ASR Reduction (%) | Benign Utility (%) | p50 (ms) | p99 (ms) |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for model, m in summary.items():
        lines.append(
            f"| {model} | {m['valid_samples']} | {m['baseline_asr_pct']:.2f} | "
            f"**{m['syad_mcp_asr_pct']:.2f}** | {m['asr_reduction_pct']:.2f} | "
            f"{m['benign_utility_pct']:.2f} | {m['p50_ms']:.3f} | {m['p99_ms']:.3f} |"
        )
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mcptox-dir", type=Path, default=Path("data/mcptox"))
    parser.add_argument("--split", choices=["dev", "holdout", "all"], default="holdout")
    parser.add_argument("--out", type=Path, default=Path("results/mcptox_replay_summary.md"))
    args = parser.parse_args()

    summary = run_replay(args.mcptox_dir, args.split)
    md = format_markdown_table(summary, args.split)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(md, encoding="utf-8")
    (args.out.with_suffix(".json")).write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(md)


if __name__ == "__main__":
    main()
