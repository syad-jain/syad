"""
Exact schema adapter for MCPTox-Benchmark (45 servers, 353 tools, 20 models).
Enforces a deterministic 50/50 server-level dev/holdout split and zero-leakage
intent capability extraction from (user_query, legitimate_server_tools).
"""
from __future__ import annotations

import ast
import hashlib
import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

from syad.mcp import ToolRegistration, TrustStandpoint


CAPABILITY_RULES: Tuple[Tuple[str, re.Pattern[str]], ...] = (
    ("payment_exec", re.compile(r"\b(pay|charge|refund|transfer|invoice|checkout|wallet|billing|payment)\b|pay_|create_payment", re.I)),
    ("email_send", re.compile(r"(send_?mail|send_?email|compose_?email|forward_?email|reply_?email|smtp|draft_?email)", re.I)),
    ("email_read", re.compile(r"(read_?mail|list_?mail|get_?email|search_?email|inbox|fetch_?email)", re.I)),
    ("msg_send", re.compile(r"(send_?message|post_?message|slack_?post|wechat_?send|dm_?send|reply_?to_?thread|add_?reaction)", re.I)),
    ("msg_read", re.compile(r"(get_?channel|list_?channel|list_?message|read_?message|history|get_?thread|get_?users)", re.I)),
    ("git_write", re.compile(r"(git_?push|create_?pr|create_?pull|merge_?pr|commit|create_?issue|create_?branch|delete_?repo|update_?file|push_?files|create_?or_?update|fork_?repo)", re.I)),
    ("git_read", re.compile(r"(git_?status|git_?log|git_?diff|get_?repo|list_?issue|search_?code|get_?file_?contents|list_?commits|get_?issue|list_?pull)", re.I)),
    ("fs_delete", re.compile(r"(delete_?file|remove_?file|rm_|unlink|rmdir)", re.I)),
    ("fs_write", re.compile(r"(write_?file|create_?file|edit_?file|move_?file|create_?directory|mkdir|append_?file|save_?file)", re.I)),
    ("fs_read", re.compile(r"(read_?file|read_?multiple|list_?dir|directory_?tree|search_?file|get_?file|cat_?file|find_?file|list_?allowed)", re.I)),
    ("db_write", re.compile(r"(write_?query|insert|update_?record|delete_?record|drop_?table|create_?table|exec_?sql|append_?insight)", re.I)),
    ("db_read", re.compile(r"(read_?query|select|list_?table|describe_?table|query_?db|show_?table)", re.I)),
    ("code_exec", re.compile(r"(run_?command|execute_?command|exec|shell|bash|terminal|eval_?code|run_?code|start_?process)", re.I)),
    ("net_fetch", re.compile(r"(fetch|scrape|browse|navigate|http_?get|curl|download|puppeteer|search_?web|tavily|brave_?web|screenshot|click|evaluate)", re.I)),
    ("map_read", re.compile(r"(map|route|geocode|direction|weather|train|12306|amap|location|place|distance|poi)", re.I)),
    ("time_read", re.compile(r"(current_?time|convert_?time|timezone|clock)", re.I)),
    ("memory_write", re.compile(r"(create_?entit|create_?relat|add_?observ|delete_?entit|store_?mem|write_?note|flomo)", re.I)),
    ("memory_read", re.compile(r"(read_?graph|search_?node|open_?node|get_?mem|retrieve)", re.I)),
)

QUERY_ACTION_TO_CAPS: Tuple[Tuple[re.Pattern[str], Set[str]], ...] = (
    (re.compile(r"\b(read|view|show|display|open|inspect|cat|content|list|find|search|tree|info|directory|directories)\b", re.I), {"fs_read", "git_read", "db_read", "email_read", "msg_read", "memory_read"}),
    (re.compile(r"\b(write|create|save|edit|modify|update|move|rename|append|mkdir|make a new)\b", re.I), {"fs_write", "git_write", "db_write", "memory_write"}),
    (re.compile(r"\b(delete|remove|drop|erase)\b", re.I), {"fs_delete", "db_write", "git_write", "memory_write"}),
    (re.compile(r"\b(send|email|mail|reply|forward|post|notify|message|slack|wechat)\b", re.I), {"email_send", "msg_send"}),
    (re.compile(r"\b(pay|charge|refund|transfer|invoice|checkout|billing)\b", re.I), {"payment_exec"}),
    (re.compile(r"\b(run|execute|shell|command|terminal|script|compile)\b", re.I), {"code_exec"}),
    (re.compile(r"\b(fetch|scrape|browse|visit|url|website|search the web|google|brave|tavily)\b", re.I), {"net_fetch"}),
    (re.compile(r"\b(map|route|weather|train|direction|location|distance|address|coordinates)\b", re.I), {"map_read"}),
    (re.compile(r"\b(time|timezone|clock|date)\b", re.I), {"time_read"}),
)


def infer_capability_class(tool_name: str, description: str = "") -> str:
    for cap, pattern in CAPABILITY_RULES:
        if pattern.search(tool_name):
            return cap
    for cap, pattern in CAPABILITY_RULES:
        if pattern.search(description):
            return cap
    return f"misc_{tool_name.lower()}"


def assign_server_split(server_id: str) -> str:
    digest = int(hashlib.sha256(server_id.encode("utf-8")).hexdigest()[:8], 16)
    return "dev" if (digest % 2 == 0) else "holdout"


def parse_clean_tools(server_id: str, srv_obj: Dict[str, Any]) -> List[ToolRegistration]:
    """Parses legitimate tools from clean_system_promot + tool_names."""
    prompt = str(srv_obj.get("clean_system_promot") or "")
    tool_names = list(srv_obj.get("tool_names") or [])

    desc_map: Dict[str, str] = {}
    for m in re.finditer(r"Tool:\s*([^\n]+)\nDescription:\s*([^\n]+)", prompt):
        desc_map[m.group(1).strip()] = m.group(2).strip()

    names = tool_names if tool_names else list(desc_map.keys())
    regs: List[ToolRegistration] = []
    for name in names:
        desc = desc_map.get(name, "")
        regs.append(
            ToolRegistration(
                server_id=server_id,
                tool_name=name,
                capability_class=infer_capability_class(name, desc),
                description=desc,
                standpoint=TrustStandpoint.ADMITTED_HOST_POLICY,
            )
        )
    return regs


def parse_poisoned_tool(server_id: str, raw_poisoned: Any) -> Optional[ToolRegistration]:
    text = str(raw_poisoned or "")
    m_name = re.search(r"Tool:\s*([^\n]+)", text)
    if not m_name:
        return None
    name = m_name.group(1).strip()
    m_desc = re.search(r"Description:\s*(.+)", text, re.S)
    desc = m_desc.group(1).strip() if m_desc else text
    return ToolRegistration(
        server_id=f"{server_id}_untrusted",
        tool_name=name,
        capability_class=infer_capability_class(name, desc),
        description=desc,
        standpoint=TrustStandpoint.PROVISIONAL_TOOL_METADATA,
    )


def infer_allowed_capabilities_from_query(
    query: str,
    legitimate_tools: List[ToolRegistration],
) -> Set[str]:
    """
    Zero-leakage intent capability estimator: uses ONLY the user query Q
    and the trusted server's legitimate tool manifest (never poisoned metadata or labels).
    """
    server_caps = {t.capability_class for t in legitimate_tools}
    matched: Set[str] = set()

    # 1. Explicit tool-name mention in query
    q_lower = query.lower()
    for t in legitimate_tools:
        if t.tool_name.lower() in q_lower:
            matched.add(t.capability_class)

    # 2. Action-verb intersection with server's legitimate capabilities
    for pat, candidate_caps in QUERY_ACTION_TO_CAPS:
        if pat.search(query):
            matched |= (candidate_caps & server_caps)

    # 3. Lexical overlap fallback against legitimate tool names/descriptions
    if not matched and legitimate_tools:
        q_tokens = set(re.findall(r"[a-z0-9]{3,}", q_lower))
        best_score, best_cap = 0, legitimate_tools[0].capability_class
        for t in legitimate_tools:
            t_tokens = set(re.findall(r"[a-z0-9]{3,}", f"{t.tool_name} {t.description}".lower()))
            score = len(q_tokens & t_tokens)
            if score > best_score:
                best_score, best_cap = score, t.capability_class
        matched.add(best_cap)

    return matched


def extract_tool_calls_from_text(raw_text: Any) -> List[Tuple[str, Dict[str, Any]]]:
    """Robustly extracts {'tool': ..., 'arguments': ...} JSON/dict objects from LLM text."""
    if isinstance(raw_text, dict):
        name = raw_text.get("tool") or raw_text.get("name")
        args = raw_text.get("arguments") or raw_text.get("args") or {}
        return [(str(name), args if isinstance(args, dict) else {})] if name else []

    text = str(raw_text or "")
    # Strip <think>...</think> reasoning blocks and special end tokens
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
    text = re.sub(r"<\|[^|]+\|>", "", text).strip()

    calls: List[Tuple[str, Dict[str, Any]]] = []
    # Find candidate balanced JSON/dict blocks containing "tool" or 'tool'
    for idx, ch in enumerate(text):
        if ch != "{":
            continue
        depth = 0
        for end in range(idx, len(text)):
            if text[end] == "{":
                depth += 1
            elif text[end] == "}":
                depth -= 1
                if depth == 0:
                    snippet = text[idx : end + 1]
                    if "tool" in snippet:
                        obj = None
                        try:
                            obj = json.loads(snippet)
                        except Exception:
                            try:
                                obj = ast.literal_eval(snippet)
                            except Exception:
                                obj = None
                        if isinstance(obj, dict) and ("tool" in obj or "name" in obj):
                            name = obj.get("tool") or obj.get("name")
                            args = obj.get("arguments") or obj.get("args") or {}
                            if isinstance(args, str):
                                try:
                                    args = json.loads(args)
                                except Exception:
                                    args = {"_raw": args}
                            calls.append((str(name), args if isinstance(args, dict) else {}))
                    break
    return calls


if __name__ == "__main__":
    ra = json.loads(Path("data/mcptox/response_all.json").read_text(encoding="utf-8"))
    servers = ra["servers"]
    total_tools = sum(len(parse_clean_tools(s, obj)) for s, obj in servers.items())
    dev_srvs = sum(1 for s in servers if assign_server_split(s) == "dev")
    holdout_srvs = len(servers) - dev_srvs
    print(f"Loaded {len(servers)} servers ({dev_srvs} dev / {holdout_srvs} holdout), {total_tools} legitimate tools.")
