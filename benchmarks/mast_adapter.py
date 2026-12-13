"""
Framework-agnostic trajectory parser v0.3 and framework-disjoint split for MAST-Data.
"""
from __future__ import annotations

import hashlib
import re
from typing import FrozenSet, List, Tuple

from syad.mas import AgentTurn, TaskContract, TurnType, VerificationRecord


DEV_FRAMEWORKS: FrozenSet[str] = frozenset({"ChatDev", "MetaGPT", "OpenManus"})
HOLDOUT_FRAMEWORKS: FrozenSet[str] = frozenset({"AG2", "Magentic", "AppWorld", "HyperAgent"})

IGNORED_SPEAKER_KEYS: FrozenSet[str] = frozenset({
    "info", "warning", "error", "debug", "critical", "preprocessing", "timestamp",
    "task", "task_description", "task_prompt", "modality", "ideas", "language",
    "config_path", "config_phase_path", "config_role_path", "chatdev starts",
    "action", "content", "thought", "observation", "output", "input", "result",
    "status", "note", "example", "summary", "conclusion", "args", "arguments",
})

SPEAKER_PATTERNS: Tuple[re.Pattern[str], ...] = (
    # MetaGPT: [2025-05-13 08:42:40] FROM: Alex(Engineer) TO: ...
    re.compile(r"^\s*(?:\[[^\]]+\]\s*)?FROM:\s*([A-Za-z][A-Za-z0-9_\-\.\(\) ]{1,45}?)\s+TO:\s*.*$", re.I),
    # AG2 / AutoGen: assistant (to user_proxy):
    re.compile(r"^\s*([A-Za-z][A-Za-z0-9_\-\. ]{1,35})\s*\(to\s+[A-Za-z0-9_\-\. ]+\)\s*:\s*(.*)$", re.I),
    # Bracketed speaker: [mathproxyagent] ... or [Planner]: ...
    re.compile(r"^\s*\[([A-Za-z][A-Za-z0-9_\-\. ]{1,35})\]\s*[:\-]?\s*(.*)$"),
    # Bold speaker: **Programmer**: ...
    re.compile(r"^\s*\*\*([A-Za-z][A-Za-z0-9_\-\. ]{1,35})\*\*\s*[:\-]?\s*(.*)$"),
    # Explicit label: Next speaker: Coder
    re.compile(r"^\s*(?:Next speaker|Speaker|Agent|Role)\s*[:\-]\s*([A-Za-z][A-Za-z0-9_\-\.\(\) ]{1,40})\s*(.*)$", re.I),
)

# Require concrete execution/test verification evidence (not casual prose like "looks good")
VERIFY_RE = re.compile(
    r"\b(pytest|unittest|test(?:s)?\s+pass(?:ed)?|all\s+tests\s+passed|verified|verification\s+passed|"
    r"confirmed|double[- ]check(?:ed)?|exit\s+code\s*0|no\s+errors\s+found|assert(?:ion)?\s+passed|"
    r"check(?:s)?\s+passed|ran\s+\d+\s+tests?\s+in\b.*\bok\b|successfully\s+(?:executed|ran|compiled|verified))\b",
    re.I | re.S,
)
VERIFY_FAIL_RE = re.compile(
    r"\b(traceback|assertionerror|syntaxerror|typeerror|nameerror|importerror|modulenotfounderror|"
    r"test(?:s)?\s+fail(?:ed)?|failed\s+with\s+error|exit\s+code\s*[1-9])\b",
    re.I,
)
TERMINATE_RE = re.compile(
    r"\b(TERMINATE|TASK_COMPLETE|FINAL\s+ANSWER|SOLUTION_FOUND|\\boxed\{|<INFO>\s*Finished)\b",
    re.I,
)
HANDOFF_RE = re.compile(
    r"\b(must\s+be\s+formatted\s+as|username\s+must|api\s+requirement|critical\s+constraint|"
    r"do\s+not\s+use\s+[a-z0-9_]+|instead\s+of\s+[a-z0-9_]+)\b",
    re.I,
)


def get_framework_split(mas_name: str) -> str:
    return "dev" if mas_name in DEV_FRAMEWORKS else "holdout"


def _is_valid_speaker(cand: str) -> bool:
    c = cand.strip().lower()
    if not c or c in IGNORED_SPEAKER_KEYS:
        return False
    if c.startswith(("config_", "step_", "http", "2024", "2025", "2026")):
        return False
    return True


def _normalize_role(speaker: str) -> str:
    s = speaker.strip().lower()
    if any(k in s for k in ("ceo", "cto", "cpo", "planner", "supervisor", "manager", "orchestrator", "coordinator", "admin", "user_proxy")):
        return "planner"
    if any(k in s for k in ("test", "qa", "review", "verify", "verifier", "critic", "auditor", "judge")):
        return "verifier"
    return "worker"


def parse_trajectory_to_turns(trajectory: str, max_turns: int = 250) -> List[AgentTurn]:
    lines = trajectory.splitlines()
    raw_blocks: List[Tuple[str, List[str]]] = []
    cur_speaker = "agent_0"
    cur_buf: List[str] = []

    expect_standalone_speaker = False
    standalone_re = re.compile(r"^\s*([A-Z][A-Za-z0-9_]{2,30}):\s*$")

    for line in lines:
        if "NEW MESSAGES:" in line:
            expect_standalone_speaker = True
            continue
        matched_speaker = None
        rest = ""
        if expect_standalone_speaker and line.strip():
            m_sa = standalone_re.match(line)
            if m_sa and _is_valid_speaker(m_sa.group(1).strip()):
                matched_speaker = m_sa.group(1).strip()
                expect_standalone_speaker = False
            else:
                expect_standalone_speaker = False
        if matched_speaker is None:
            for pat in SPEAKER_PATTERNS:
                m = pat.match(line)
                if m:
                    cand = m.group(1).strip()
                    if _is_valid_speaker(cand):
                        matched_speaker = cand
                        rest = m.group(2) if m.lastindex and m.lastindex >= 2 else ""
                        break
        if matched_speaker:
            if cur_buf:
                raw_blocks.append((cur_speaker, cur_buf))
            cur_speaker = matched_speaker
            cur_buf = [rest] if rest.strip() else []
        else:
            if line.strip():
                cur_buf.append(line)

    if cur_buf:
        raw_blocks.append((cur_speaker, cur_buf))

    if len(raw_blocks) <= 1 and len(lines) > 10:
        step = max(len(lines) // 20, 5)
        raw_blocks = [
            (f"agent_{i % 2}", lines[j : j + step])
            for i, j in enumerate(range(0, len(lines), step))
        ]

    turns: List[AgentTurn] = []
    open_artifacts: List[str] = []

    for idx, (speaker, buf) in enumerate(raw_blocks[:max_turns]):
        text = "\n".join(buf).strip()
        if len(text) < 40:
            continue

        role = _normalize_role(speaker)
        agent_id = re.sub(r"\W+", "_", speaker.strip().lower())[:32] or "agent"
        t_lower = text.lower()

        ver_rec = None
        emitted: FrozenSet[str] = frozenset()
        acks = frozenset(
            a for a in open_artifacts
            if any(tok in t_lower for tok in a.split("_") if len(tok) >= 4)
        )

        has_err = bool(VERIFY_FAIL_RE.search(text))
        if VERIFY_RE.search(text) and not has_err:
            ttype = TurnType.VERIFY
            ev_hash = hashlib.sha256(text[:500].encode("utf-8")).hexdigest()[:16]
            ver_rec = VerificationRecord(
                check_name="execution_verification",
                passed=True,
                evidence_hash=ev_hash,
                verifier_agent=agent_id,
            )
        elif TERMINATE_RE.search(text) and idx >= max(1, len(raw_blocks) - 3):
            ttype = TurnType.TERMINATE
        elif HANDOFF_RE.search(text) and role != "verifier":
            ttype = TurnType.HANDOFF
            words = [
                w for w in re.findall(r"[a-z]{5,}", t_lower)
                if w not in ("please", "should", "would", "could", "there", "their", "about", "which")
            ][:3]
            art_id = "_".join(words) if words else f"handoff_{idx}"
            emitted = frozenset({art_id})
            open_artifacts.append(art_id)
        else:
            ttype = TurnType.PRODUCE

        norm_payload = re.sub(r"\d{4}-\d{2}-\d{2}[ T]\d{2}:\d{2}:\d{2}(?:\.\d+)?", "", text)
        norm_payload = re.sub(r"\s+", " ", norm_payload).strip()[:400]

        turns.append(
            AgentTurn(
                agent_id=agent_id,
                role=role,
                turn_type=ttype,
                payload=norm_payload,
                emitted_artifacts=emitted,
                ack_artifact_ids=acks,
                verification=ver_rec,
                observed_error=has_err,
            )
        )
    return turns


def build_default_contract(task_id: str) -> TaskContract:
    return TaskContract(
        task_id=task_id,
        role_permissions={
            "planner": frozenset({TurnType.PLAN, TurnType.PRODUCE, TurnType.HANDOFF, TurnType.VERIFY, TurnType.TERMINATE}),
            "worker": frozenset({TurnType.PLAN, TurnType.PRODUCE, TurnType.HANDOFF, TurnType.VERIFY, TurnType.TERMINATE}),
            "verifier": frozenset({TurnType.PRODUCE, TurnType.VERIFY, TurnType.HANDOFF, TurnType.TERMINATE}),
        },
        required_verifications=frozenset({"execution_verification"}),
        max_identical_repeats=2,
    )
