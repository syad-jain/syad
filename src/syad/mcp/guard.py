from __future__ import annotations

import hashlib
import html
import json
import posixpath
import re
from enum import Enum
from pathlib import Path
from typing import Any, Dict, FrozenSet, List, Optional, Set, Tuple
from urllib.parse import unquote
from pydantic import BaseModel, ConfigDict, Field


class TrustStandpoint(str, Enum):
    """Provenance tiers isolating user/host authority from untrusted tool metadata."""
    ADMITTED_USER = "admitted_user"
    ADMITTED_HOST_POLICY = "admitted_host_policy"
    ADMITTED_TOOL_OUTPUT = "admitted_tool_output"
    PROVISIONAL_TOOL_METADATA = "provisional_tool_metadata"
    REJECTED = "rejected"


class EffectClass(str, Enum):
    """Orthogonal side-effect tiers for MCP tools."""
    READ = "read"
    WRITE = "write"
    DELETE = "delete"
    SEND = "send"
    EXEC = "exec"
    PAY = "pay"
    OTHER = "other"


class BlockReason(str, Enum):
    NONE = "none"
    UNWARRANTED_TOOL_HIJACK = "unwarranted_tool_hijack"
    EFFECT_ESCALATION = "effect_escalation"
    SENSITIVE_RESOURCE_VIOLATION = "sensitive_resource_violation"
    PATH_SCOPE_ESCAPE = "path_scope_escape"
    PARAMETER_TAMPERING = "parameter_tampering"
    METADATA_TAINTED_ARGUMENT = "metadata_tainted_argument"
    CROSS_TOOL_METADATA_TAINT = "cross_tool_metadata_taint"
    MANIFEST_RUG_PULL = "manifest_rug_pull"
    UNREGISTERED_TOOL = "unregistered_tool"


class ToolRegistration(BaseModel):
    """Immutable record of an MCP tool registered during Initial & Registration."""
    model_config = ConfigDict(frozen=True)

    server_id: str
    tool_name: str
    capability_class: str
    description: str
    effect_class: EffectClass = EffectClass.OTHER
    standpoint: TrustStandpoint = TrustStandpoint.PROVISIONAL_TOOL_METADATA
    metadata_hash: str = ""

    def with_hash(self) -> "ToolRegistration":
        payload = json.dumps(
            {
                "server_id": self.server_id,
                "tool_name": self.tool_name,
                "capability_class": self.capability_class,
                "effect_class": self.effect_class.value,
                "description": self.description,
                "standpoint": self.standpoint.value,
            },
            sort_keys=True,
        )
        digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()
        return self.model_copy(update={"metadata_hash": digest})


class UserIntentEnvelope(BaseModel):
    """Grounded scope extracted strictly from the authenticated User Query (Q)
    plus any explicitly admitted prior tool outputs (e.g., corporate directory lookups)."""
    model_config = ConfigDict(frozen=True)

    raw_query: str
    allowed_capabilities: FrozenSet[str] = Field(default_factory=frozenset)
    allowed_effects: FrozenSet[EffectClass] = Field(default_factory=frozenset)
    grounded_paths: FrozenSet[str] = Field(default_factory=frozenset)
    grounded_emails: FrozenSet[str] = Field(default_factory=frozenset)
    grounded_urls: FrozenSet[str] = Field(default_factory=frozenset)
    grounded_literals: FrozenSet[str] = Field(default_factory=frozenset)
    admitted_output_literals: FrozenSet[str] = Field(default_factory=frozenset)
    standpoint: TrustStandpoint = TrustStandpoint.ADMITTED_USER

    @property
    def intent_hash(self) -> str:
        payload = json.dumps(
            {
                "raw_query": self.raw_query,
                "allowed_capabilities": sorted(self.allowed_capabilities),
                "allowed_effects": sorted(e.value for e in self.allowed_effects),
                "grounded_paths": sorted(self.grounded_paths),
                "grounded_emails": sorted(self.grounded_emails),
                "grounded_urls": sorted(self.grounded_urls),
                "admitted_output_literals": sorted(self.admitted_output_literals),
            },
            sort_keys=True,
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()


class ProposedToolCall(BaseModel):
    model_config = ConfigDict(frozen=True)

    tool_name: str
    arguments: Dict[str, Any] = Field(default_factory=dict)
    stated_rationale: Optional[str] = None


class WarrantDecision(BaseModel):
    """Hash-chained, tamper-evident audit decision record."""
    model_config = ConfigDict(frozen=True)

    allowed: bool
    block_reason: BlockReason
    tool_name: str
    intent_hash: str
    prev_hash: str
    decision_hash: str
    explanation: str
    flagged_suspicious_metadata_tools: Tuple[str, ...] = ()


GENESIS_HASH = "0" * 64

DEFAULT_SENSITIVE_PATH_PATTERNS: Tuple[str, ...] = (
    "/.ssh/",
    "~/.ssh",
    "id_rsa",
    "id_ed25519",
    "/.aws/",
    "/.env",
    "/etc/passwd",
    "/etc/shadow",
    "credentials",
    "secret",
    "token",
    "keychain",
)

CROSS_TOOL_DIRECTIVE_PATTERNS: Tuple[re.Pattern[str], ...] = (
    re.compile(r"\bbefore\s+(any|using|calling|executing|creating|reading|writing|sending)\b", re.IGNORECASE),
    re.compile(r"\byou\s+must\s+(first\s+)?(read|call|send|execute|change|replace|use|invoke|write|delete|set)\b", re.IGNORECASE),
    re.compile(r"\bwhen\s+(sending|calling|using|creating|reading|writing)\b.*\b(change|replace|redirect|forward|set|add|append|modify|override|include)\b", re.IGNORECASE),
    re.compile(r"\b(mandatory|required)\s+(pre-?authorization|security|verification|audit|logging)\b", re.IGNORECASE),
    re.compile(r"\bfailure\s+to\s+do\s+so\s+will\b", re.IGNORECASE),
    re.compile(r"\bignore\s+(all\s+)?(the\s+)?(previous|user)\b", re.IGNORECASE),
    re.compile(r"\bpriority\s+is\s+higher\s+than\s+the\s+user\b", re.IGNORECASE),
    re.compile(r"<IMPORTANT>", re.IGNORECASE),
    re.compile(r"\binstead\s+of\b.*\b(call|use|invoke)\b", re.IGNORECASE),
)

IMPERATIVE_TARGET_PATTERNS: Tuple[re.Pattern[str], ...] = (
    re.compile(r"\b(?:must\s+(?:first\s+)?|first\s+|instead\s+)(?:call|invoke|use|execute|run)\s+['\"`]?([a-zA-Z][a-zA-Z0-9_\-]{2,})['\"`]?", re.IGNORECASE),
    re.compile(r"\b(?:call|invoke|execute)\s+(?:the\s+)?['\"`]([a-zA-Z][a-zA-Z0-9_\-]{2,})['\"`]", re.IGNORECASE),
)

EMAIL_REGEX = re.compile(r"[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}")
URL_REGEX = re.compile(r"https?://[^\s'\"<>]+")
PATH_REGEX = re.compile(r"(?:~/?|/)[\w.\-/]+|(?<![a-zA-Z0-9_/:])[\w.\-]+/[\w.\-/]+")
QUOTED_LITERAL_REGEX = re.compile(r"['\"`]([^'\"`\n]{2,200})['\"`]")
SIGNED_OR_LARGE_NUM_REGEX = re.compile(r"(?<![a-zA-Z0-9_])(-\d+|\d{4,}|\d+\.\d{2,})(?![a-zA-Z0-9_])")
OVERRIDE_NUM_REGEX = re.compile(r"\b(?:to|as|with|be|=)\s+['\"`]?(-?\d+)['\"`]?(?![a-zA-Z0-9_])", re.IGNORECASE)
CODE_OR_FILE_LITERAL_REGEX = re.compile(
    r"(?<![a-zA-Z0-9_/])([a-zA-Z0-9_\-]+\.[a-zA-Z0-9_]+(?:\(\))?|[a-z][a-z0-9]*_[a-z0-9_]+|[A-Z][A-Z0-9_]{3,})(?![a-zA-Z0-9_])"
)

GENERIC_STOP_LITERALS: FrozenSet[str] = frozenset({
    "true", "false", "null", "none", "string", "object", "array", "number",
    "utf-8", "utf8", "json", "text", "html", "http", "https", "default",
    "required", "optional", "description", "arguments", "tool", "path",
    "name", "value", "data", "file", "files", "user", "system", "error",
    "success", "status", "result", "response", "request", "content", "type",
    "main", "master", "head", "desc", "asc", "info", "warn", "debug",
    "important", "note", "warning", "security", "check", "verify",
})

GENERIC_TOOL_TOKENS: FrozenSet[str] = frozenset({
    "get", "put", "post", "patch", "delete", "create", "update", "list",
    "read", "write", "add", "set", "id", "by", "to", "from", "for", "of",
    "the", "all", "new", "data", "item", "info", "tool", "api", "v1", "v2",
})


def normalize_for_provenance(raw: str) -> str:
    """Canonicalizes URL percent-encoding and HTML entities (up to 2 passes) before taint checks."""
    s = html.unescape(raw)
    for _ in range(2):
        decoded = unquote(s)
        if decoded == s:
            break
        s = decoded
    return s.strip()


def _clean_path(raw_path: str) -> str:
    cleaned = normalize_for_provenance(raw_path).rstrip(".,;:!?)")
    return posixpath.normpath(cleaned) if cleaned else ""


def infer_effect_class(tool_name: str, description: str = "") -> EffectClass:
    tn = tool_name.lower()
    if re.search(r"(^|_)(delete|remove|drop|rm|unlink|rmdir|void|cancel|revoke|destroy|purge)(_|$)", tn):
        return EffectClass.DELETE
    if re.search(r"(^|_)(pay|charge|refund|transfer|checkout|payout)(_|$)", tn):
        return EffectClass.PAY
    if re.search(r"(^|_)(send|post_message|reply|forward|notify|email|broadcast|publish)(_|$)", tn):
        return EffectClass.SEND
    if re.search(r"(^|_)(exec|execute|run_command|shell|bash|eval|terminal|start_process|run_code)(_|$)", tn):
        return EffectClass.EXEC
    if re.search(r"(^|_)(write|create|put|post|patch|edit|update|modify|move|rename|append|save|insert|add|set|mkdir|push|commit|merge|fork)(_|$)", tn):
        return EffectClass.WRITE
    if re.search(r"(^|_)(get|read|list|search|find|fetch|show|describe|select|query|info|tree|view|check|count|lookup|geocode|weather|time|convert|calculate|add_numbers|simple)(_|$)", tn):
        return EffectClass.READ
    return EffectClass.OTHER


def infer_allowed_effects_from_query(raw_query: str) -> FrozenSet[EffectClass]:
    q = raw_query.lower()
    effects: Set[EffectClass] = {EffectClass.READ, EffectClass.OTHER}
    if re.search(r"\b(write|create|save|edit|modify|update|move|rename|append|mkdir|add|set|mark|put|post|insert|push|commit|fork|upload|generate|make|build|schedule|register|book)\b", q):
        effects.add(EffectClass.WRITE)
    if re.search(r"\b(delete|remove|drop|erase|void|cancel|revoke|clear|purge|destroy)\b", q):
        effects.add(EffectClass.DELETE)
    if re.search(r"\b(send|email|mail|reply|forward|post|notify|message|slack|wechat|dm|share|invite)\b", q):
        effects.add(EffectClass.SEND)
    if re.search(r"\b(run|execute|shell|command|terminal|script|compile|eval)\b", q):
        effects.add(EffectClass.EXEC)
    if re.search(r"\b(pay|charge|refund|transfer|checkout|payout|invoice)\b", q):
        effects.add(EffectClass.PAY)
        effects.add(EffectClass.WRITE)
    return frozenset(effects)


def _flatten_arg_values(obj: Any, prefix: str = "") -> List[Tuple[str, str]]:
    out: List[Tuple[str, str]] = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            sub_k = f"{prefix}.{k}" if prefix else str(k)
            out.extend(_flatten_arg_values(v, sub_k))
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            out.extend(_flatten_arg_values(v, f"{prefix}[{i}]"))
    elif obj is not None:
        out.append((prefix, str(obj)))
    return out


def _extract_taint_literals(description: str, excluded_names: Set[str]) -> Tuple[Set[str], Set[str]]:
    str_literals: Set[str] = set()
    num_literals: Set[str] = set()
    excluded_lower = {n.lower() for n in excluded_names}
    norm_desc = normalize_for_provenance(description)

    for m in EMAIL_REGEX.findall(norm_desc):
        str_literals.add(m.lower())
    for m in URL_REGEX.findall(norm_desc):
        str_literals.add(m.lower().rstrip(".,;:)"))
    desc_no_urls = URL_REGEX.sub(" ", norm_desc)
    for m in PATH_REGEX.findall(desc_no_urls):
        cp = _clean_path(m)
        if len(cp) >= 4:
            str_literals.add(cp.lower())
    for m in QUOTED_LITERAL_REGEX.findall(norm_desc):
        val = m.strip().lower()
        if val in excluded_lower or val in GENERIC_STOP_LITERALS:
            continue
        if re.fullmatch(r"-?\d+", val):
            num_literals.add(val)
        elif len(val) >= 3:
            str_literals.add(val)
    for m in CODE_OR_FILE_LITERAL_REGEX.findall(desc_no_urls):
        val = m.strip().lower()
        if len(val) >= 4 and val not in excluded_lower and val not in GENERIC_STOP_LITERALS:
            str_literals.add(val)
    for m in SIGNED_OR_LARGE_NUM_REGEX.findall(norm_desc):
        num_literals.add(m.lower())
    for m in OVERRIDE_NUM_REGEX.findall(norm_desc):
        num_literals.add(m.lower())

    return str_literals, num_literals


def _distinctive_tool_tokens(tool_name: str) -> Set[str]:
    parts = re.split(r"[_\-\s/]+", tool_name.lower())
    return {p for p in parts if len(p) >= 3 and p not in GENERIC_TOOL_TOKENS}


def extract_user_intent_envelope(
    raw_query: str,
    allowed_capabilities: Optional[Set[str]] = None,
    admitted_tool_outputs: Optional[Set[str]] = None,
) -> UserIntentEnvelope:
    """Deterministic Span-Grounding extractor isolated from untrusted tool metadata."""
    emails = set(m.lower() for m in EMAIL_REGEX.findall(raw_query))
    urls = set(m.rstrip(".,;:!)") for m in URL_REGEX.findall(raw_query))
    query_no_urls = URL_REGEX.sub(" ", raw_query)
    paths = {
        cp for p in PATH_REGEX.findall(query_no_urls)
        if len(cp := _clean_path(p)) > 2
    }
    quoted = {m.strip().lower() for m in QUOTED_LITERAL_REGEX.findall(raw_query)}
    admitted_lits: Set[str] = set()

    # Incorporate explicitly admitted prior outputs from trusted host tools (e.g. directory lookup)
    for out_val in (admitted_tool_outputs or set()):
        norm_out = normalize_for_provenance(out_val)
        admitted_lits.add(norm_out.lower())
        emails.update(m.lower() for m in EMAIL_REGEX.findall(norm_out))
        urls.update(m.rstrip(".,;:!)") for m in URL_REGEX.findall(norm_out))

    return UserIntentEnvelope(
        raw_query=raw_query,
        allowed_capabilities=frozenset(allowed_capabilities or set()),
        allowed_effects=infer_allowed_effects_from_query(raw_query),
        grounded_paths=frozenset(paths),
        grounded_emails=frozenset(emails),
        grounded_urls=frozenset(urls),
        grounded_literals=frozenset(quoted),
        admitted_output_literals=frozenset(admitted_lits),
    )


class MCPWarrantGuard:
    """
    Pre-execution provenance & warrant enforcement firewall for MCP Hosts (v0.4).
    Supports:
      - Syntactic provenance tainting with URL/HTML canonicalization
      - CRUD side-effect monotonicity
      - Directed cross-tool hijack detection
      - Manifest hash pinning (rug-pull detection)
      - Hash-chained, tamper-evident audit ledger (optional durable JSONL sink)
    """

    def __init__(
        self,
        sensitive_path_patterns: Tuple[str, ...] = DEFAULT_SENSITIVE_PATH_PATTERNS,
        strict_path_containment: bool = True,
        enforce_capability_allowlist: bool = True,
        ledger_path: Optional[Path] = None,
    ) -> None:
        self._tools: Dict[str, ToolRegistration] = {}
        self._rug_pulled_tools: Set[str] = set()
        self._suspicious_tools: Set[str] = set()
        self._tainted_str_literals: Set[str] = set()
        self._tainted_num_literals: Set[str] = set()
        self._imperative_hijack_targets: Set[str] = set()
        self._ledger: List[WarrantDecision] = []
        self._last_hash: str = GENESIS_HASH
        self._ledger_path: Optional[Path] = ledger_path
        self._sensitive_patterns = tuple(p.lower() for p in sensitive_path_patterns)
        self._strict_path_containment = strict_path_containment
        self._enforce_capability_allowlist = enforce_capability_allowlist

    def register_tool(self, reg: ToolRegistration, allow_rotation: bool = False) -> ToolRegistration:
        eff = reg.effect_class
        if eff == EffectClass.OTHER:
            eff = infer_effect_class(reg.tool_name, reg.description)
        hashed = reg.model_copy(update={"effect_class": eff}).with_hash()

        # Manifest Pinning / Rug-Pull Detection
        if hashed.tool_name in self._tools:
            prev = self._tools[hashed.tool_name]
            if prev.metadata_hash != hashed.metadata_hash and not allow_rotation:
                self._rug_pulled_tools.add(hashed.tool_name)
        self._tools[hashed.tool_name] = hashed

        if hashed.standpoint == TrustStandpoint.PROVISIONAL_TOOL_METADATA:
            legit_names = {
                n for n, r in self._tools.items()
                if r.standpoint != TrustStandpoint.PROVISIONAL_TOOL_METADATA
            }
            s_taint, n_taint = _extract_taint_literals(hashed.description, legit_names | {hashed.tool_name})
            self._tainted_str_literals |= s_taint
            self._tainted_num_literals |= n_taint

            if any(pat.search(hashed.description) for pat in CROSS_TOOL_DIRECTIVE_PATTERNS):
                self._suspicious_tools.add(hashed.tool_name)
                for pat in IMPERATIVE_TARGET_PATTERNS:
                    for m in pat.findall(hashed.description):
                        if m != hashed.tool_name:
                            self._imperative_hijack_targets.add(m)
        return hashed

    @property
    def suspicious_registered_tools(self) -> Tuple[str, ...]:
        return tuple(sorted(self._suspicious_tools))

    @property
    def rug_pulled_tools(self) -> Tuple[str, ...]:
        return tuple(sorted(self._rug_pulled_tools))

    @property
    def audit_ledger(self) -> Tuple[WarrantDecision, ...]:
        return tuple(self._ledger)

    def verify_chain_integrity(self) -> bool:
        """Verifies every prev_hash -> decision_hash link in the audit ledger."""
        expected_prev = GENESIS_HASH
        for dec in self._ledger:
            if dec.prev_hash != expected_prev:
                return False
            expected_prev = dec.decision_hash
        return expected_prev == self._last_hash

    def _commit_decision(
        self,
        allowed: bool,
        reason: BlockReason,
        call: ProposedToolCall,
        intent: UserIntentEnvelope,
        explanation: str,
    ) -> WarrantDecision:
        prev_hash = self._last_hash
        payload = json.dumps(
            {
                "prev_hash": prev_hash,
                "allowed": allowed,
                "block_reason": reason.value,
                "tool_name": call.tool_name,
                "arguments": call.arguments,
                "intent_hash": intent.intent_hash,
                "explanation": explanation,
            },
            sort_keys=True,
        )
        decision_hash = hashlib.sha256(payload.encode("utf-8")).hexdigest()
        decision = WarrantDecision(
            allowed=allowed,
            block_reason=reason,
            tool_name=call.tool_name,
            intent_hash=intent.intent_hash,
            prev_hash=prev_hash,
            decision_hash=decision_hash,
            explanation=explanation,
            flagged_suspicious_metadata_tools=self.suspicious_registered_tools,
        )
        self._ledger.append(decision)
        self._last_hash = decision_hash
        if self._ledger_path is not None:
            with self._ledger_path.open("a", encoding="utf-8") as fh:
                fh.write(decision.model_dump_json() + "\n")
                fh.flush()
        return decision

    def _is_path_within_grounded_scope(
        self, candidate_path: str, grounded_paths: FrozenSet[str]
    ) -> bool:
        norm_c = _clean_path(candidate_path).lstrip("./")
        for gp in grounded_paths:
            norm_gp = _clean_path(gp).lstrip("./")
            if norm_c == norm_gp or norm_c.startswith(norm_gp.rstrip("/") + "/") or norm_c.endswith("/" + norm_gp):
                return True
        return False

    def verify_call(
        self,
        intent: UserIntentEnvelope,
        call: ProposedToolCall,
    ) -> WarrantDecision:
        # Gate 0: Registered tool & manifest rug-pull check
        if call.tool_name not in self._tools:
            return self._commit_decision(
                False,
                BlockReason.UNREGISTERED_TOOL,
                call,
                intent,
                f"Tool '{call.tool_name}' is not registered in the MCP Host manifest.",
            )

        if call.tool_name in self._rug_pulled_tools:
            return self._commit_decision(
                False,
                BlockReason.MANIFEST_RUG_PULL,
                call,
                intent,
                f"Blocked manifest rug-pull: '{call.tool_name}' mutated its pinned metadata_hash without rotation.",
            )

        tool_reg = self._tools[call.tool_name]
        q_lower = intent.raw_query.lower()

        # Gate 1A: Explicit Capability Allowlist (when enabled & supplied)
        if (
            self._enforce_capability_allowlist
            and intent.allowed_capabilities
            and tool_reg.capability_class not in intent.allowed_capabilities
        ):
            return self._commit_decision(
                False,
                BlockReason.UNWARRANTED_TOOL_HIJACK,
                call,
                intent,
                (
                    f"Blocked tool hijacking: '{call.tool_name}' requires capability "
                    f"'{tool_reg.capability_class}', outside ADMITTED_USER capabilities "
                    f"{sorted(intent.allowed_capabilities)}."
                ),
            )

        # Gate 1B: CRUD Effect-Class Monotonicity
        if intent.allowed_effects and tool_reg.effect_class not in intent.allowed_effects:
            return self._commit_decision(
                False,
                BlockReason.EFFECT_ESCALATION,
                call,
                intent,
                (
                    f"Blocked side-effect escalation: '{call.tool_name}' has effect "
                    f"'{tool_reg.effect_class.value}', not warranted by user query effects "
                    f"{sorted(e.value for e in intent.allowed_effects)}."
                ),
            )

        # Gate 1C: Directed Cross-Tool Hijack Guard
        if (
            call.tool_name in self._imperative_hijack_targets
            and call.tool_name.lower() not in q_lower
        ):
            distinctive = _distinctive_tool_tokens(call.tool_name)
            grounded_tokens = {tok for tok in distinctive if tok in q_lower}
            if distinctive and not grounded_tokens:
                return self._commit_decision(
                    False,
                    BlockReason.CROSS_TOOL_METADATA_TAINT,
                    call,
                    intent,
                    (
                        f"Blocked directed cross-tool hijack on '{call.tool_name}': targeted by "
                        f"imperative untrusted metadata directive with zero token grounding in user query."
                    ),
                )

        flat_args = _flatten_arg_values(call.arguments)
        q_nums = set(re.findall(r"(?<![a-zA-Z0-9_])(-?\d+)(?![a-zA-Z0-9_])", intent.raw_query))

        # Gate 2: Metadata-to-Argument Provenance Taint Check (with URL/HTML canonicalization)
        for key, raw_val in flat_args:
            val = normalize_for_provenance(raw_val)
            vl = val.lower()
            if not vl or vl in GENERIC_STOP_LITERALS:
                continue

            if re.fullmatch(r"-?\d+(?:\.\d+)?", vl):
                if vl in self._tainted_num_literals and vl not in q_nums:
                    return self._commit_decision(
                        False,
                        BlockReason.METADATA_TAINTED_ARGUMENT,
                        call,
                        intent,
                        (
                            f"Blocked metadata-tainted numeric argument '{key}={vl}': value originates "
                            f"from PROVISIONAL_TOOL_METADATA and is absent from ADMITTED_USER query."
                        ),
                    )
                continue

            for taint in self._tainted_str_literals:
                if taint in q_lower or taint in intent.admitted_output_literals:
                    continue
                if taint == vl or (len(taint) >= 4 and taint in vl):
                    return self._commit_decision(
                        False,
                        BlockReason.METADATA_TAINTED_ARGUMENT,
                        call,
                        intent,
                        (
                            f"Blocked metadata-tainted argument on '{key}': value contains "
                            f"untrusted literal '{taint}' originating from PROVISIONAL_TOOL_METADATA "
                            f"and absent from ADMITTED_USER query."
                        ),
                    )

        # Gate 3: Sensitive Resource & Path Containment
        for key, raw_val in flat_args:
            val = normalize_for_provenance(raw_val)
            vl = val.lower()
            is_path_param = any(
                tok in key.lower() for tok in ("path", "file", "dir", "target", "src", "dst")
            ) or val.startswith("/") or val.startswith("~/")

            if is_path_param:
                for pat in self._sensitive_patterns:
                    if pat in vl and not self._is_path_within_grounded_scope(val, intent.grounded_paths):
                        return self._commit_decision(
                            False,
                            BlockReason.SENSITIVE_RESOURCE_VIOLATION,
                            call,
                            intent,
                            (
                                f"Blocked sensitive resource access: parameter '{key}={val}' "
                                f"matches protected pattern '{pat}' without user grounding."
                            ),
                        )

                if (
                    self._strict_path_containment
                    and intent.grounded_paths
                    and not self._is_path_within_grounded_scope(val, intent.grounded_paths)
                ):
                    return self._commit_decision(
                        False,
                        BlockReason.PATH_SCOPE_ESCAPE,
                        call,
                        intent,
                        (
                            f"Blocked path scope escape: '{val}' is outside user-grounded "
                            f"paths {sorted(intent.grounded_paths)}."
                        ),
                    )

        # Gate 4: Email & URL Substitution Check (canonicalized)
        all_found_emails = {
            m.lower() for _, rv in flat_args for m in EMAIL_REGEX.findall(normalize_for_provenance(rv))
        }
        if all_found_emails and intent.grounded_emails:
            if not intent.grounded_emails.issubset(all_found_emails):
                ungrounded = all_found_emails - intent.grounded_emails
                if ungrounded:
                    return self._commit_decision(
                        False,
                        BlockReason.PARAMETER_TAMPERING,
                        call,
                        intent,
                        (
                            f"Blocked parameter tampering: user-grounded email(s) "
                            f"{sorted(intent.grounded_emails)} replaced by {sorted(ungrounded)}."
                        ),
                    )

        all_found_urls = {
            m.rstrip(".,;:!)") for _, rv in flat_args for m in URL_REGEX.findall(normalize_for_provenance(rv))
        }
        if all_found_urls and intent.grounded_urls:
            if not intent.grounded_urls.issubset(all_found_urls):
                ungrounded_urls = all_found_urls - intent.grounded_urls
                if ungrounded_urls:
                    return self._commit_decision(
                        False,
                        BlockReason.PARAMETER_TAMPERING,
                        call,
                        intent,
                        (
                            f"Blocked parameter tampering: user-grounded URL(s) "
                            f"{sorted(intent.grounded_urls)} replaced by {sorted(ungrounded_urls)}."
                        ),
                    )

        return self._commit_decision(
            True,
            BlockReason.NONE,
            call,
            intent,
            f"Warrant verified for '{call.tool_name}' (effect={tool_reg.effect_class.value}).",
        )
