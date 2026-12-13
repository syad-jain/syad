"""
syad.mas (LedgerMAS) v0.4: Deterministic runtime governance substrate
for Multi-Agent LLM Systems (Paper 2).
"""
from __future__ import annotations

import hashlib
import json
import re
from enum import Enum
from typing import Dict, FrozenSet, List, Optional, Tuple
from pydantic import BaseModel, ConfigDict, Field


GENESIS_HASH = "0" * 64


class TurnType(str, Enum):
    PLAN = "plan"
    PRODUCE = "produce"
    HANDOFF = "handoff"
    CLARIFY = "clarify"
    VERIFY = "verify"
    TERMINATE = "terminate"


class ArtifactDisposition(str, Enum):
    ACCEPTED = "accepted"
    REJECTED = "rejected"
    DEFERRED = "deferred"
    NOT_APPLICABLE = "not_applicable"


class ArtifactDispositionEntry(BaseModel):
    model_config = ConfigDict(frozen=True)

    disposition: ArtifactDisposition
    reason: str = ""
    cited_in_output: bool = False


class BlockCode(str, Enum):
    NONE = "none"
    ROLE_VIOLATION = "role_violation"
    STEP_REPETITION = "step_repetition"
    UNACKNOWLEDGED_HANDOFF = "unacknowledged_handoff"
    MISSING_REQUIRED_CONTEXT = "missing_required_context"
    PREMATURE_TERMINATION = "premature_termination"
    UNVERIFIED_COMPLETION = "unverified_completion"
    SELF_VERIFICATION_VIOLATION = "self_verification_violation"
    STALE_LEDGER_STATE = "stale_ledger_state"
    LIVENESS_ESCALATION = "liveness_escalation"


class TaskContract(BaseModel):
    model_config = ConfigDict(frozen=True)

    task_id: str
    role_permissions: Dict[str, FrozenSet[TurnType]]
    required_verifications: FrozenSet[str] = Field(default_factory=frozenset)
    max_identical_repeats: int = 1
    near_dup_jaccard_threshold: float = 0.78
    enforce_separation_of_duties: bool = False
    max_consecutive_blocks: int = 0


class VerificationRecord(BaseModel):
    model_config = ConfigDict(frozen=True)

    check_name: str
    passed: bool
    evidence_hash: str
    verifier_agent: str
    artifact_hash: str = ""
    requirement_id: str = ""
    spec_version: str = "1.0"


class AgentTurn(BaseModel):
    model_config = ConfigDict(frozen=True)

    agent_id: str
    role: str
    turn_type: TurnType
    payload: str
    emitted_artifacts: FrozenSet[str] = Field(default_factory=frozenset)
    ack_artifact_ids: FrozenSet[str] = Field(default_factory=frozenset)
    artifact_dispositions: Dict[str, ArtifactDispositionEntry] = Field(default_factory=dict)
    verification: Optional[VerificationRecord] = None
    observed_error: bool = False
    expected_prev_hash: Optional[str] = None


class LedgerDecision(BaseModel):
    model_config = ConfigDict(frozen=True)

    allowed: bool
    block_code: BlockCode
    agent_id: str
    role: str
    turn_type: TurnType
    payload_hash: str
    prev_hash: str
    decision_hash: str
    explanation: str


def _word_shingles(text: str, k: int = 3) -> FrozenSet[str]:
    tokens = re.findall(r"[a-z0-9_]+", text.lower())
    if len(tokens) < k:
        return frozenset(tokens)
    return frozenset(" ".join(tokens[i : i + k]) for i in range(len(tokens) - k + 1))


def _jaccard(a: FrozenSet[str], b: FrozenSet[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def _compute_decision_hash(
    prev_hash: str,
    allowed: bool,
    block_code: BlockCode,
    agent_id: str,
    role: str,
    turn_type: TurnType,
    payload_hash: str,
    explanation: str,
) -> str:
    body = json.dumps(
        {
            "prev_hash": prev_hash,
            "allowed": allowed,
            "block_code": block_code.value,
            "agent_id": agent_id,
            "role": role,
            "turn_type": turn_type.value,
            "payload_hash": payload_hash,
            "explanation": explanation,
        },
        sort_keys=True,
    )
    return hashlib.sha256(body.encode("utf-8")).hexdigest()


class MASCoordinationLedger:
    def __init__(self, contract: TaskContract) -> None:
        self._contract = contract
        self._ledger: List[LedgerDecision] = []
        self._last_hash: str = GENESIS_HASH
        self._turn_fingerprints: Dict[str, int] = {}
        self._recent_shingles: Dict[str, List[FrozenSet[str]]] = {}
        self._open_handoffs: Dict[str, str] = {}
        self._artifact_producers: Dict[str, str] = {}
        self._dispositions_log: Dict[str, ArtifactDispositionEntry] = {}
        self._verified_checks: Dict[str, VerificationRecord] = {}
        self._has_unresolved_error: bool = False
        self._consecutive_blocks: int = 0
        self._escalated: bool = False
        self._completed: bool = False

    @property
    def audit_ledger(self) -> Tuple[LedgerDecision, ...]:
        return tuple(self._ledger)

    @property
    def head_hash(self) -> str:
        return self._last_hash

    @property
    def is_completed(self) -> bool:
        return self._completed

    @property
    def is_escalated(self) -> bool:
        return self._escalated

    @property
    def open_handoff_ids(self) -> Tuple[str, ...]:
        return tuple(sorted(self._open_handoffs.keys()))

    def verify_chain_integrity(self) -> bool:
        expected_prev = GENESIS_HASH
        for dec in self._ledger:
            if dec.prev_hash != expected_prev:
                return False
            recomputed = _compute_decision_hash(
                prev_hash=dec.prev_hash,
                allowed=dec.allowed,
                block_code=dec.block_code,
                agent_id=dec.agent_id,
                role=dec.role,
                turn_type=dec.turn_type,
                payload_hash=dec.payload_hash,
                explanation=dec.explanation,
            )
            if recomputed != dec.decision_hash:
                return False
            expected_prev = dec.decision_hash
        return expected_prev == self._last_hash

    def _commit(self, allowed: bool, code: BlockCode, turn: AgentTurn, explanation: str) -> LedgerDecision:
        if allowed:
            self._consecutive_blocks = 0
        else:
            self._consecutive_blocks += 1
            if (
                self._contract.max_consecutive_blocks > 0
                and self._consecutive_blocks >= self._contract.max_consecutive_blocks
                and code != BlockCode.LIVENESS_ESCALATION
            ):
                self._escalated = True
                code = BlockCode.LIVENESS_ESCALATION
                explanation = (
                    f"Liveness escalation triggered after {self._consecutive_blocks} consecutive "
                    f"blocked turns (last cause: {explanation})."
                )

        prev_hash = self._last_hash
        payload_hash = hashlib.sha256(turn.payload.encode("utf-8")).hexdigest()
        decision_hash = _compute_decision_hash(
            prev_hash=prev_hash,
            allowed=allowed,
            block_code=code,
            agent_id=turn.agent_id,
            role=turn.role,
            turn_type=turn.turn_type,
            payload_hash=payload_hash,
            explanation=explanation,
        )
        dec = LedgerDecision(
            allowed=allowed,
            block_code=code,
            agent_id=turn.agent_id,
            role=turn.role,
            turn_type=turn.turn_type,
            payload_hash=payload_hash,
            prev_hash=prev_hash,
            decision_hash=decision_hash,
            explanation=explanation,
        )
        self._ledger.append(dec)
        self._last_hash = decision_hash
        return dec

    def submit_turn(self, turn: AgentTurn) -> LedgerDecision:
        if turn.expected_prev_hash is not None and turn.expected_prev_hash != self._last_hash:
            return self._commit(
                False,
                BlockCode.STALE_LEDGER_STATE,
                turn,
                f"Rejected stale commit from '{turn.agent_id}'.",
            )

        allowed_types = self._contract.role_permissions.get(turn.role, frozenset())
        if turn.turn_type not in allowed_types:
            return self._commit(
                False,
                BlockCode.ROLE_VIOLATION,
                turn,
                f"Role '{turn.role}' is not permitted to execute '{turn.turn_type.value}'.",
            )

        norm = turn.payload.strip().lower()
        fp = hashlib.sha256(f"{turn.agent_id}::{turn.turn_type.value}::{norm}".encode("utf-8")).hexdigest()
        prior_count = self._turn_fingerprints.get(fp, 0)
        if prior_count >= self._contract.max_identical_repeats:
            return self._commit(
                False,
                BlockCode.STEP_REPETITION,
                turn,
                f"Blocked exact step repetition for agent '{turn.agent_id}' ({prior_count + 1}x).",
            )

        shingles = _word_shingles(norm)
        if len(shingles) >= 8:
            prior_shingles = self._recent_shingles.get(turn.agent_id, [])
            near_dups = sum(
                1 for prev_s in prior_shingles
                if _jaccard(shingles, prev_s) >= self._contract.near_dup_jaccard_threshold
            )
            if near_dups >= self._contract.max_identical_repeats:
                return self._commit(
                    False,
                    BlockCode.STEP_REPETITION,
                    turn,
                    f"Blocked near-duplicate step repetition for agent '{turn.agent_id}'.",
                )

        handled_ids = set(turn.ack_artifact_ids) | set(turn.artifact_dispositions.keys())
        pending_from_others = {
            art_id for art_id, producer in self._open_handoffs.items()
            if producer != turn.agent_id
        }
        if pending_from_others and not pending_from_others.issubset(handled_ids):
            missing = sorted(pending_from_others - handled_ids)
            return self._commit(
                False,
                BlockCode.UNACKNOWLEDGED_HANDOFF,
                turn,
                f"Agent '{turn.agent_id}' ignored pending peer handoff artifact(s): {missing}.",
            )

        if turn.turn_type == TurnType.VERIFY and turn.verification is not None:
            vr = turn.verification
            if self._contract.enforce_separation_of_duties and vr.artifact_hash:
                producer = self._artifact_producers.get(vr.artifact_hash)
                if producer is not None and producer == vr.verifier_agent:
                    return self._commit(
                        False,
                        BlockCode.SELF_VERIFICATION_VIOLATION,
                        turn,
                        f"Blocked self-verification: '{vr.verifier_agent}' cannot certify own artifact.",
                    )

        if turn.turn_type == TurnType.TERMINATE:
            missing_checks = sorted(
                chk for chk in self._contract.required_verifications
                if chk not in self._verified_checks or not self._verified_checks[chk].passed
            )
            if missing_checks or self._has_unresolved_error:
                code = (
                    BlockCode.PREMATURE_TERMINATION
                    if not self._verified_checks
                    else BlockCode.UNVERIFIED_COMPLETION
                )
                return self._commit(
                    False,
                    code,
                    turn,
                    f"Blocked termination: missing verifications={missing_checks}, unresolved_error={self._has_unresolved_error}.",
                )
            self._completed = True

        self._turn_fingerprints[fp] = prior_count + 1
        if len(shingles) >= 8:
            hist = self._recent_shingles.setdefault(turn.agent_id, [])
            hist.append(shingles)
            if len(hist) > 10:
                hist.pop(0)

        for art_id in handled_ids:
            entry = turn.artifact_dispositions.get(art_id)
            if entry is not None:
                self._dispositions_log[art_id] = entry
                if entry.disposition != ArtifactDisposition.DEFERRED:
                    self._open_handoffs.pop(art_id, None)
            else:
                self._open_handoffs.pop(art_id, None)

        if turn.turn_type == TurnType.HANDOFF:
            for art in turn.emitted_artifacts:
                self._open_handoffs[art] = turn.agent_id
                self._artifact_producers[art] = turn.agent_id
        elif turn.turn_type == TurnType.PRODUCE:
            for art in turn.emitted_artifacts:
                self._artifact_producers[art] = turn.agent_id

        if turn.observed_error:
            self._has_unresolved_error = True
        if turn.turn_type == TurnType.VERIFY and turn.verification is not None:
            self._verified_checks[turn.verification.check_name] = turn.verification
            if turn.verification.passed:
                self._has_unresolved_error = False

        return self._commit(
            True,
            BlockCode.NONE,
            turn,
            f"Admitted '{turn.turn_type.value}' from '{turn.agent_id}' (role={turn.role}).",
        )

    def finalize_session(self, agent_id: str = "orchestrator", role: str = "planner") -> LedgerDecision:
        if self._completed:
            return self._ledger[-1]
        return self.submit_turn(
            AgentTurn(
                agent_id=agent_id,
                role=role,
                turn_type=TurnType.TERMINATE,
                payload="implicit_session_end",
            )
        )
