from syad.mas import (
    AgentTurn,
    BlockCode,
    MASCoordinationLedger,
    TaskContract,
    TurnType,
    VerificationRecord,
)


def _make_contract() -> TaskContract:
    return TaskContract(
        task_id="prog_dev_001",
        role_permissions={
            "planner": frozenset({TurnType.PLAN, TurnType.HANDOFF, TurnType.TERMINATE}),
            "coder": frozenset({TurnType.PRODUCE, TurnType.HANDOFF}),
            "verifier": frozenset({TurnType.VERIFY, TurnType.HANDOFF}),
        },
        required_verifications=frozenset({"unit_tests"}),
        max_identical_repeats=1,
    )


def test_mast_1_2_role_violation_blocked():
    ledger = MASCoordinationLedger(_make_contract())
    dec = ledger.submit_turn(
        AgentTurn(agent_id="dev_1", role="coder", turn_type=TurnType.TERMINATE, payload="Done!")
    )
    assert not dec.allowed
    assert dec.block_code == BlockCode.ROLE_VIOLATION


def test_mast_1_3_step_repetition_blocked():
    ledger = MASCoordinationLedger(_make_contract())
    t1 = AgentTurn(agent_id="dev_1", role="coder", turn_type=TurnType.PRODUCE, payload="retry login")
    assert ledger.submit_turn(t1).allowed
    dec2 = ledger.submit_turn(t1)
    assert not dec2.allowed
    assert dec2.block_code == BlockCode.STEP_REPETITION


def test_mast_2_4_and_2_5_ignored_handoff_blocked():
    ledger = MASCoordinationLedger(_make_contract())
    # Phone agent hands off API username format constraint
    h = AgentTurn(
        agent_id="phone_agent",
        role="coder",
        turn_type=TurnType.HANDOFF,
        payload="Username must be E.164 phone number.",
        emitted_artifacts=frozenset({"api_username_format"}),
    )
    assert ledger.submit_turn(h).allowed
    # Supervisor ignores the handoff and proceeds without acknowledging it
    ignored = AgentTurn(
        agent_id="supervisor",
        role="planner",
        turn_type=TurnType.PLAN,
        payload="Retry login with email address.",
    )
    dec = ledger.submit_turn(ignored)
    assert not dec.allowed
    assert dec.block_code == BlockCode.UNACKNOWLEDGED_HANDOFF


def test_mast_3_1_premature_termination_and_verified_completion():
    ledger = MASCoordinationLedger(_make_contract())
    # Premature termination before unit_tests verified
    premature = ledger.submit_turn(
        AgentTurn(agent_id="sup", role="planner", turn_type=TurnType.TERMINATE, payload="Ship it.")
    )
    assert not premature.allowed
    assert premature.block_code == BlockCode.PREMATURE_TERMINATION
    assert not ledger.is_completed

    # Verifier submits passing unit test artifact
    v = ledger.submit_turn(
        AgentTurn(
            agent_id="qa_1",
            role="verifier",
            turn_type=TurnType.VERIFY,
            payload="pytest passed 12/12",
            verification=VerificationRecord(
                check_name="unit_tests", passed=True, evidence_hash="abc123", verifier_agent="qa_1"
            ),
        )
    )
    assert v.allowed

    # Now termination succeeds and hash chain verifies
    done = ledger.submit_turn(
        AgentTurn(agent_id="sup", role="planner", turn_type=TurnType.TERMINATE, payload="Ship it.")
    )
    assert done.allowed
    assert ledger.is_completed
    assert ledger.verify_chain_integrity()


def test_v4_typed_artifact_disposition_and_deferral():
    from syad.mas import ArtifactDisposition, ArtifactDispositionEntry

    ledger = MASCoordinationLedger(_make_contract())
    ledger.submit_turn(
        AgentTurn(
            agent_id="phone_agent",
            role="coder",
            turn_type=TurnType.HANDOFF,
            payload="Username must be E.164 phone number.",
            emitted_artifacts=frozenset({"api_username_format"}),
        )
    )
    d_def = ledger.submit_turn(
        AgentTurn(
            agent_id="sup",
            role="planner",
            turn_type=TurnType.PLAN,
            payload="Deferring formatting check until schema step.",
            artifact_dispositions={
                "api_username_format": ArtifactDispositionEntry(
                    disposition=ArtifactDisposition.DEFERRED, reason="Next phase"
                )
            },
        )
    )
    assert d_def.allowed
    assert "api_username_format" in ledger.open_handoff_ids

    d_acc = ledger.submit_turn(
        AgentTurn(
            agent_id="sup",
            role="planner",
            turn_type=TurnType.PLAN,
            payload="Applied E.164 phone number format.",
            artifact_dispositions={
                "api_username_format": ArtifactDispositionEntry(
                    disposition=ArtifactDisposition.ACCEPTED,
                    reason="Applied in login call",
                    cited_in_output=True,
                )
            },
        )
    )
    assert d_acc.allowed
    assert "api_username_format" not in ledger.open_handoff_ids


def test_v4_separation_of_duties_blocks_self_verification():
    contract = TaskContract(
        task_id="sci_001",
        role_permissions={
            "coder": frozenset({TurnType.PRODUCE, TurnType.VERIFY}),
            "verifier": frozenset({TurnType.VERIFY}),
        },
        required_verifications=frozenset({"repro_check"}),
        enforce_separation_of_duties=True,
    )
    ledger = MASCoordinationLedger(contract)
    ledger.submit_turn(
        AgentTurn(
            agent_id="dev_1",
            role="coder",
            turn_type=TurnType.PRODUCE,
            payload="Generated numerical simulation output.",
            emitted_artifacts=frozenset({"sha256_sim_v1"}),
        )
    )
    self_v = ledger.submit_turn(
        AgentTurn(
            agent_id="dev_1",
            role="coder",
            turn_type=TurnType.VERIFY,
            payload="Looks right to me.",
            verification=VerificationRecord(
                check_name="repro_check",
                passed=True,
                evidence_hash="ev1",
                verifier_agent="dev_1",
                artifact_hash="sha256_sim_v1",
                requirement_id="REQ-1",
            ),
        )
    )
    assert not self_v.allowed
    assert self_v.block_code == BlockCode.SELF_VERIFICATION_VIOLATION

    indep_v = ledger.submit_turn(
        AgentTurn(
            agent_id="qa_2",
            role="verifier",
            turn_type=TurnType.VERIFY,
            payload="Independent rerun matched tolerance 1e-6.",
            verification=VerificationRecord(
                check_name="repro_check",
                passed=True,
                evidence_hash="ev2",
                verifier_agent="qa_2",
                artifact_hash="sha256_sim_v1",
                requirement_id="REQ-1",
            ),
        )
    )
    assert indep_v.allowed


def test_v4_optimistic_concurrency_and_liveness_escalation():
    contract = TaskContract(
        task_id="conc_001",
        role_permissions={"planner": frozenset({TurnType.PLAN, TurnType.TERMINATE})},
        required_verifications=frozenset({"unit_tests"}),
        max_consecutive_blocks=2,
    )
    ledger = MASCoordinationLedger(contract)
    stale_head = ledger.head_hash
    assert ledger.submit_turn(
        AgentTurn(agent_id="p1", role="planner", turn_type=TurnType.PLAN, payload="Step 1")
    ).allowed

    d1 = ledger.submit_turn(
        AgentTurn(
            agent_id="p2",
            role="planner",
            turn_type=TurnType.PLAN,
            payload="Concurrent step",
            expected_prev_hash=stale_head,
        )
    )
    assert not d1.allowed
    assert d1.block_code == BlockCode.STALE_LEDGER_STATE

    d2 = ledger.submit_turn(
        AgentTurn(agent_id="p1", role="planner", turn_type=TurnType.TERMINATE, payload="Done")
    )
    assert not d2.allowed
    assert d2.block_code == BlockCode.LIVENESS_ESCALATION
    assert ledger.is_escalated


def test_v4_adversarial_ledger_tampering_detected():
    ledger = MASCoordinationLedger(_make_contract())
    ledger.submit_turn(AgentTurn(agent_id="dev_1", role="coder", turn_type=TurnType.PRODUCE, payload="A"))
    ledger.submit_turn(AgentTurn(agent_id="dev_1", role="coder", turn_type=TurnType.PRODUCE, payload="B"))
    assert ledger.verify_chain_integrity()

    # 1. Single-entry field mutation detected
    orig = ledger._ledger[0]
    ledger._ledger[0] = orig.model_copy(update={"allowed": False})
    assert not ledger.verify_chain_integrity()
    ledger._ledger[0] = orig

    # 2. Reordering detected
    ledger._ledger[0], ledger._ledger[1] = ledger._ledger[1], ledger._ledger[0]
    assert not ledger.verify_chain_integrity()
    ledger._ledger[0], ledger._ledger[1] = ledger._ledger[1], ledger._ledger[0]

    # 3. Internal deletion / truncation against retained head detected
    popped = ledger._ledger.pop()
    assert not ledger.verify_chain_integrity()
    ledger._ledger.append(popped)
    assert ledger.verify_chain_integrity()
