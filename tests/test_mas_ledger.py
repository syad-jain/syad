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
