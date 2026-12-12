from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
from .primitives_v2 import NiksepaLevel, ScopeGranularity


@dataclass(frozen=True)
class HopRecord:
    source_hash: str
    target_hash: str
    conversion_drift: float
    verdict: str  # "COMPATIBLE" | "CONFLICT_CANDIDATE" | "NOT_COMPARABLE" | "UNDETERMINED"


@dataclass(frozen=True)
class ChainProofResult:
    warrant_preserved: bool
    cumulative_drift: float
    failure_reason: str
    hops: Tuple[HopRecord, ...]


def verify_avinabhava_chain(
    hops: List[HopRecord],
    niksepa_levels: List[NiksepaLevel],
    granularities: List[ScopeGranularity],
    max_cumulative_tolerance: float,
) -> ChainProofResult:
    """
    Theorem 2 (Non-Transitive Compositional Soundness):
    A multi-hop chain preserves warrant iff:
      1. Niksepa level is invariant across all nodes;
      2. ScopeGranularity (Eka/Nana & Ogha/Adesha) is invariant across all nodes;
      3. Every hop is pairwise COMPATIBLE;
      4. Cumulative assay/scale conversion drift <= max_cumulative_tolerance.
    """
    if not hops:
        return ChainProofResult(False, 0.0, "Empty chain.", ())

    if len(set(niksepa_levels)) > 1:
        return ChainProofResult(
            warrant_preserved=False,
            cumulative_drift=float("inf"),
            failure_reason="Avinabhava violated: Niksepa level shifted mid-chain.",
            hops=tuple(hops),
        )

    gran_signatures = {
        (g.instance_scope, g.stratification_scope, g.stratum_definition)
        for g in granularities
    }
    if len(gran_signatures) > 1:
        return ChainProofResult(
            warrant_preserved=False,
            cumulative_drift=float("inf"),
            failure_reason="Avinabhava violated: Eka/Nana or Ogha/Adesha scope shifted mid-chain.",
            hops=tuple(hops),
        )

    cumulative_drift = 0.0
    for hop in hops:
        if hop.verdict != "COMPATIBLE":
            return ChainProofResult(
                warrant_preserved=False,
                cumulative_drift=cumulative_drift,
                failure_reason=(
                    f"Chain broken at {hop.source_hash[:8]}->{hop.target_hash[:8]} "
                    f"with verdict '{hop.verdict}'."
                ),
                hops=tuple(hops),
            )
        cumulative_drift += abs(hop.conversion_drift)
        if cumulative_drift > max_cumulative_tolerance:
            return ChainProofResult(
                warrant_preserved=False,
                cumulative_drift=cumulative_drift,
                failure_reason=(
                    f"Non-transitive drift bound exceeded: {cumulative_drift:.4f} > "
                    f"protocol tolerance {max_cumulative_tolerance:.4f}."
                ),
                hops=tuple(hops),
            )

    return ChainProofResult(
        warrant_preserved=True,
        cumulative_drift=cumulative_drift,
        failure_reason="Compositional warrant preserved across all hops.",
        hops=tuple(hops),
    )


@dataclass(frozen=True)
class LatticeNode:
    claim_id: str
    niksepa: NiksepaLevel
    granularity: ScopeGranularity
    estimand_key: str
    theta: float
    std_error: float
    sample_size: Optional[int] = None

    @property
    def precision_weight(self) -> float:
        return 1.0 / (self.std_error ** 2) if self.std_error > 0 else float("inf")


class AlpabahutvaLattice:
    """
    Shatkhandagama-inspired Multi-Claim Synthesis Lattice.
    Partitions claims into mutually comparable strata and applies an Alpabahutva
    partial order (by inverse-variance precision) strictly WITHIN each stratum,
    preserving confirmatory conflicts without flattening incomparable regimes.
    """

    def __init__(self) -> None:
        self._strata: Dict[Tuple[str, str, str, str], List[LatticeNode]] = {}
        self._conflicts: List[Tuple[str, str, str]] = []

    def add_node(self, node: LatticeNode) -> None:
        key = (
            node.niksepa.value,
            node.granularity.instance_scope.value,
            f"{node.granularity.stratification_scope.value}:{node.granularity.stratum_definition or 'ALL'}",
            node.estimand_key,
        )
        self._strata.setdefault(key, []).append(node)

    def record_conflict(self, claim_id_1: str, claim_id_2: str, rationale: str) -> None:
        self._conflicts.append((claim_id_1, claim_id_2, rationale))

    def ranked_strata(self) -> Dict[Tuple[str, str, str, str], List[LatticeNode]]:
        return {
            key: sorted(nodes, key=lambda n: n.precision_weight, reverse=True)
            for key, nodes in self._strata.items()
        }

    @property
    def active_conflicts(self) -> Tuple[Tuple[str, str, str], ...]:
        return tuple(self._conflicts)