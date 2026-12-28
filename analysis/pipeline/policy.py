# ── analysis/pipeline/policy.py ──
"""Project-level policy inputs for D-07 gates and D-09 conditional cosign.

Neither rule has a silent default that could quietly decide a sample's fate:

* D-09 ships **disabled** (``CosignPolicy.enabled=False``). Enabling it is an
  explicit, audited project action, and the four triggers are derived from
  stored entities plus the project-wide controversy distribution — never from
  a caller-supplied boolean.
* D-07 requires per-redundancy calibration. ``GatePolicy`` has no thresholds
  until the methodology owner supplies them for each N; a missing calibration
  fails closed rather than reusing N=3's number for N=2.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Mapping, Optional

__all__ = [
    "CosignPolicy",
    "GatePolicy",
    "GateThreshold",
    "cosign_triggers",
    "evaluate_gate",
]

#: Reason codes that express "the chief discarded all three independent reads
#: and relabelled" (D-09 trigger 4). Frozen contract has no boolean field for
#: this, so the signed reason code is the evidence.
SELF_RELABEL_REASON_CODES: frozenset[str] = frozenset({"self_relabel", "chief_reselection"})


@dataclass(frozen=True)
class CosignPolicy:
    """D-09 configuration, stored as a signed project-level setting."""

    enabled: bool = False
    top_fraction: float = 0.10
    alpha_min_by_n: Mapping[int, float] = field(default_factory=dict)
    self_relabel_reason_codes: frozenset[str] = SELF_RELABEL_REASON_CODES

    def __post_init__(self) -> None:
        if not 0 < self.top_fraction <= 0.5:
            raise ValueError("top_fraction must be in (0, 0.5]; D-09 targets 10-15%")
        for n, value in self.alpha_min_by_n.items():
            if int(n) < 2:
                raise ValueError(f"alpha floor needs redundancy_n >= 2, got {n!r}")
            if not -1.0 <= float(value) <= 1.0:
                raise ValueError(f"alpha floor for N={n} must be in [-1, 1], got {value!r}")

    def to_dict(self) -> dict[str, Any]:
        return {
            "enabled": self.enabled,
            "top_fraction": self.top_fraction,
            "alpha_min_by_n": {str(k): v for k, v in sorted(self.alpha_min_by_n.items())},
            "self_relabel_reason_codes": sorted(self.self_relabel_reason_codes),
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "CosignPolicy":
        return cls(
            enabled=bool(payload.get("enabled", False)),
            top_fraction=float(payload.get("top_fraction", 0.10)),
            alpha_min_by_n={
                int(k): float(v) for k, v in (payload.get("alpha_min_by_n") or {}).items()
            },
            self_relabel_reason_codes=frozenset(
                payload.get("self_relabel_reason_codes") or SELF_RELABEL_REASON_CODES
            ),
        )


@dataclass(frozen=True)
class GateThreshold:
    """Per-N consistency thresholds (PRD 6.2 / D-07)."""

    detection_f1_min: float
    alpha_min: float
    dice_mean_min: Optional[float] = None

    def __post_init__(self) -> None:
        if not 0.0 <= self.detection_f1_min <= 1.0:
            raise ValueError("detection_f1_min must be in [0, 1]")
        if not -1.0 <= self.alpha_min <= 1.0:
            raise ValueError("alpha_min must be in [-1, 1]")
        if self.dice_mean_min is not None and not 0.0 <= self.dice_mean_min <= 1.0:
            raise ValueError("dice_mean_min must be in [0, 1]")

    def to_dict(self) -> dict[str, Any]:
        result: dict[str, Any] = {
            "detection_f1_min": self.detection_f1_min,
            "alpha_min": self.alpha_min,
        }
        if self.dice_mean_min is not None:
            result["dice_mean_min"] = self.dice_mean_min
        return result

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "GateThreshold":
        return cls(
            detection_f1_min=float(payload["detection_f1_min"]),
            alpha_min=float(payload["alpha_min"]),
            dice_mean_min=(
                None if payload.get("dice_mean_min") is None else float(payload["dice_mean_min"])
            ),
        )


@dataclass(frozen=True)
class GatePolicy:
    """Explicit per-N thresholds. No fallback across N values."""

    thresholds_by_n: Mapping[int, GateThreshold] = field(default_factory=dict)

    def for_n(self, redundancy_n: int) -> Optional[GateThreshold]:
        return self.thresholds_by_n.get(int(redundancy_n))

    def to_dict(self) -> dict[str, Any]:
        return {
            "thresholds_by_n": {
                str(k): v.to_dict() for k, v in sorted(self.thresholds_by_n.items())
            }
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "GatePolicy":
        return cls(
            thresholds_by_n={
                int(k): GateThreshold.from_dict(v)
                for k, v in (payload.get("thresholds_by_n") or {}).items()
            }
        )


def controversy_top_fraction_threshold(
    scores: Mapping[str, Optional[float]], top_fraction: float
) -> Optional[float]:
    """Cutoff for the top ``top_fraction`` of a project's controversy scores.

    Returns ``None`` when fewer than two samples have a score: a single point
    has no distribution, so calling it "the top 10%" would be an invented
    threshold. Fail-closed means no trigger, not a threshold of 0.
    """
    values = sorted(float(v) for v in scores.values() if v is not None)
    if len(values) < 2:
        return None
    k = max(1, math.ceil(top_fraction * len(values)))
    return values[-k]


def cosign_triggers(
    *,
    policy: CosignPolicy,
    sample_id: str,
    controversy_scores: Mapping[str, Optional[float]],
    alpha: Optional[float],
    last_model_rank_revision_id: Optional[str],
    selected_revision_id: str,
    reason_code: str,
    redundancy_n: int,
) -> tuple[str, ...]:
    """Evaluate D-09's four triggers in order; empty tuple when disabled."""
    if not policy.enabled:
        return ()
    hits: list[str] = []

    cutoff = controversy_top_fraction_threshold(controversy_scores, policy.top_fraction)
    score = controversy_scores.get(sample_id)
    if cutoff is not None and score is not None and float(score) >= cutoff:
        hits.append("controversy_top_frac")

    alpha_min = policy.alpha_min_by_n.get(int(redundancy_n))
    if alpha_min is not None and alpha is not None and float(alpha) < alpha_min:
        hits.append("alpha_below_n_min")

    if last_model_rank_revision_id is not None and last_model_rank_revision_id == selected_revision_id:
        hits.append("model_rank_last")

    if reason_code in policy.self_relabel_reason_codes:
        hits.append("chief_self_relabel")

    return tuple(hits)


def evaluate_gate(
    threshold: Optional[GateThreshold],
    metrics: Mapping[str, Optional[float]],
) -> tuple[bool, list[str]]:
    """Return ``(passed, concrete_failures)`` for one sample's admission (D-07).

    A missing metric is a failure, not a zero: ``alpha=None`` means fewer than
    two pairable units, i.e. *no evidence* of agreement, which must never be
    admitted as "agreement passed".
    """
    if threshold is None:
        return False, ["no calibrated threshold for this redundancy_n (D-07)"]

    failures: list[str] = []
    for key, minimum, label in (
        ("detection_f1", threshold.detection_f1_min, "detection F1"),
        ("alpha", threshold.alpha_min, "Krippendorff alpha"),
        ("dice_mean", threshold.dice_mean_min, "mean Dice"),
    ):
        if minimum is None:
            continue
        value = metrics.get(key)
        if value is None:
            failures.append(f"{label}: not computed (fail-closed)")
        elif float(value) < minimum:
            failures.append(f"{label}: {float(value):.4f} < {minimum:.4f}")
    return (not failures), failures
