# ── tests/test_pipeline_m3_cosign.py ──
"""M3 completion tests: D-09 conditional cosign, P-09 ordering, D-07 gates."""

from __future__ import annotations

import json

import pytest

from analysis.contracts.entities import ModelRank
from analysis.contracts.enums import CosignVerdict, Role, SampleState
from analysis.pipeline import AnnotationService, SQLiteStore
from analysis.pipeline.policy import (
    CosignPolicy,
    GatePolicy,
    GateThreshold,
    controversy_top_fraction_threshold,
    evaluate_gate,
)
from analysis.pipeline.service import ServiceError
from tests.contracts_factory import protocol as factory_protocol
from tests.test_pipeline_service import DEFAULT_PAYLOADS, READERS, SIGNALS, geometry

CHIEF = "chief_1"
COSIGNER = "cosigner_1"
PROTOCOL_ID = "proto-organoid"


def setup_service(tmp_path=None) -> AnnotationService:
    store = SQLiteStore(str(tmp_path / "hitl.db") if tmp_path is not None else ":memory:")
    svc = AnnotationService(store)
    svc.create_task(
        task_id="T1",
        node_id="node_a",
        project_id="proj",
        template="research",
        image_scope=("S-001",),
        protocol_id=PROTOCOL_ID,
        protocol=factory_protocol(),
    )
    svc.label_stratum("T1", "S-001", signals=SIGNALS, allow_provisional=True)
    return svc


def multi_payload(*, second_class: str = "organoid", shift: int = 0) -> bytes:
    """Two-object geometry so Krippendorff alpha has >=2 pairable units."""
    return json.dumps(
        {
            "format": "organoid-geometry-v1",
            "width": 200,
            "height": 200,
            "instances": [
                {
                    "id": "i1",
                    "class_key": "organoid",
                    "rect": [10 + shift, 10, 50 + shift, 50],
                },
                {
                    "id": "i2",
                    "class_key": second_class,
                    "rect": [110, 10, 150, 50],
                },
            ],
        }
    ).encode("utf-8")


AGREEING_PAYLOADS: tuple[bytes, bytes, bytes] = (multi_payload(), multi_payload(), multi_payload())
DISPUTED_PAYLOADS: tuple[bytes, bytes, bytes] = (
    multi_payload(),
    multi_payload(),
    multi_payload(second_class="spheroid"),
)


def to_awaiting_adjudication(
    svc: AnnotationService, *, payloads=DEFAULT_PAYLOADS, supplement_shift: int = 6
) -> None:
    svc.publish("T1", actor_id="owner_1", readers=READERS)
    for (person, _role), payload in zip(READERS, payloads, strict=True):
        svc.submit_blind("T1", "S-001", actor_id=person, payload=payload)
    svc.reveal("T1", "S-001")
    for person, _role in READERS:
        svc.supplement("T1", "S-001", actor_id=person, payload=geometry(supplement_shift))
    svc.request_adjudication("T1", "S-001", actor_id="owner_1")


def sign(svc: AnnotationService, *, reason_code: str = "boundary_quality") -> object:
    return svc.adjudicate(
        "T1",
        "S-001",
        actor_id=CHIEF,
        actor_role=Role.CHIEF_EXPERT,
        selected_revision_id="T1:S-001:expert_a:r1",
        reason_code=reason_code,
        reason_text="Narrowest boundary.",
        signature_meaning="采纳模型排序建议",
    )


# ── pure policy helpers ─────────────────────────────────────────────


def test_top_fraction_is_fail_closed_without_a_distribution() -> None:
    assert controversy_top_fraction_threshold({"S-1": 0.9}, 0.10) is None
    assert controversy_top_fraction_threshold({"S-1": 0.9, "S-2": None}, 0.10) is None
    assert controversy_top_fraction_threshold({"S-1": 0.9, "S-2": 0.1}, 0.50) == 0.9


def test_gate_is_fail_closed_on_missing_or_uncalibrated_metrics() -> None:
    passed, failures = evaluate_gate(None, {"detection_f1": 0.9, "alpha": 0.9})
    assert not passed and "no calibrated threshold" in failures[0]

    threshold = GateThreshold(detection_f1_min=0.75, alpha_min=0.65)
    passed, failures = evaluate_gate(threshold, {"detection_f1": 0.9, "alpha": None})
    assert not passed
    assert any("alpha: not computed" in f for f in failures)

    passed, failures = evaluate_gate(threshold, {"detection_f1": 0.5, "alpha": 0.2})
    assert not passed and len(failures) == 2
    assert any("detection F1" in f for f in failures)
    assert any("Krippendorff alpha" in f for f in failures)

    passed, failures = evaluate_gate(threshold, {"detection_f1": 0.9, "alpha": 0.8})
    assert passed and failures == []


# ── D-09 default off + four triggers ────────────────────────────────


def test_cosign_is_off_by_default() -> None:
    svc = setup_service()
    assert svc.cosign_policy().enabled is False
    to_awaiting_adjudication(svc)
    sign(svc)
    assert svc._sample_state("T1", "S-001") is SampleState.ADJUDICATED


@pytest.mark.parametrize(
    ("reason_code", "expected_rule"),
    [("self_relabel", "chief_self_relabel"), ("chief_reselection", "chief_self_relabel")],
)
def test_cosign_trigger_self_relabel(reason_code: str, expected_rule: str) -> None:
    svc = setup_service()
    svc.set_cosign_policy(CosignPolicy(enabled=True), actor_id="owner_1")
    to_awaiting_adjudication(svc)
    sign(svc, reason_code=reason_code)
    assert svc._sample_state("T1", "S-001") is SampleState.AWAITING_COSIGN
    assert svc.store.get_meta("cosign_rule:T1:S-001") == expected_rule


def test_cosign_trigger_model_rank_last() -> None:
    svc = setup_service()
    svc.set_cosign_policy(CosignPolicy(enabled=True), actor_id="owner_1")
    to_awaiting_adjudication(svc)
    svc.store.put(
        ModelRank(
            id="T1:S-001:rank1",
            sample_id="S-001",
            model_id="m1",
            model_version="v1",
            ranking=("T1:S-001:expert_b:r1", "T1:S-001:expert_a:r1"),
            scores={"T1:S-001:expert_b:r1": 0.9, "T1:S-001:expert_a:r1": 0.1},
            confidence=0.8,
            produced_at="2026-12-27T00:00:00Z",
        )
    )
    sign(svc)
    assert svc._sample_state("T1", "S-001") is SampleState.AWAITING_COSIGN
    assert svc.store.get_meta("cosign_rule:T1:S-001") == "model_rank_last"


def test_cosign_trigger_alpha_below_n_min() -> None:
    svc = setup_service()
    svc.set_cosign_policy(
        CosignPolicy(enabled=True, alpha_min_by_n={3: 1.0}), actor_id="owner_1"
    )
    to_awaiting_adjudication(svc, payloads=DISPUTED_PAYLOADS)
    sign(svc)
    assert svc._sample_state("T1", "S-001") is SampleState.AWAITING_COSIGN
    assert "alpha_below_n_min" in (svc.store.get_meta("cosign_rule:T1:S-001") or "")


def test_cosign_trigger_controversy_top_fraction() -> None:
    svc = setup_service()
    # A small project with two samples; top_fraction=0.5 picks the higher score.
    svc.create_task(
        task_id="T2",
        node_id="node_a",
        project_id="proj",
        template="research",
        image_scope=("S-002",),
        protocol_id=PROTOCOL_ID,
    )
    svc.label_stratum("T2", "S-002", signals=SIGNALS, allow_provisional=True)
    svc.set_cosign_policy(
        CosignPolicy(enabled=True, top_fraction=0.5), actor_id="owner_1"
    )
    to_awaiting_adjudication(svc, payloads=DISPUTED_PAYLOADS)
    # Second sample with zero disagreement (all three coders agree exactly).
    svc.publish("T2", actor_id="owner_1", readers=READERS)
    for person, _role in READERS:
        svc.submit_blind("T2", "S-002", actor_id=person, payload=AGREEING_PAYLOADS[0])
    svc.reveal("T2", "S-002")
    for person, _role in READERS:
        svc.supplement("T2", "S-002", actor_id=person, payload=AGREEING_PAYLOADS[0])
    svc.request_adjudication("T2", "S-002", actor_id="owner_1")

    scores = svc._project_controversy_scores("proj")
    assert scores["T1:S-001"] > scores["T2:S-002"]
    sign(svc)
    rules = svc.store.get_meta("cosign_rule:T1:S-001") or ""
    assert "controversy_top_frac" in rules


# ── P-09 ordering ───────────────────────────────────────────────────


def test_cosign_enforces_p09_order_and_approval() -> None:
    svc = setup_service()
    svc.set_cosign_policy(CosignPolicy(enabled=True), actor_id="owner_1")
    to_awaiting_adjudication(svc)
    sign(svc, reason_code="self_relabel")
    choice = "T1:S-001:expert_b:r1"

    # Before lock: no adjudication, no cosign record, no preannotation.
    before = svc.view_task("T1", viewer_role=Role.COSIGNER, viewer_id=COSIGNER)
    sample = before["samples"][0]
    assert "adjudication" not in sample and "cosign" not in sample

    with pytest.raises(ServiceError, match="COSIGNER"):
        svc.lock_cosign_choice(
            "T1", "S-001", actor_id=COSIGNER, actor_role=Role.DOMAIN_EXPERT, choice=choice
        )
    with pytest.raises(ServiceError, match="blind revision"):
        svc.lock_cosign_choice(
            "T1", "S-001", actor_id=COSIGNER, actor_role=Role.COSIGNER, choice="not-a-revision"
        )

    record = svc.lock_cosign_choice(
        "T1", "S-001", actor_id=COSIGNER, actor_role=Role.COSIGNER, choice=choice
    )
    assert record.blind_choice == choice and record.revealed_at is None
    locked = svc.view_task("T1", viewer_role=Role.COSIGNER, viewer_id=COSIGNER)
    assert "adjudication" not in locked["samples"][0]
    assert locked["samples"][0]["cosign"]["blind_choice"] == choice

    # Reveal happens only after the lock; now the chief's conclusion is visible.
    revealed = svc.reveal_cosign(
        "T1", "S-001", actor_id=COSIGNER, actor_role=Role.COSIGNER
    )
    assert revealed.revealed_at is not None
    after = svc.view_task("T1", viewer_role=Role.COSIGNER, viewer_id=COSIGNER)
    assert after["samples"][0]["adjudication"]["reason_code"] == "self_relabel"

    svc.decide_cosign(
        "T1",
        "S-001",
        actor_id=COSIGNER,
        actor_role=Role.COSIGNER,
        verdict=CosignVerdict.APPROVE,
    )
    assert svc._sample_state("T1", "S-001") is SampleState.ADJUDICATED
    assert svc.chain.verify()["valid"] is True


def test_cosign_rejection_returns_to_chief_with_dissent() -> None:
    svc = setup_service()
    svc.set_cosign_policy(CosignPolicy(enabled=True), actor_id="owner_1")
    to_awaiting_adjudication(svc)
    sign(svc, reason_code="self_relabel")
    choice = "T1:S-001:expert_b:r1"
    svc.lock_cosign_choice(
        "T1", "S-001", actor_id=COSIGNER, actor_role=Role.COSIGNER, choice=choice
    )
    svc.reveal_cosign("T1", "S-001", actor_id=COSIGNER, actor_role=Role.COSIGNER)

    with pytest.raises(ServiceError, match="dissent_text"):
        svc.decide_cosign(
            "T1",
            "S-001",
            actor_id=COSIGNER,
            actor_role=Role.COSIGNER,
            verdict=CosignVerdict.REJECT,
        )
    record = svc.decide_cosign(
        "T1",
        "S-001",
        actor_id=COSIGNER,
        actor_role=Role.COSIGNER,
        verdict=CosignVerdict.REJECT,
        dissent_text="Boundary should follow expert_b's contour.",
    )
    assert svc._sample_state("T1", "S-001") is SampleState.AWAITING_ADJUDICATION
    assert record.dissent_text and record.verdict is CosignVerdict.REJECT


# ── D-07 dataset admission ──────────────────────────────────────────


def test_admission_fails_closed_without_calibration() -> None:
    svc = setup_service()
    to_awaiting_adjudication(svc)
    sign(svc)
    assert svc._sample_state("T1", "S-001") is SampleState.ADJUDICATED
    with pytest.raises(ServiceError, match="PROJECT_OWNER"):
        svc.admit_to_dataset(
            "T1", "S-001", actor_id=CHIEF, actor_role=Role.CHIEF_EXPERT
        )
    passed, failures = svc.admit_to_dataset(
        "T1", "S-001", actor_id="owner_1", actor_role=Role.PROJECT_OWNER
    )
    assert not passed and "no calibrated threshold" in failures[0]
    assert svc._sample_state("T1", "S-001") is SampleState.NEEDS_IMPROVEMENT


def test_admission_passes_and_refuses_with_dimension_reasons() -> None:
    svc = setup_service()
    to_awaiting_adjudication(svc, payloads=AGREEING_PAYLOADS)
    sign(svc)
    svc.set_gate_policy(
        GatePolicy({3: GateThreshold(detection_f1_min=0.75, alpha_min=0.65)}),
        actor_id="owner_1",
    )
    passed, failures = svc.admit_to_dataset(
        "T1", "S-001", actor_id="owner_1", actor_role=Role.PROJECT_OWNER
    )
    assert passed and failures == []
    assert svc._sample_state("T1", "S-001") is SampleState.IN_DATASET

    svc2 = setup_service()
    to_awaiting_adjudication(svc2, payloads=DISPUTED_PAYLOADS)
    sign(svc2)
    svc2.set_gate_policy(
        GatePolicy({3: GateThreshold(detection_f1_min=1.0, alpha_min=1.0)}),
        actor_id="owner_1",
    )
    passed, failures = svc2.admit_to_dataset(
        "T1", "S-001", actor_id="owner_1", actor_role=Role.PROJECT_OWNER
    )
    assert not passed and len(failures) >= 1
    assert any("alpha" in f or "detection F1" in f for f in failures)
    assert svc2._sample_state("T1", "S-001") is SampleState.NEEDS_IMPROVEMENT


def test_policies_survive_restart(tmp_path) -> None:
    svc = setup_service(tmp_path)
    svc.set_cosign_policy(CosignPolicy(enabled=True), actor_id="owner_1")
    svc.set_gate_policy(
        GatePolicy({2: GateThreshold(detection_f1_min=0.75, alpha_min=0.65)}),
        actor_id="owner_1",
    )
    svc.store.close()

    reopened = AnnotationService(SQLiteStore(str(tmp_path / "hitl.db")))
    assert reopened.cosign_policy().enabled is True
    assert reopened.gate_policy().for_n(2) == GateThreshold(0.75, 0.65)
    assert reopened.gate_policy().for_n(3) is None
    assert reopened.chain.verify()["valid"] is True
    reopened.store.close()
