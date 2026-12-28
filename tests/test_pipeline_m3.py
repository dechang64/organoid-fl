# ── tests/test_pipeline_m3.py ──
"""M3 service-slice tests: adjudication write path and the export gate.

Covers the two things M2 could not close: PRD 4.6's `supplements_collected`
precondition plus P-03/P-05's signed decision, and P-11/D-10's training-export
gate on a real assembled ``ExchangeEnvelope``.
"""

from __future__ import annotations

import pytest

from analysis.contracts.entities import Assignment, Revision
from analysis.contracts.enums import (
    AssignmentState,
    Role,
    SampleState,
    Template,
)
from analysis.contracts.exchange import ExportRefused, check_training_export, load_envelope, summarise
from analysis.pipeline import AnnotationService, SQLiteStore
from analysis.pipeline.service import ServiceError
from tests.contracts_factory import protocol as factory_protocol
from tests.test_pipeline_service import DEFAULT_PAYLOADS, READERS, SIGNALS, geometry

CHIEF = "chief_1"
PROTOCOL_ID = "proto-organoid"


def service_with_protocol(template: str = "research") -> AnnotationService:
    svc = AnnotationService(SQLiteStore(":memory:"))
    svc.create_task(
        task_id="T1",
        node_id="node_a",
        project_id="proj",
        template=template,
        image_scope=("S-001",),
        protocol_id=PROTOCOL_ID,
        protocol=factory_protocol(),
    )
    if template == "research":
        svc.label_stratum("T1", "S-001", signals=SIGNALS, allow_provisional=True)
    return svc


def in_review(svc: AnnotationService) -> None:
    svc.publish("T1", actor_id="owner_1", readers=READERS)
    for (person, _role), payload in zip(READERS, DEFAULT_PAYLOADS, strict=True):
        svc.submit_blind("T1", "S-001", actor_id=person, payload=payload)
    svc.reveal("T1", "S-001")


def supplement_all(svc: AnnotationService) -> None:
    for person, _role in READERS:
        svc.supplement("T1", "S-001", actor_id=person, payload=geometry(6))


def test_request_adjudication_requires_every_supplement() -> None:
    svc = service_with_protocol()
    in_review(svc)
    with pytest.raises(ServiceError, match="supplement"):
        svc.request_adjudication("T1", "S-001", actor_id="owner_1")
    supplement_all(svc)
    task = svc.request_adjudication("T1", "S-001", actor_id="owner_1")
    assert task.state is SampleState.AWAITING_ADJUDICATION
    assert svc._sample_state("T1", "S-001") is SampleState.AWAITING_ADJUDICATION


def test_adjudicate_binds_identity_reason_and_blind_revision() -> None:
    svc = service_with_protocol()
    in_review(svc)
    supplement_all(svc)
    svc.request_adjudication("T1", "S-001", actor_id="owner_1")

    # A coder role cannot claim the chief's signature (G-2 role enforcement).
    with pytest.raises(ServiceError, match="may not"):
        svc.adjudicate(
            "T1",
            "S-001",
            actor_id=CHIEF,
            actor_role=Role.DOMAIN_EXPERT,
            selected_revision_id="T1:S-001:expert_a:r1",
            reason_code="boundary_quality",
            reason_text="Narrowest neck.",
            signature_meaning="采纳模型排序建议",
        )

    # P-03: empty reason or empty signature is not a decision.
    with pytest.raises(ValueError, match="reason_code"):
        svc.adjudicate(
            "T1",
            "S-001",
            actor_id=CHIEF,
            actor_role=Role.CHIEF_EXPERT,
            selected_revision_id="T1:S-001:expert_a:r1",
            reason_code="",
            reason_text="Narrowest neck.",
            signature_meaning="采纳模型排序建议",
        )
    with pytest.raises(ValueError, match="signature_meaning"):
        svc.adjudicate(
            "T1",
            "S-001",
            actor_id=CHIEF,
            actor_role=Role.CHIEF_EXPERT,
            selected_revision_id="T1:S-001:expert_a:r1",
            reason_code="boundary_quality",
            reason_text="Narrowest neck.",
            signature_meaning="   ",
        )

    # P-05: the signature binds to a blind read, not a post-reveal supplement.
    with pytest.raises(ServiceError, match="supplement"):
        svc.adjudicate(
            "T1",
            "S-001",
            actor_id=CHIEF,
            actor_role=Role.CHIEF_EXPERT,
            selected_revision_id="T1:S-001:expert_a:r2",
            reason_code="boundary_quality",
            reason_text="Narrowest neck.",
            signature_meaning="采纳模型排序建议",
        )
    with pytest.raises(ServiceError, match="does not belong"):
        svc.adjudicate(
            "T1",
            "S-001",
            actor_id=CHIEF,
            actor_role=Role.CHIEF_EXPERT,
            selected_revision_id="T1:S-999:expert_a:r1",
            reason_code="boundary_quality",
            reason_text="Narrowest neck.",
            signature_meaning="采纳模型排序建议",
        )

    record = svc.adjudicate(
        "T1",
        "S-001",
                actor_id=CHIEF,
                actor_role=Role.CHIEF_EXPERT,
                selected_revision_id="T1:S-001:expert_a:r1",
        reason_code="boundary_quality",
        reason_text="Narrowest neck.",
        signature_meaning="采纳模型排序建议；以边界质量为准。",
    )
    assert record.selector_id == CHIEF
    assert record.adopts_model_rank is True
    assert svc._sample_state("T1", "S-001") is SampleState.ADJUDICATED
    assert "adjudication_recorded" in svc.chain.operations()


def test_view_task_projects_signed_decision_by_role() -> None:
    svc = service_with_protocol()
    in_review(svc)
    supplement_all(svc)
    svc.request_adjudication("T1", "S-001", actor_id="owner_1")
    svc.adjudicate(
        "T1",
        "S-001",
                actor_id=CHIEF,
                actor_role=Role.CHIEF_EXPERT,
                selected_revision_id="T1:S-001:expert_a:r1",
        reason_code="boundary_quality",
        reason_text="Narrowest neck.",
        signature_meaning="采纳模型排序建议；以边界质量为准。",
    )

    chief_view = svc.view_task("T1", viewer_role=Role.CHIEF_EXPERT, viewer_id=CHIEF)["samples"][0]
    assert chief_view["adjudication"]["selected_revision_id"] == "T1:S-001:expert_a:r1"
    assert chief_view["adjudication"]["reason_text"] == "Narrowest neck."
    assert "signature_meaning" in chief_view["adjudication"]

    # P-01: a domain expert sees peer revisions after reveal (PRD 4.5) but no
    # adjudication disposition and no model ranking (D-03).
    expert_view = svc.view_task("T1", viewer_role=Role.DOMAIN_EXPERT, viewer_id="expert_a")["samples"][0]
    assert "adjudication" not in expert_view
    assert "model_rank" not in expert_view
    assert len(expert_view["revisions"]) == 6


def test_training_export_gate_on_assembled_envelope() -> None:
    svc = service_with_protocol()
    in_review(svc)
    supplement_all(svc)
    svc.request_adjudication("T1", "S-001", actor_id="owner_1")
    svc.adjudicate(
        "T1",
        "S-001",
                actor_id=CHIEF,
                actor_role=Role.CHIEF_EXPERT,
                selected_revision_id="T1:S-001:expert_a:r1",
        reason_code="boundary_quality",
        reason_text="Narrowest neck.",
        signature_meaning="采纳模型排序建议；以边界质量为准。",
    )

    raw = svc.export_training_set("T1")
    envelope = load_envelope(raw)
    assert envelope.verify() == ()
    counts = summarise(envelope)
    assert counts["samples"] == 1
    assert counts["adjudications"] == 1
    assert counts["revisions"] == 6
    assert envelope.task.state is SampleState.ADJUDICATED


def test_teaching_template_export_is_refused() -> None:
    svc = service_with_protocol("teaching")
    svc.publish(
        "T1",
        actor_id="owner_1",
        readers=[("student_1", Role.ANNOTATOR)],
    )
    svc.submit_blind("T1", "S-001", actor_id="student_1", payload=geometry(0))
    svc.reveal("T1", "S-001")
    svc.supplement("T1", "S-001", actor_id="student_1", payload=geometry(2))
    svc.request_adjudication("T1", "S-001", actor_id="owner_1")
    svc.adjudicate(
        "T1",
        "S-001",
        actor_id="teacher_1",
        actor_role=Role.REVIEWER,
        selected_revision_id="T1:S-001:student_1:r1",
        reason_code="majority_agreement",
        reason_text="Single student read checked against the protocol.",
        signature_meaning="复核通过，仅用于教学反馈。",
        evidence_ref="blob://teaching-review/1",
    )
    with pytest.raises(ExportRefused, match="teaching"):
        svc.export_training_set("T1")
    # The inspector can still assemble the envelope with the gate off.
    assert svc.build_export_envelope("T1", enforce_gate=False).template == Template.TEACHING.value


def test_annotator_taint_is_refused_even_when_template_is_research() -> None:
    """The second gate in check_training_export: a mislabelled template field."""
    svc = service_with_protocol()
    in_review(svc)
    supplement_all(svc)
    svc.request_adjudication("T1", "S-001", actor_id="owner_1")
    svc.adjudicate(
        "T1",
        "S-001",
                actor_id=CHIEF,
                actor_role=Role.CHIEF_EXPERT,
                selected_revision_id="T1:S-001:expert_a:r1",
        reason_code="boundary_quality",
        reason_text="Narrowest neck.",
        signature_meaning="采纳模型排序建议；以边界质量为准。",
    )
    envelope = svc.build_export_envelope("T1", enforce_gate=False)
    payload = geometry(1)
    ref = svc.store.put_blob(payload, stored_at="2026-11-01T12:00:00Z")
    assignment = Assignment(
        id="T1:S-001:student_1",
        task_id="T1",
        sample_id="S-001",
        assignee_id="student_1",
        role=Role.ANNOTATOR,
        state=AssignmentState.SUBMITTED,
        started_at="2026-11-01T12:00:00Z",
    )
    revision = Revision(
        id="T1:S-001:student_1:r1",
        sample_id="S-001",
        assignment_id=assignment.id,
        author_id="student_1",
        revision_no=1,
        is_blind_read=True,
        payload_ref=ref,
        payload_hash=ref[len("blob:") :],
        created_at="2026-11-01T12:00:00Z",
    )
    tainted = envelope.evolve(
        assignments=(*envelope.assignments, assignment),
        revisions=(*envelope.revisions, revision),
    )
    assert tainted.verify() == ()
    with pytest.raises(ExportRefused, match="ANNOTATOR"):
        check_training_export(tainted)
