# ── tests/test_server_api.py ──
"""HTTP-level tests of the server-side multi-role HITL API (M3).

These assert the properties the MVP could not: identity comes from a signed
bearer token, role comes from persisted assignments or signed platform roles,
``view`` returns a projected payload, and ``export`` refuses teaching data.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from typing import Any

import pytest
from fastapi.testclient import TestClient

from analysis.contracts.enums import Role
from analysis.contracts.exchange import load_envelope
from analysis.pipeline.store import SQLiteStore
from analysis.server.app import (
    Account,
    create_app,
    hash_password,
    issue_token,
    verify_token,
)
from tests.contracts_factory import protocol as factory_protocol
from tests.test_pipeline_service import SIGNALS

SECRET = "test-only-signing-secret"
PROTOCOL = factory_protocol()
GEOMETRY_A = {
    "format": "organoid-geometry-v1",
    "width": 200,
    "height": 200,
    "instances": [{"id": "i1", "class_key": "organoid", "rect": [10, 10, 50, 50]}],
}


def geometry(shift: int) -> dict[str, Any]:
    return {
        "format": "organoid-geometry-v1",
        "width": 200,
        "height": 200,
        "instances": [
            {"id": "i1", "class_key": "organoid", "rect": [10 + shift, 10, 50 + shift, 50]}
        ],
    }


ACCOUNTS = {
    "owner_1": Account(hash_password("pw-owner"), frozenset({Role.PROJECT_OWNER})),
    "chief_1": Account(hash_password("pw-chief"), frozenset({Role.CHIEF_EXPERT})),
    "expert_a": Account(hash_password("pw-expert"), frozenset({Role.DOMAIN_EXPERT})),
    "expert_b": Account(hash_password("pw-expert"), frozenset({Role.DOMAIN_EXPERT})),
    "expert_c": Account(hash_password("pw-expert"), frozenset({Role.DOMAIN_EXPERT})),
}


def client() -> TestClient:
    return TestClient(create_app(SQLiteStore(":memory:"), secret=SECRET, accounts=ACCOUNTS))


def auth(c: TestClient, username: str, password: str = "pw-expert") -> dict[str, str]:
    r = c.post("/auth/token", json={"username": username, "password": password})
    assert r.status_code == 200, r.text
    return {"Authorization": "Bearer " + r.json()["access_token"]}


def create_research_task(c: TestClient) -> None:
    owner = auth(c, "owner_1", "pw-owner")
    r = c.post(
        "/api/v1/tasks",
        headers=owner,
        json={
            "task_id": "T1",
            "node_id": "node_a",
            "project_id": "proj",
            "template": "research",
            "image_scope": ["S-001"],
            "protocol_id": PROTOCOL.id,
            "protocol": PROTOCOL.to_dict(),
        },
    )
    assert r.status_code == 200, r.text
    r = c.post(
        "/api/v1/tasks/T1/samples/S-001/stratum",
        headers=owner,
        json={"signals": SIGNALS, "allow_provisional": True},
    )
    assert r.status_code == 200, r.text
    r = c.post(
        "/api/v1/tasks/T1/publish",
        headers=owner,
        json={
            "readers": [
                {"actor_id": person, "role": Role.DOMAIN_EXPERT.value}
                for person in ("expert_a", "expert_b", "expert_c")
            ]
        },
    )
    assert r.status_code == 200, r.text


def test_token_authentication_and_fail_closed_startup() -> None:
    with pytest.raises(RuntimeError, match="ORGANOID_API_SECRET"):
        create_app(SQLiteStore(":memory:"), secret="")
    c = client()
    assert c.get("/health").json()["chain_valid"] is True
    assert c.get("/api/v1/tasks/T1/view").status_code == 401
    assert c.post("/auth/token", json={"username": "owner_1", "password": "wrong"}).status_code == 401
    token = auth(c, "owner_1", "pw-owner")["Authorization"].split(" ", 1)[1]
    principal = verify_token(SECRET, token)
    assert principal.actor_id == "owner_1"
    assert Role.PROJECT_OWNER in principal.platform_roles
    assert c.get("/api/v1/tasks/T1/view", headers={"Authorization": "Bearer " + token + "x"}).status_code == 401
    expired = issue_token(SECRET, "owner_1", frozenset({Role.PROJECT_OWNER}), ttl=10, now=1000)
    assert c.get(
        "/api/v1/tasks/T1/view", headers={"Authorization": "Bearer " + expired}
    ).status_code == 401


def test_create_task_requires_protocol_and_owner_role() -> None:
    c = client()
    owner = auth(c, "owner_1", "pw-owner")
    expert = auth(c, "expert_a")
    body = {
        "task_id": "T1",
        "node_id": "node_a",
        "project_id": "proj",
        "template": "research",
        "image_scope": ["S-001"],
        "protocol_id": PROTOCOL.id,
    }
    assert c.post("/api/v1/tasks", headers=expert, json={**body, "protocol": PROTOCOL.to_dict()}).status_code == 403
    assert c.post("/api/v1/tasks", headers=owner, json=body).status_code == 400


def test_full_multirole_http_flow_and_projection() -> None:
    c = client()
    owner = auth(c, "owner_1", "pw-owner")
    chief = auth(c, "chief_1", "pw-chief")
    a, b, d = auth(c, "expert_a"), auth(c, "expert_b"), auth(c, "expert_c")
    create_research_task(c)

    # Blind phase: each expert sees only their own revision.
    for headers, shift in ((a, 0), (b, 2), (d, 4)):
        r = c.post("/api/v1/tasks/T1/samples/S-001/submit", headers=headers, json={"payload": geometry(shift)})
        assert r.status_code == 200, r.text
    view_a = c.get("/api/v1/tasks/T1/view", headers=a).json()["samples"][0]
    assert view_a["state"] in {"in_blind_read", "awaiting_reveal"}
    assert len(view_a["revisions"]) == 1
    assert "disagreement" not in view_a
    assert "model_rank" not in view_a

    # Reveal (PRD 4.5): assigned expert sees peer revisions and disagreement.
    assert c.post("/api/v1/tasks/T1/samples/S-001/reveal", headers=owner).status_code == 200
    view_a = c.get("/api/v1/tasks/T1/view", headers=a).json()["samples"][0]
    assert len(view_a["revisions"]) == 3
    assert "disagreement" in view_a
    assert "model_rank" not in view_a

    # Supplement window, closed explicitly by owner.
    for headers in (a, b, d):
        r = c.post(
            "/api/v1/tasks/T1/samples/S-001/supplement",
            headers=headers,
            json={"payload": geometry(6)},
        )
        assert r.status_code == 200, r.text
    assert c.post("/api/v1/tasks/T1/samples/S-001/request-adjudication", headers=owner).status_code == 200

    # Chief signs; a domain expert cannot claim the chief's verdict.
    verdict = {
        "selected_revision_id": "T1:S-001:expert_a:r1",
        "reason_code": "boundary_quality",
        "reason_text": "Narrowest neck.",
        "signature_meaning": "采纳模型排序建议；以边界质量为准。",
    }
    assert c.post("/api/v1/tasks/T1/samples/S-001/adjudicate", headers=a, json=verdict).status_code == 403
    r = c.post("/api/v1/tasks/T1/samples/S-001/adjudicate", headers=chief, json=verdict)
    assert r.status_code == 200, r.text
    chief_view = c.get("/api/v1/tasks/T1/view", headers=chief).json()["samples"][0]
    assert chief_view["adjudication"]["reason_text"] == "Narrowest neck."
    assert "signature_meaning" in chief_view["adjudication"]
    assert "adjudication" not in c.get("/api/v1/tasks/T1/view", headers=a).json()["samples"][0]

    # Audit and metric matrix are readable by the review cast, export by owner.
    assert c.get("/api/v1/tasks/T1/audit", headers=chief).json()["chain"]["valid"] is True
    assert c.get("/api/v1/tasks/T1/matrix", headers=chief).json()["summary"]["samples"] == 1
    assert c.get("/api/v1/tasks/T1/matrix", headers=a).status_code == 403
    assert c.get("/api/v1/tasks/T1/export", headers=a).status_code == 403
    exported = c.get("/api/v1/tasks/T1/export", headers=owner)
    assert exported.status_code == 200, exported.text
    envelope = load_envelope(exported.content)
    assert envelope.verify() == ()
    assert len(envelope.adjudications) == 1


def test_teaching_export_is_refused_and_concurrent_reads_are_safe() -> None:
    c = client()
    owner = auth(c, "owner_1", "pw-owner")
    teacher = auth(c, "chief_1", "pw-chief")
    student = auth(c, "expert_a")

    r = c.post(
        "/api/v1/tasks",
        headers=owner,
        json={
            "task_id": "T2",
            "node_id": "node_a",
            "project_id": "proj",
            "template": "teaching",
            "image_scope": ["S-002"],
            "protocol_id": PROTOCOL.id,
            "protocol": PROTOCOL.to_dict(),
        },
    )
    assert r.status_code == 200, r.text
    assert c.post(
        "/api/v1/tasks/T2/publish",
        headers=owner,
        json={"readers": [{"actor_id": "expert_a", "role": Role.ANNOTATOR.value}]},
    ).status_code == 200
    assert c.post(
        "/api/v1/tasks/T2/samples/S-002/submit", headers=student, json={"payload": GEOMETRY_A}
    ).status_code == 200
    assert c.post("/api/v1/tasks/T2/samples/S-002/reveal", headers=owner).status_code == 200
    assert c.post(
        "/api/v1/tasks/T2/samples/S-002/supplement",
        headers=student,
        json={"payload": GEOMETRY_A},
    ).status_code == 200
    assert c.post("/api/v1/tasks/T2/samples/S-002/request-adjudication", headers=owner).status_code == 200
    # The chief token carries CHIEF_EXPERT, not REVIEWER: role enforcement is real.
    assert (
        c.post(
            "/api/v1/tasks/T2/samples/S-002/adjudicate",
            headers=teacher,
            json={
                "selected_revision_id": "T2:S-002:expert_a:r1",
                "reason_code": "majority_agreement",
                "reason_text": "Checked.",
                "signature_meaning": "Teaching review.",
                "evidence_ref": "blob://review/1",
            },
        ).status_code
        == 403
    )
    assert c.get("/api/v1/tasks/T2/export", headers=owner).status_code == 403

    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(lambda _: c.get("/api/v1/tasks/T2/view", headers=owner).status_code, range(8)))
    assert results == [200] * 8
