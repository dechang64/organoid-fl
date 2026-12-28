# ── tests/test_server_api_cosign.py ──
"""HTTP tests for D-09 cosign, P-09 ordering, and D-07 admission endpoints."""

from __future__ import annotations

from analysis.contracts.enums import Role
from analysis.pipeline.store import SQLiteStore
from analysis.server.app import Account, create_app, hash_password
from fastapi.testclient import TestClient

from tests.test_server_api import ACCOUNTS, SECRET, auth, create_research_task, geometry

ACCOUNTS_WITH_COSIGNER = {
    **ACCOUNTS,
    "cosigner_1": Account(hash_password("pw-cosigner"), frozenset({Role.COSIGNER})),
    "dual_1": Account(
        hash_password("pw-dual"), frozenset({Role.COSIGNER, Role.CHIEF_EXPERT})
    ),
}


def client() -> TestClient:
    return TestClient(
        create_app(SQLiteStore(":memory:"), secret=SECRET, accounts=ACCOUNTS_WITH_COSIGNER)
    )


def test_cosign_http_flow_enforces_p09_and_role_casts() -> None:
    c = client()
    owner = auth(c, "owner_1", "pw-owner")
    chief = auth(c, "chief_1", "pw-chief")
    cosigner = auth(c, "cosigner_1", "pw-cosigner")
    a, b, d = auth(c, "expert_a"), auth(c, "expert_b"), auth(c, "expert_c")
    create_research_task(c)

    for headers, shift in ((a, 0), (b, 2), (d, 4)):
        assert c.post(
            "/api/v1/tasks/T1/samples/S-001/submit", headers=headers, json={"payload": geometry(shift)}
        ).status_code == 200
    assert c.post("/api/v1/tasks/T1/samples/S-001/reveal", headers=owner).status_code == 200
    for headers in (a, b, d):
        assert c.post(
            "/api/v1/tasks/T1/samples/S-001/supplement",
            headers=headers,
            json={"payload": geometry(6)},
        ).status_code == 200
    assert c.post(
        "/api/v1/tasks/T1/samples/S-001/request-adjudication", headers=owner
    ).status_code == 200

    # D-09 is off by default; enabling requires PROJECT_OWNER.
    assert c.post(
        "/api/v1/projects/proj/policies/cosign", headers=chief, json={"enabled": True}
    ).status_code == 403
    assert c.post(
        "/api/v1/projects/proj/policies/cosign", headers=owner, json={"enabled": True}
    ).status_code == 200

    decision = {
        "selected_revision_id": "T1:S-001:expert_a:r1",
        "reason_code": "self_relabel",
        "reason_text": "Discarded all three reads.",
        "signature_meaning": "自行重标，未采纳模型建议",
    }
    r = c.post("/api/v1/tasks/T1/samples/S-001/adjudicate", headers=chief, json=decision)
    assert r.status_code == 200, r.text
    sample = c.get("/api/v1/tasks/T1/view", headers=cosigner).json()["samples"][0]
    assert sample["state"] == "awaiting_cosign"
    assert "adjudication" not in sample and "cosign" not in sample
    # P-09: the cosigner may inspect the metric matrix before choosing.
    assert c.get("/api/v1/tasks/T1/matrix", headers=cosigner).status_code == 200
    assert c.get("/api/v1/tasks/T1/audit", headers=cosigner).status_code == 403

    lock_url = "/api/v1/tasks/T1/samples/S-001/cosign/lock"
    assert c.post(lock_url, headers=owner, json={"choice": "T1:S-001:expert_b:r1"}).status_code == 403
    assert c.post(lock_url, headers=cosigner, json={"choice": "T1:S-001:expert_b:r1"}).status_code == 200
    before_reveal = c.get("/api/v1/tasks/T1/view", headers=cosigner).json()["samples"][0]
    assert "adjudication" not in before_reveal
    assert before_reveal["cosign"]["blind_choice"] == "T1:S-001:expert_b:r1"

    reveal_url = "/api/v1/tasks/T1/samples/S-001/cosign/reveal"
    assert c.post(reveal_url, headers=cosigner).status_code == 200
    after_reveal = c.get("/api/v1/tasks/T1/view", headers=cosigner).json()["samples"][0]
    assert after_reveal["adjudication"]["reason_code"] == "self_relabel"

    decide_url = "/api/v1/tasks/T1/samples/S-001/cosign/decide"
    assert c.post(decide_url, headers=cosigner, json={"verdict": "approve"}).status_code == 200
    assert c.get("/api/v1/tasks/T1/view", headers=cosigner).json()["samples"][0]["state"] == "adjudicated"

    # D-07 admission gate: fail-closed on undefined alpha with concrete reasons.
    gate_body = {"thresholds_by_n": {"3": {"detection_f1_min": 0.75, "alpha_min": 0.65}}}
    assert c.post("/api/v1/projects/proj/policies/gate", headers=chief, json=gate_body).status_code == 403
    assert c.post("/api/v1/projects/proj/policies/gate", headers=owner, json=gate_body).status_code == 200
    admit_url = "/api/v1/tasks/T1/samples/S-001/admit-to-dataset"
    assert c.post(admit_url, headers=chief).status_code == 403
    r = c.post(admit_url, headers=owner)
    assert r.status_code == 200, r.text
    assert r.json()["passed"] is False
    assert any("alpha" in f for f in r.json()["failures"])
    assert c.get("/api/v1/tasks/T1/view", headers=chief).json()["samples"][0]["state"] == "needs_improvement"
    assert c.get("/health").json()["chain_valid"] is True


def test_cosigner_and_chief_roles_cannot_be_combined() -> None:
    c = client()
    dual = auth(c, "dual_1", "pw-dual")
    assert c.get("/api/v1/tasks/T1/view", headers=dual).status_code == 409
