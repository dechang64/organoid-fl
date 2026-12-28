# ── tests/test_server_ui.py ──
"""Acceptance tests for the server-side multi-role console.

The console's defining property is the absence of client-side identity: no role
dropdown, no client-constructed contract object, and no privileged section that
the API did not project. These tests lock both the static assets and the whole
HTTP workflow through the same endpoints the console calls.
"""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from analysis.contracts.enums import Role
from analysis.pipeline.store import SQLiteStore
from analysis.server.app import Account, create_app, hash_password
from tests.test_server_api import ACCOUNTS, SECRET, auth, create_research_task, geometry

CONSOLE_ACCOUNTS = {
    **ACCOUNTS,
    "cosigner_1": Account(hash_password("pw-cosigner"), frozenset({Role.COSIGNER})),
}


def client() -> TestClient:
    return TestClient(
        create_app(SQLiteStore(":memory:"), secret=SECRET, accounts=CONSOLE_ACCOUNTS)
    )


def test_console_assets_have_no_role_selector() -> None:
    c = client()
    page = c.get("/ui")
    assert page.status_code == 200
    html = page.text
    assert "/ui/console.css" in html and "/ui/console.js" in html
    assert "<select" not in html.lower()
    assert "roleSel" not in html and "当前角色" not in html
    script = c.get("/ui/console.js")
    assert script.status_code == 200
    assert "createElement(\"select\")" not in script.text
    assert "roleSel" not in script.text
    assert c.get("/ui/console.css").status_code == 200
    assert c.get("/ui/unknown.js").status_code == 404


def test_identity_and_task_discovery_are_server_side() -> None:
    c = client()
    assert c.get("/api/v1/me").status_code == 401
    assert c.get("/api/v1/tasks").status_code == 401

    owner = auth(c, "owner_1", "pw-owner")
    create_research_task(c)
    assert c.get("/api/v1/me", headers=owner).json() == {
        "actor_id": "owner_1",
        "platform_roles": ["project_owner"],
    }
    assert c.get("/api/v1/me", headers=auth(c, "expert_a")).json() == {
        "actor_id": "expert_a",
        "platform_roles": ["domain_expert"],
    }
    assert c.get("/api/v1/tasks", headers=owner).json() == {"tasks": ["T1"]}
    assert c.get("/api/v1/tasks", headers=auth(c, "expert_a")).json() == {"tasks": ["T1"]}
    assert c.get("/api/v1/tasks", headers=auth(c, "cosigner_1", "pw-cosigner")).json() == {"tasks": []}
    # A role claim in the request body cannot widen what /api/v1/me returns.
    assert c.get("/api/v1/me?role=project_owner", headers=auth(c, "expert_a")).json()[
        "platform_roles"
    ] == ["domain_expert"]


def test_console_end_to_end_projection_and_permissions() -> None:
    c = client()
    owner = auth(c, "owner_1", "pw-owner")
    chief = auth(c, "chief_1", "pw-chief")
    cosigner = auth(c, "cosigner_1", "pw-cosigner")
    a, b, d = auth(c, "expert_a"), auth(c, "expert_b"), auth(c, "expert_c")
    create_research_task(c)

    # Blind read: an expert sees only their own revision, no progress or peers.
    assert c.post(
        "/api/v1/tasks/T1/samples/S-001/submit", headers=a, json={"payload": geometry(0)}
    ).status_code == 200
    blind_view = c.get("/api/v1/tasks/T1/view", headers=a).json()
    blind_sample = blind_view["samples"][0]
    assert blind_view["viewer"] == {"role": "domain_expert", "id": "expert_a"}
    assert len(blind_sample["revisions"]) == 1
    assert "disagreement" not in blind_sample and "progress" not in blind_sample
    assert c.get("/api/v1/tasks/T1/matrix", headers=a).status_code == 403
    assert c.get("/api/v1/tasks/T1/export", headers=a).status_code == 403

    for headers, shift in ((b, 2), (d, 4)):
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
    assert c.post("/api/v1/tasks/T1/samples/S-001/request-adjudication", headers=owner).status_code == 200

    # D-09 enabled by owner only; self_relabel triggers conditional cosign.
    assert c.post("/api/v1/projects/proj/policies/cosign", headers=owner, json={"enabled": True}).status_code == 200
    assert c.post(
        "/api/v1/tasks/T1/samples/S-001/adjudicate",
        headers=chief,
        json={
            "selected_revision_id": "T1:S-001:expert_a:r1",
            "reason_code": "self_relabel",
            "reason_text": "Discarded all three reads.",
            "signature_meaning": "自行重标，未采纳模型建议",
        },
    ).status_code == 200

    cosign_view = c.get("/api/v1/tasks/T1/view", headers=cosigner).json()
    cosign_sample = cosign_view["samples"][0]
    assert cosign_sample["state"] == "awaiting_cosign"
    assert "adjudication" not in cosign_sample and "cosign" not in cosign_sample
    assert c.get("/api/v1/tasks/T1/matrix", headers=cosigner).status_code == 200
    assert c.get("/api/v1/tasks/T1/audit", headers=cosigner).status_code == 403

    base = "/api/v1/tasks/T1/samples/S-001"
    assert c.post(f"{base}/cosign/lock", headers=cosigner, json={"choice": "T1:S-001:expert_b:r1"}).status_code == 200
    before = c.get("/api/v1/tasks/T1/view", headers=cosigner).json()["samples"][0]
    assert "adjudication" not in before
    assert before["cosign"]["blind_choice"] == "T1:S-001:expert_b:r1"
    assert c.post(f"{base}/cosign/reveal", headers=cosigner).status_code == 200
    after = c.get("/api/v1/tasks/T1/view", headers=cosigner).json()["samples"][0]
    assert after["adjudication"]["reason_code"] == "self_relabel"
    assert c.post(f"{base}/cosign/decide", headers=cosigner, json={"verdict": "approve"}).status_code == 200
    assert c.get("/api/v1/tasks/T1/view", headers=cosigner).json()["samples"][0]["state"] == "adjudicated"

    # D-07 admission: fail-closed on undefined alpha; export gate remains owner-only.
    gate_body = {"thresholds_by_n": {"3": {"detection_f1_min": 0.75, "alpha_min": 0.65}}}
    assert c.post("/api/v1/projects/proj/policies/gate", headers=owner, json=gate_body).status_code == 200
    assert c.post(f"{base}/admit-to-dataset", headers=chief).status_code == 403
    admit = c.post(f"{base}/admit-to-dataset", headers=owner)
    assert admit.status_code == 200
    assert admit.json()["passed"] is False
    assert any("alpha" in f for f in admit.json()["failures"])
    assert c.get("/api/v1/tasks/T1/export", headers=chief).status_code == 403
    exported = c.get("/api/v1/tasks/T1/export", headers=owner)
    assert exported.status_code == 200
    assert exported.json()["task"]["id"] == "T1"
    assert c.get("/health").json()["chain_valid"] is True


@pytest.mark.parametrize("path", ["/ui", "/ui/console.js", "/ui/console.css"])
def test_console_assets_serve_without_authentication(path: str) -> None:
    assert client().get(path).status_code == 200
