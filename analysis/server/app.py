# ── analysis/server/app.py ──
"""FastAPI slice of the server-side multi-role HITL product (M3).

Why this layer exists
---------------------
The MVP was a single-file browser demo with a role dropdown. Every one of its
eleven leakage defects came from the same root cause: identity and permission
lived in the client, so a view guard was the only control. Here:

* identity comes from an HMAC-signed bearer token, never from a request field;
* roles come from persisted ``Assignment`` rows (sample-level) or a signed
  platform-role claim, never from a dropdown;
* the only read of task content is ``AnnotationService.view_task``, which
  projects the payload *before* it leaves the process (P-01);
* the export endpoint goes through ``check_training_export`` (P-11 / D-10).

``create_app`` requires ``ORGANOID_API_SECRET`` (or an explicit ``secret`` for
tests). There is no default secret: an unsigned-token fallback would recreate
the exact bypass this module exists to remove.

Run locally::

    export ORGANOID_API_SECRET="..."
    export ORGANOID_API_ACCOUNTS='{"alice": {"password_hash": "pbkdf2_sha256$...", "roles": ["project_owner"]}}'
    uvicorn analysis.server.app:default_app --factory --host 127.0.0.1 --port 8000
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Any, Callable, Mapping, Optional

from fastapi import Depends, FastAPI, HTTPException, Request, status
from fastapi.responses import FileResponse, Response
from pydantic import BaseModel

from analysis.contracts.entities import AnnotationProtocol
from analysis.contracts.enums import CosignVerdict, Role
from analysis.contracts.exchange import ExportRefused
from analysis.contracts.hashing import canonical_json
from analysis.contracts.templates import get_template
from analysis.pipeline.policy import CosignPolicy, GatePolicy, GateThreshold
from analysis.pipeline.service import AnnotationService, IllegalTransition, ServiceError
from analysis.pipeline.store import SQLiteStore

__all__ = [
    "Account",
    "AuthError",
    "Principal",
    "create_app",
    "default_app",
    "hash_password",
    "issue_token",
    "load_accounts",
    "verify_password",
    "verify_token",
]


class AuthError(ValueError):
    """A bearer token could not be authenticated."""


@dataclass(frozen=True)
class Principal:
    """Authenticated caller; ``platform_roles`` are signed into the token."""

    actor_id: str
    platform_roles: frozenset[Role]


@dataclass(frozen=True)
class Account:
    """One login: a PBKDF2 hash and the platform roles it grants."""

    password_hash: str
    roles: frozenset[Role]


# ── credentials ─────────────────────────────────────────────────────


def _b64u(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).rstrip(b"=").decode("ascii")


def _b64u_decode(text: str) -> bytes:
    return base64.urlsafe_b64decode(text + "=" * (-len(text) % 4))


def hash_password(
    password: str, *, salt: Optional[bytes] = None, iterations: int = 200_000
) -> str:
    """PBKDF2-HMAC-SHA256 password hash, formatted for ``ORGANOID_API_ACCOUNTS``."""
    salt = salt if salt is not None else os.urandom(16)
    derived = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, iterations)
    return f"pbkdf2_sha256${iterations}${salt.hex()}${derived.hex()}"


def verify_password(password: str, encoded: str) -> bool:
    try:
        algo, iterations, salt_hex, digest_hex = encoded.split("$", 3)
        if algo != "pbkdf2_sha256":
            return False
        derived = hashlib.pbkdf2_hmac(
            "sha256", password.encode("utf-8"), bytes.fromhex(salt_hex), int(iterations)
        )
        return hmac.compare_digest(derived.hex(), digest_hex)
    except (ValueError, TypeError):
        return False


def load_accounts() -> dict[str, Account]:
    """Read ``ORGANOID_API_ACCOUNTS``; an unset value means no logins exist."""
    raw = os.environ.get("ORGANOID_API_ACCOUNTS", "").strip()
    if not raw:
        return {}
    try:
        data = json.loads(raw)
        return {
            str(name): Account(
                password_hash=str(entry["password_hash"]),
                roles=frozenset(Role(r) for r in entry.get("roles", ())),
            )
            for name, entry in data.items()
        }
    except (ValueError, KeyError, TypeError) as exc:
        raise RuntimeError("ORGANOID_API_ACCOUNTS is not a valid account map") from exc


def issue_token(
    secret: str,
    actor_id: str,
    roles: frozenset[Role],
    *,
    ttl: int = 3600,
    now: Optional[int] = None,
) -> str:
    """Sign an ``actor_id`` + ``roles`` + expiry into a bearer token."""
    issued = int(now if now is not None else time.time())
    payload = {
        "sub": actor_id,
        "roles": sorted(r.value for r in roles),
        "iat": issued,
        "exp": issued + ttl,
    }
    body = _b64u(
        json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    )
    signature = _b64u(hmac.new(secret.encode("utf-8"), body.encode("ascii"), hashlib.sha256).digest())
    return f"{body}.{signature}"


def verify_token(secret: str, token: str, *, now: Optional[int] = None) -> Principal:
    try:
        body, signature = token.split(".", 1)
    except ValueError as exc:
        raise AuthError("malformed bearer token") from exc
    expected = _b64u(hmac.new(secret.encode("utf-8"), body.encode("ascii"), hashlib.sha256).digest())
    if not hmac.compare_digest(signature, expected):
        raise AuthError("invalid token signature")
    try:
        payload = json.loads(_b64u_decode(body))
        actor_id = str(payload["sub"])
        roles = frozenset(Role(value) for value in payload["roles"])
        expiry = int(payload["exp"])
    except (ValueError, KeyError, TypeError, UnicodeDecodeError) as exc:
        raise AuthError("invalid token payload") from exc
    current = int(now if now is not None else time.time())
    if expiry <= current:
        raise AuthError("token expired")
    return Principal(actor_id=actor_id, platform_roles=roles)


# ── request bodies ──────────────────────────────────────────────────


class TokenRequest(BaseModel):
    username: str
    password: str


class CreateTaskRequest(BaseModel):
    task_id: str
    node_id: str
    project_id: str
    template: str
    image_scope: list[str]
    protocol_id: str
    protocol: Optional[dict[str, Any]] = None
    redundancy_n: Optional[int] = None
    deadline: Optional[str] = None


class PublishRequest(BaseModel):
    readers: list[dict[str, str]]


class PayloadRequest(BaseModel):
    payload: dict[str, Any]


class StratumRequest(BaseModel):
    signals: dict[str, Any]
    rule_name: str = "provisional_v1"
    allow_provisional: bool = False


class AdjudicateRequest(BaseModel):
    selected_revision_id: str
    reason_code: str
    reason_text: str
    signature_meaning: str
    evidence_ref: Optional[str] = None


class CosignPolicyRequest(BaseModel):
    enabled: bool = False
    top_fraction: float = 0.10
    alpha_min_by_n: dict[str, float] = {}


class GateThresholdRequest(BaseModel):
    detection_f1_min: float
    alpha_min: float
    dice_mean_min: Optional[float] = None


class GatePolicyRequest(BaseModel):
    thresholds_by_n: dict[str, GateThresholdRequest] = {}


class CosignLockRequest(BaseModel):
    choice: str


class CosignDecideRequest(BaseModel):
    verdict: CosignVerdict
    dissent_text: Optional[str] = None


# ── authentication dependencies ────────────────────────────────────


def _principal_from_header(request: Request) -> Principal:
    header = request.headers.get("authorization", "")
    if not header.startswith("Bearer "):
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Bearer token required")
    try:
        return verify_token(request.app.state.secret, header[len("Bearer ") :].strip())
    except AuthError as exc:
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, str(exc)) from exc


def _require_owner(principal: PrincipalDep) -> Principal:
    if Role.PROJECT_OWNER not in principal.platform_roles:
        raise HTTPException(status.HTTP_403_FORBIDDEN, "requires platform role project_owner")
    return principal


def _require_cosigner(principal: PrincipalDep) -> Principal:
    if Role.COSIGNER not in principal.platform_roles:
        raise HTTPException(status.HTTP_403_FORBIDDEN, "requires platform role cosigner")
    return principal


PrincipalDep = Annotated[Principal, Depends(_principal_from_header)]
OwnerDep = Annotated[Principal, Depends(_require_owner)]
CosignerDep = Annotated[Principal, Depends(_require_cosigner)]


def _assignment_roles(task_id: str, actor_id: str, store: SQLiteStore) -> frozenset[Role]:
    found = {
        Role(row["role"])
        for row in (json.loads(payload["payload"]) for payload in store.iter_rows("assignment"))
        if row.get("task_id") == task_id and row.get("assignee_id") == actor_id
    }
    return frozenset(found)


def viewer_for_task(task_id: str, principal: Principal, store: SQLiteStore) -> Role:
    """Resolve the one role this caller holds on this task, server-side.

    Sample assignments take precedence; a platform CHIEF_EXPERT / REVIEWER /
    PROJECT_OWNER may inspect a task without holding a coder assignment. There
    is no anonymous view and no caller-supplied role parameter (G-2).
    """
    assigned = _assignment_roles(task_id, principal.actor_id, store)
    if len(assigned) > 1:
        raise HTTPException(
            status.HTTP_409_CONFLICT,
            f"caller holds conflicting roles on task {task_id!r}: "
            f"{sorted(r.value for r in assigned)}",
        )
    if assigned:
        return next(iter(assigned))
    if {Role.COSIGNER, Role.CHIEF_EXPERT} <= principal.platform_roles:
        raise HTTPException(
            status.HTTP_409_CONFLICT,
            "cosigner may not also be the chief expert (D-09 independence)",
        )
    for role in (Role.COSIGNER, Role.CHIEF_EXPERT, Role.REVIEWER, Role.PROJECT_OWNER):
        if role in principal.platform_roles:
            return role
    raise HTTPException(
        status.HTTP_403_FORBIDDEN,
        f"caller {principal.actor_id!r} holds no assignment on task {task_id!r}",
    )


# ── application ─────────────────────────────────────────────────────


def create_app(
    store: SQLiteStore,
    *,
    secret: Optional[str] = None,
    accounts: Optional[Mapping[str, Account]] = None,
) -> FastAPI:
    """Build the API over one store, with fail-closed bearer authentication."""
    resolved_secret = secret if secret is not None else os.environ.get("ORGANOID_API_SECRET")
    if not resolved_secret:
        raise RuntimeError(
            "ORGANOID_API_SECRET is required; refusing to start without signed tokens"
        )
    service = AnnotationService(store)
    resolved_accounts = dict(accounts) if accounts is not None else load_accounts()
    app = FastAPI(title="Organoid HITL API", version="1.0.0")
    app.state.service = service
    app.state.store = store

    app.state.secret = resolved_secret

    def _run(fn: Callable[[], Any]) -> Any:
        try:
            return fn()
        except ExportRefused as exc:
            raise HTTPException(status.HTTP_403_FORBIDDEN, str(exc)) from exc
        except (ServiceError, IllegalTransition) as exc:
            raise HTTPException(status.HTTP_409_CONFLICT, str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status.HTTP_400_BAD_REQUEST, str(exc)) from exc

    @app.get("/health")
    def health() -> dict[str, Any]:
        return {"ok": True, "service": "organoid-hitl", "chain_valid": service.chain.verify()["valid"]}

    ui_dir = Path(__file__).resolve().parent / "ui"
    ui_assets = {"console.css": "text/css; charset=utf-8", "console.js": "application/javascript; charset=utf-8"}

    @app.get("/ui", include_in_schema=False)
    def ui_index() -> FileResponse:
        return FileResponse(ui_dir / "index.html", media_type="text/html; charset=utf-8")

    @app.get("/ui/{asset}", include_in_schema=False)
    def ui_asset(asset: str) -> FileResponse:
        if asset not in ui_assets:
            raise HTTPException(status.HTTP_404_NOT_FOUND, "unknown console asset")
        return FileResponse(ui_dir / asset, media_type=ui_assets[asset])

    @app.post("/auth/token")
    def login(body: TokenRequest) -> dict[str, Any]:
        account = resolved_accounts.get(body.username)
        if account is None or not verify_password(body.password, account.password_hash):
            raise HTTPException(status.HTTP_401_UNAUTHORIZED, "invalid credentials")
        return {
            "access_token": issue_token(resolved_secret, body.username, account.roles),
            "token_type": "bearer",
            "actor_id": body.username,
        }

    @app.get("/api/v1/me")
    def me(principal: PrincipalDep) -> dict[str, Any]:
        """Who the signed token says this caller is. Read-only, never a role selector."""
        return {
            "actor_id": principal.actor_id,
            "platform_roles": sorted(r.value for r in principal.platform_roles),
        }

    @app.get("/api/v1/tasks")
    def list_tasks(principal: PrincipalDep) -> dict[str, Any]:
        """Task IDs this caller may actually open, as decided by viewer_for_task."""
        candidates = (
            store.list_ids("task")
            if Role.PROJECT_OWNER in principal.platform_roles
            else sorted(
                {
                    str(row["task_id"])
                    for row in (
                        json.loads(payload["payload"])
                        for payload in store.iter_rows("assignment")
                    )
                    if row.get("assignee_id") == principal.actor_id
                }
            )
        )
        visible = []
        for task_id in candidates:
            try:
                viewer_for_task(task_id, principal, store)
            except HTTPException:
                continue
            visible.append(task_id)
        return {"tasks": visible}

    @app.get("/api/v1/tasks/{task_id}/view")
    def view(task_id: str, principal: PrincipalDep) -> dict[str, Any]:
        role = viewer_for_task(task_id, principal, store)
        return _run(lambda: service.view_task(task_id, viewer_role=role, viewer_id=principal.actor_id))

    @app.get("/api/v1/tasks/{task_id}/matrix")
    def matrix(task_id: str, principal: PrincipalDep) -> dict[str, Any]:
        role = viewer_for_task(task_id, principal, store)
        # P-09: the cosigner must see the three revisions' metrics before
        # locking an independent choice; the adjudication stays withheld.
        privileged = {Role.PROJECT_OWNER, Role.CHIEF_EXPERT, Role.REVIEWER, Role.COSIGNER}
        if role not in privileged:
            raise HTTPException(status.HTTP_403_FORBIDDEN, "metric matrix is restricted to the review cast")
        return _run(lambda: service.metric_matrix(task_id))

    @app.get("/api/v1/tasks/{task_id}/audit")
    def audit(task_id: str, principal: PrincipalDep) -> dict[str, Any]:
        role = viewer_for_task(task_id, principal, store)
        if role not in {Role.PROJECT_OWNER, Role.CHIEF_EXPERT, Role.REVIEWER}:
            raise HTTPException(status.HTTP_403_FORBIDDEN, "audit chain is restricted to the review cast")
        return _run(lambda: store.verify_entity_hashes() | {"chain": service.chain.verify()})

    @app.get("/api/v1/tasks/{task_id}/export")
    def export(task_id: str, principal: PrincipalDep) -> Response:
        role = viewer_for_task(task_id, principal, store)
        if role is not Role.PROJECT_OWNER:
            raise HTTPException(status.HTTP_403_FORBIDDEN, "training export requires PROJECT_OWNER")
        data = _run(lambda: service.export_training_set(task_id))
        return Response(content=data, media_type="application/json")

    @app.post("/api/v1/tasks")
    def create_task(
        body: CreateTaskRequest,
        principal: OwnerDep,
    ) -> dict[str, Any]:
        if body.protocol is None:
            raise HTTPException(
                status.HTTP_400_BAD_REQUEST,
                "protocol is required: PRD 7.4 requires the labeling rules to travel with the data",
            )
        protocol = AnnotationProtocol.from_dict(body.protocol)
        return _run(
            lambda: service.create_task(
                task_id=body.task_id,
                node_id=body.node_id,
                project_id=body.project_id,
                template=body.template,
                image_scope=body.image_scope,
                protocol_id=body.protocol_id,
                protocol=protocol,
                redundancy_n=body.redundancy_n,
                deadline=body.deadline,
            ).to_dict()
        )

    @app.post("/api/v1/tasks/{task_id}/publish")
    def publish(
        task_id: str,
        body: PublishRequest,
        principal: OwnerDep,
    ) -> dict[str, Any]:
        readers = [(entry["actor_id"], Role(entry["role"])) for entry in body.readers]
        return _run(lambda: service.publish(task_id, actor_id=principal.actor_id, readers=readers).to_dict())

    @app.post("/api/v1/tasks/{task_id}/samples/{sample_id}/stratum")
    def label_stratum(
        task_id: str,
        sample_id: str,
        body: StratumRequest,
        principal: OwnerDep,
    ) -> dict[str, Any]:
        return _run(
            lambda: service.label_stratum(
                task_id,
                sample_id,
                signals=body.signals,
                rule_name=body.rule_name,
                allow_provisional=body.allow_provisional,
            ).to_dict()
        )

    @app.post("/api/v1/tasks/{task_id}/samples/{sample_id}/submit")
    def submit_blind(
        task_id: str,
        sample_id: str,
        body: PayloadRequest,
        principal: PrincipalDep,
    ) -> dict[str, Any]:
        raw = canonical_json(body.payload).encode("utf-8")
        return _run(
            lambda: service.submit_blind(
                task_id, sample_id, actor_id=principal.actor_id, payload=raw
            ).to_dict()
        )

    @app.post("/api/v1/tasks/{task_id}/samples/{sample_id}/supplement")
    def supplement(
        task_id: str,
        sample_id: str,
        body: PayloadRequest,
        principal: PrincipalDep,
    ) -> dict[str, Any]:
        raw = canonical_json(body.payload).encode("utf-8")
        return _run(
            lambda: service.supplement(
                task_id, sample_id, actor_id=principal.actor_id, payload=raw
            ).to_dict()
        )

    @app.post("/api/v1/tasks/{task_id}/samples/{sample_id}/reveal")
    def reveal(
        task_id: str,
        sample_id: str,
        principal: OwnerDep,
    ) -> dict[str, Any]:
        return _run(lambda: service.reveal(task_id, sample_id).to_dict())

    @app.post("/api/v1/tasks/{task_id}/samples/{sample_id}/request-adjudication")
    def request_adjudication(
        task_id: str,
        sample_id: str,
        principal: OwnerDep,
    ) -> dict[str, Any]:
        return _run(
            lambda: service.request_adjudication(
                task_id, sample_id, actor_id=principal.actor_id
            ).to_dict()
        )

    @app.post("/api/v1/tasks/{task_id}/samples/{sample_id}/adjudicate")
    def adjudicate(
        task_id: str,
        sample_id: str,
        body: AdjudicateRequest,
        principal: PrincipalDep,
    ) -> dict[str, Any]:
        task = service._task(task_id)
        allowed = get_template(task.template).roles_for("adjudicate")
        cast_role = next((r for r in allowed if r in principal.platform_roles), None)
        if cast_role is None:
            raise HTTPException(
                status.HTTP_403_FORBIDDEN,
                f"no platform role in {sorted(r.value for r in allowed)} may adjudicate "
                f"under template {task.template!r}",
            )
        return _run(
            lambda: service.adjudicate(
                task_id,
                sample_id,
                actor_id=principal.actor_id,
                actor_role=cast_role,
                selected_revision_id=body.selected_revision_id,
                reason_code=body.reason_code,
                reason_text=body.reason_text,
                signature_meaning=body.signature_meaning,
                evidence_ref=body.evidence_ref,
            ).to_dict()
        )

    @app.post("/api/v1/projects/{project_id}/policies/cosign")
    def set_cosign_policy(
        project_id: str, body: CosignPolicyRequest, principal: OwnerDep
    ) -> dict[str, Any]:
        policy = CosignPolicy(
            enabled=body.enabled,
            top_fraction=body.top_fraction,
            alpha_min_by_n={int(k): v for k, v in body.alpha_min_by_n.items()},
        )
        return _run(
            lambda: service.set_cosign_policy(policy, actor_id=principal.actor_id).to_dict()
        )

    @app.post("/api/v1/projects/{project_id}/policies/gate")
    def set_gate_policy(
        project_id: str, body: GatePolicyRequest, principal: OwnerDep
    ) -> dict[str, Any]:
        policy = GatePolicy(
            thresholds_by_n={
                int(n): GateThreshold(
                    detection_f1_min=t.detection_f1_min,
                    alpha_min=t.alpha_min,
                    dice_mean_min=t.dice_mean_min,
                )
                for n, t in body.thresholds_by_n.items()
            }
        )
        return _run(
            lambda: service.set_gate_policy(policy, actor_id=principal.actor_id).to_dict()
        )

    @app.post("/api/v1/tasks/{task_id}/samples/{sample_id}/cosign/lock")
    def lock_cosign_choice(
        task_id: str, sample_id: str, body: CosignLockRequest, principal: CosignerDep
    ) -> dict[str, Any]:
        return _run(
            lambda: service.lock_cosign_choice(
                task_id,
                sample_id,
                actor_id=principal.actor_id,
                actor_role=Role.COSIGNER,
                choice=body.choice,
            ).to_dict()
        )

    @app.post("/api/v1/tasks/{task_id}/samples/{sample_id}/cosign/reveal")
    def reveal_cosign(
        task_id: str, sample_id: str, principal: CosignerDep
    ) -> dict[str, Any]:
        return _run(
            lambda: service.reveal_cosign(
                task_id,
                sample_id,
                actor_id=principal.actor_id,
                actor_role=Role.COSIGNER,
            ).to_dict()
        )

    @app.post("/api/v1/tasks/{task_id}/samples/{sample_id}/cosign/decide")
    def decide_cosign(
        task_id: str, sample_id: str, body: CosignDecideRequest, principal: CosignerDep
    ) -> dict[str, Any]:
        return _run(
            lambda: service.decide_cosign(
                task_id,
                sample_id,
                actor_id=principal.actor_id,
                actor_role=Role.COSIGNER,
                verdict=body.verdict,
                dissent_text=body.dissent_text,
            ).to_dict()
        )

    @app.post("/api/v1/tasks/{task_id}/samples/{sample_id}/admit-to-dataset")
    def admit_to_dataset(
        task_id: str, sample_id: str, principal: OwnerDep
    ) -> dict[str, Any]:
        passed, failures = _run(
            lambda: service.admit_to_dataset(
                task_id,
                sample_id,
                actor_id=principal.actor_id,
                actor_role=Role.PROJECT_OWNER,
            )
        )
        return {"passed": passed, "failures": failures}

    return app


def default_app() -> FastAPI:
    """ASGI factory for ``uvicorn analysis.server.app:default_app --factory``."""
    db_path = os.environ.get("ORGANOID_DB_PATH", "organoid_hitl.sqlite3")
    return create_app(SQLiteStore(db_path))
