# ── analysis/server/__init__.py ──
"""Server-side multi-role HITL API (M3).

The frontend is a projection client only: identity, roles, state transitions and
the training-export gate all live here and in ``analysis.pipeline``.
"""

from __future__ import annotations

from analysis.server.app import Account, create_app, hash_password, issue_token, verify_password, verify_token

__all__ = [
    "Account",
    "create_app",
    "hash_password",
    "issue_token",
    "verify_password",
    "verify_token",
]
