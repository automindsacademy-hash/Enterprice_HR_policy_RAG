from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

from guardrail.config import GuardrailConfig
from guardrail.models import GuardrailAction, GuardrailResult, GuardrailStage, UserContext

# Clearance hierarchy (higher number = higher privilege)
CLEARANCE_RANK: dict[str, int] = {
    "public": 0,
    "internal": 1,
    "confidential": 2,
    "restricted": 3,
}


@dataclass(frozen=True)
class RolePolicy:
    role: str
    allowed_actions: frozenset[str]
    max_clearance: str
    allowed_departments: frozenset[str]  # "*" means all departments


ROLE_POLICIES: dict[str, RolePolicy] = {
    "admin": RolePolicy(
        role="admin",
        allowed_actions=frozenset({"query", "ingest", "view_prompt", "view_metrics", "admin_override"}),
        max_clearance="restricted",
        allowed_departments=frozenset({"*"}),
    ),
    "hr": RolePolicy(
        role="hr",
        allowed_actions=frozenset({"query", "ingest", "view_prompt", "view_metrics"}),
        max_clearance="confidential",
        allowed_departments=frozenset({"hr", "general"}),
    ),
    "finance": RolePolicy(
        role="finance",
        allowed_actions=frozenset({"query", "view_prompt", "view_metrics"}),
        max_clearance="confidential",
        allowed_departments=frozenset({"finance", "general"}),
    ),
    "engineering": RolePolicy(
        role="engineering",
        allowed_actions=frozenset({"query", "ingest", "view_prompt", "view_metrics"}),
        max_clearance="confidential",
        allowed_departments=frozenset({"engineering", "general"}),
    ),
    "employee": RolePolicy(
        role="employee",
        allowed_actions=frozenset({"query", "view_metrics"}),
        max_clearance="internal",
        allowed_departments=frozenset({"general"}),
    ),
    "guest": RolePolicy(
        role="guest",
        allowed_actions=frozenset({"query"}),
        max_clearance="public",
        allowed_departments=frozenset({"general"}),
    ),
}


class AuthAndAccessGuardrail:
    """2. Authentication & Authorization Guardrails:
    - Authentication verification (is_authenticated, valid user_id & role)
    - Role-Based Access Control (RBAC) for actions (`query`, `ingest`, `view_prompt`, etc.)
    - Document-Level Access Control (DLAC) filtering chunks by classification, allowed_roles, department, & owner
    """

    def __init__(self, config: GuardrailConfig | None = None) -> None:
        self.config = config or GuardrailConfig()

    def authenticate_and_authorize_action(
        self,
        user: UserContext,
        action_name: str = "query",
    ) -> GuardrailResult:
        start = time.perf_counter()

        if not self.config.enabled:
            return GuardrailResult(
                allowed=True,
                action=GuardrailAction.ALLOW,
                stage=GuardrailStage.AUTH_RBAC,
                reason="Guardrails disabled",
            )

        # 1. Authentication check
        if self.config.require_authentication and not user.is_authenticated:
            return GuardrailResult(
                allowed=False,
                action=GuardrailAction.BLOCK,
                stage=GuardrailStage.AUTH_RBAC,
                reason="Authentication required. Anonymous or unauthenticated access is denied.",
                violations=["unauthenticated_user"],
                latency_ms=(time.perf_counter() - start) * 1000,
            )

        # 2. Role-Based Access Control (RBAC) check
        role_key = (user.role or "guest").lower().strip()
        policy = ROLE_POLICIES.get(role_key)
        if self.config.enforce_rbac:
            if policy is None:
                return GuardrailResult(
                    allowed=False,
                    action=GuardrailAction.BLOCK,
                    stage=GuardrailStage.AUTH_RBAC,
                    reason=f"Unknown or unsupported role '{user.role}'.",
                    violations=["invalid_role"],
                    latency_ms=(time.perf_counter() - start) * 1000,
                )

            if action_name not in policy.allowed_actions:
                return GuardrailResult(
                    allowed=False,
                    action=GuardrailAction.BLOCK,
                    stage=GuardrailStage.AUTH_RBAC,
                    reason=f"Role '{role_key}' is not authorized to perform action '{action_name}'.",
                    violations=[f"rbac_denied:{action_name}"],
                    latency_ms=(time.perf_counter() - start) * 1000,
                )

        return GuardrailResult(
            allowed=True,
            action=GuardrailAction.ALLOW,
            stage=GuardrailStage.AUTH_RBAC,
            reason=f"User '{user.user_id}' (role={role_key}) authorized for '{action_name}'.",
            metadata={"role": role_key, "clearance": user.clearance_level},
            latency_ms=(time.perf_counter() - start) * 1000,
        )

    @staticmethod
    def infer_document_classification(metadata: dict[str, Any]) -> str:
        """Resolve document classification from explicit metadata or filename conventions."""
        explicit = str(metadata.get("classification") or metadata.get("access_level") or "").lower().strip()
        if explicit in CLEARANCE_RANK:
            return explicit

        file_name = str(metadata.get("file_name", "")).lower()
        if any(tag in file_name for tag in ("restricted", "secret", "executive", "board")):
            return "restricted"
        if any(tag in file_name for tag in ("confidential", "salary", "payroll", "hr_", "finance_")):
            return "confidential"
        if any(tag in file_name for tag in ("public", "handbook_public")):
            return "public"
        return "internal"

    def can_access_document(self, user: UserContext, doc_metadata: dict[str, Any]) -> tuple[bool, str]:
        """Document-Level Access Control (DLAC) check for a single document/chunk."""
        if not self.config.enforce_document_acl:
            return True, "Document ACL disabled"

        role_key = (user.role or "guest").lower().strip()
        if role_key == "admin":
            return True, "Admin full access"

        policy = ROLE_POLICIES.get(role_key, ROLE_POLICIES["guest"])

        # Effective clearance is the lower of user's assigned clearance and role max clearance
        user_rank = min(
            CLEARANCE_RANK.get(user.clearance_level.lower(), 0),
            CLEARANCE_RANK.get(policy.max_clearance, 0),
        )
        doc_classification = self.infer_document_classification(doc_metadata)
        doc_rank = CLEARANCE_RANK.get(doc_classification, 1)

        if user_rank < doc_rank:
            return (
                False,
                f"Insufficient clearance ({user.clearance_level}) for '{doc_classification}' document",
            )

        # Explicit allowed_roles check if present in document metadata
        allowed_roles = doc_metadata.get("allowed_roles")
        if isinstance(allowed_roles, (list, tuple, set)) and allowed_roles:
            normalized_allowed = {str(r).lower().strip() for r in allowed_roles}
            if role_key not in normalized_allowed:
                return False, f"Role '{role_key}' not in document allowed_roles {sorted(normalized_allowed)}"

        # Department check if document specifies a restricted department
        doc_dept = str(doc_metadata.get("department", "")).lower().strip()
        if doc_dept and "*" not in policy.allowed_departments:
            if doc_dept != user.department.lower().strip() and doc_dept not in policy.allowed_departments:
                return False, f"Department mismatch (doc={doc_dept}, user={user.department})"

        # Owner / explicit allowed_users check if restricted to specific users
        allowed_users = doc_metadata.get("allowed_users")
        if isinstance(allowed_users, (list, tuple, set)) and allowed_users:
            if user.user_id not in allowed_users and user.email not in allowed_users:
                return False, f"User '{user.user_id}' not in document allowed_users"

        return True, "Authorized"

    def filter_authorized_documents(
        self,
        docs: list[Any],
        user: UserContext,
    ) -> tuple[list[Any], list[dict[str, Any]], GuardrailResult]:
        """Filter retrieved documents/chunks by Document-Level Access Control."""
        start = time.perf_counter()
        if not self.config.enabled or not self.config.enforce_document_acl:
            return docs, [], GuardrailResult(
                allowed=True,
                action=GuardrailAction.ALLOW,
                stage=GuardrailStage.AUTH_RBAC,
                reason="Document ACL disabled",
            )

        authorized: list[Any] = []
        denied_records: list[dict[str, Any]] = []

        for doc in docs:
            meta = getattr(doc, "metadata", {}) or {}
            ok, reason = self.can_access_document(user, meta)
            if ok:
                authorized.append(doc)
            else:
                denied_records.append(
                    {
                        "file_name": meta.get("file_name", "unknown"),
                        "chunk_index": meta.get("chunk_index", 0),
                        "reason": reason,
                    }
                )

        action = GuardrailAction.FILTER if denied_records else GuardrailAction.ALLOW
        result = GuardrailResult(
            allowed=True,
            action=action,
            stage=GuardrailStage.AUTH_RBAC,
            reason=(
                f"DLAC filtered {len(denied_records)} unauthorized chunk(s); {len(authorized)} authorized."
                if denied_records
                else f"All {len(authorized)} retrieved chunk(s) authorized for role '{user.role}'."
            ),
            violations=[f"dlac_denied:{d['file_name']}" for d in denied_records],
            metadata={
                "authorized_count": len(authorized),
                "denied_count": len(denied_records),
                "denied_details": denied_records,
            },
            latency_ms=(time.perf_counter() - start) * 1000,
        )
        return authorized, denied_records, result
