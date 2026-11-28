from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any
from uuid import uuid4

from guardrail.auth_guardrails import AuthAndAccessGuardrail
from guardrail.config import GuardrailConfig
from guardrail.context_guardrails import ContextAndPromptGuardrail
from guardrail.document_guardrails import DocumentInjectionGuardrail
from guardrail.input_guardrails import UserInputGuardrail
from guardrail.models import (
    GuardrailAction,
    GuardrailResult,
    GuardrailStage,
    GuardrailViolationError,
    UserContext,
)
from guardrail.monitoring import GuardrailMonitor
from guardrail.nemo_actions import register_nemo_actions
from guardrail.output_guardrails import LLMOutputGuardrail
from guardrail.response_guardrails import ResponseAndActionGuardrail
from guardrail.retrieval_guardrails import RetrievalGuardrail

logger = logging.getLogger(__name__)


class GuardrailManager:
    """Unified Facade orchestrating NVIDIA NeMo Guardrails & all 8 RAG security layers:
      1. User Input Guardrails
      2. Authentication & Authorization (RBAC + Document-Level Access Control)
      3. Document Injection Guardrails (Ingestion & Retrieval)
      4. Retrieval Guardrails
      5. Context & Prompt Guardrails
      6. LLM Output Guardrails
      7. Response & Action Guardrails
      8. Monitoring & Execution Guardrails
    """

    def __init__(
        self,
        config: GuardrailConfig | None = None,
        observability: Any | None = None,
    ) -> None:
        self.config = config or GuardrailConfig()
        self.monitor = GuardrailMonitor(config=self.config, observability=observability)
        self.input_guard = UserInputGuardrail(self.config)
        self.auth_guard = AuthAndAccessGuardrail(self.config)
        self.doc_guard = DocumentInjectionGuardrail(self.config)
        self.retrieval_guard = RetrievalGuardrail(
            config=self.config,
            auth_guardrail=self.auth_guard,
            doc_guardrail=self.doc_guard,
        )
        self.context_guard = ContextAndPromptGuardrail(self.config)
        self.output_guard = LLMOutputGuardrail(self.config)
        self.response_guard = ResponseAndActionGuardrail(
            config=self.config,
            auth_guardrail=self.auth_guard,
        )

        self.rails: Any | None = None
        self.nemo_enabled: bool = False
        self._init_nemo_rails()

    def _init_nemo_rails(self) -> None:
        """Initialize NVIDIA NeMo Guardrails (RailsConfig + LLMRails) and register custom actions."""
        if not self.config.enabled or not self.config.use_nemo_llm_rails:
            return

        config_dir = Path(self.config.nemo_config_path)
        if not config_dir.exists():
            logger.warning("NeMo Guardrails config directory not found at %s", config_dir)
            return

        # LLMRails requires an LLM backend when initializing OpenAI engine
        if not os.getenv("OPENAI_API_KEY"):
            logger.info(
                "OPENAI_API_KEY not set; NeMo RailsConfig loaded in deterministic-action mode."
            )
            try:
                from nemoguardrails import RailsConfig

                self.rails_config = RailsConfig.from_path(str(config_dir))
                self.nemo_enabled = True
            except Exception as exc:
                logger.warning("Failed to load NeMo RailsConfig: %s", exc)
            return

        try:
            from nemoguardrails import LLMRails, RailsConfig

            self.rails_config = RailsConfig.from_path(str(config_dir))
            self.rails = LLMRails(self.rails_config)
            register_nemo_actions(self.rails)
            self.nemo_enabled = True
            logger.info("NVIDIA NeMo Guardrails (LLMRails) initialized from %s", config_dir)
        except Exception as exc:
            logger.warning("NeMo LLMRails initialization skipped (%s); using local guardrail pipeline.", exc)
            self.rails = None

    def new_request_id(self) -> str:
        return str(uuid4())[:12]

    # ------------------------------------------------------------------
    # Stage 8 + 2: Execution Circuit Breaker & Auth/RBAC Check
    # ------------------------------------------------------------------
    def check_execution_and_auth(
        self,
        user: UserContext,
        action_name: str = "query",
        request_id: str = "",
        raise_on_block: bool = True,
    ) -> GuardrailResult:
        cb_res = self.monitor.check_execution_allowed()
        self.monitor.record_result(cb_res, user, request_id=request_id)
        if not cb_res.allowed:
            if raise_on_block:
                raise GuardrailViolationError(cb_res)
            return cb_res

        with self.monitor.observe_stage(GuardrailStage.AUTH_RBAC, user):
            auth_res = self.auth_guard.authenticate_and_authorize_action(user, action_name=action_name)
        self.monitor.record_result(auth_res, user, request_id=request_id)

        if not auth_res.allowed and raise_on_block:
            raise GuardrailViolationError(auth_res)
        return auth_res

    # ------------------------------------------------------------------
    # Stage 1: User Input Guardrail
    # ------------------------------------------------------------------
    def validate_user_input(
        self,
        query: str,
        user: UserContext,
        request_id: str = "",
        raise_on_block: bool = True,
    ) -> GuardrailResult:
        with self.monitor.observe_stage(GuardrailStage.USER_INPUT, user):
            res = self.input_guard.validate(query)
        self.monitor.record_result(res, user, request_id=request_id)
        if not res.allowed and raise_on_block:
            raise GuardrailViolationError(res)
        return res

    # ------------------------------------------------------------------
    # Stage 3: Document Injection Guardrail (Ingestion)
    # ------------------------------------------------------------------
    def scan_document_for_ingestion(
        self,
        text: str,
        metadata: dict[str, Any] | None = None,
        user: UserContext | None = None,
        request_id: str = "",
    ) -> GuardrailResult:
        resolved_user = user or UserContext.admin_user()
        with self.monitor.observe_stage(GuardrailStage.DOCUMENT_INJECTION, resolved_user):
            res = self.doc_guard.scan_for_ingestion(text, metadata=metadata)
        self.monitor.record_result(res, resolved_user, request_id=request_id)
        return res

    # ------------------------------------------------------------------
    # Stage 4: Retrieval Guardrails (DLAC + Doc Injection + Similarity/Dedup)
    # ------------------------------------------------------------------
    def guard_retrieval(
        self,
        docs: list[Any],
        user: UserContext,
        request_id: str = "",
    ) -> tuple[list[Any], list[GuardrailResult]]:
        with self.monitor.observe_stage(GuardrailStage.RETRIEVAL, user):
            filtered_docs, stage_results = self.retrieval_guard.apply(docs, user)
        for res in stage_results:
            self.monitor.record_result(res, user, request_id=request_id)
        return filtered_docs, stage_results

    # ------------------------------------------------------------------
    # Stage 5: Context & Prompt Guardrails
    # ------------------------------------------------------------------
    def guard_context(
        self,
        question: str,
        docs: list[Any],
        user: UserContext,
        request_id: str = "",
    ) -> tuple[list[Any], str, GuardrailResult]:
        with self.monitor.observe_stage(GuardrailStage.CONTEXT_PROMPT, user):
            guarded_docs, isolated_context, res = self.context_guard.guard_context(
                question=question, docs=docs, user=user
            )
        self.monitor.record_result(res, user, request_id=request_id)
        return guarded_docs, isolated_context, res

    # ------------------------------------------------------------------
    # Stage 6: LLM Output Guardrails
    # ------------------------------------------------------------------
    def guard_llm_output(
        self,
        answer: str,
        docs: list[Any],
        user: UserContext,
        request_id: str = "",
    ) -> GuardrailResult:
        with self.monitor.observe_stage(GuardrailStage.LLM_OUTPUT, user):
            res = self.output_guard.validate(answer=answer, docs=docs)
        self.monitor.record_result(res, user, request_id=request_id)
        return res

    # ------------------------------------------------------------------
    # Stage 7: Response & Action Guardrails
    # ------------------------------------------------------------------
    def guard_response(
        self,
        answer: str,
        authorized_docs: list[Any],
        user: UserContext,
        request_id: str = "",
    ) -> tuple[str, list[dict[str, Any]], GuardrailResult]:
        with self.monitor.observe_stage(GuardrailStage.RESPONSE_ACTION, user):
            final_text, citations, res = self.response_guard.finalize_response(
                answer=answer, authorized_docs=authorized_docs
            )
        self.monitor.record_result(res, user, request_id=request_id)
        return final_text, citations, res

    def authorize_action(
        self,
        user: UserContext,
        action_name: str,
        request_id: str = "",
        raise_on_block: bool = True,
    ) -> GuardrailResult:
        with self.monitor.observe_stage(GuardrailStage.RESPONSE_ACTION, user):
            res = self.response_guard.authorize_action(user=user, action_name=action_name)
        self.monitor.record_result(res, user, request_id=request_id)
        if not res.allowed and raise_on_block:
            raise GuardrailViolationError(res)
        return res

    # ------------------------------------------------------------------
    # Optional NeMo LLMRails Direct Execution
    # ------------------------------------------------------------------
    async def run_nemo_rails_async(
        self,
        user_message: str,
        user: UserContext | None = None,
        relevant_chunks: list[str] | None = None,
    ) -> dict[str, Any]:
        """Run a message directly through NVIDIA NeMo LLMRails (when OPENAI_API_KEY is configured)."""
        if self.rails is None:
            return {
                "used_nemo_llm": False,
                "message": "NeMo LLMRails inactive (no OPENAI_API_KEY); deterministic guardrail pipeline active.",
            }
        resolved_user = user or UserContext.default_employee()
        context = {
            "user_role": resolved_user.role,
            "is_authenticated": resolved_user.is_authenticated,
            "clearance_level": resolved_user.clearance_level,
            "relevant_chunks": relevant_chunks or [],
        }
        response = await self.rails.generate_async(
            messages=[
                {"role": "context", "content": context},
                {"role": "user", "content": user_message},
            ]
        )
        return {"used_nemo_llm": True, "response": response}
