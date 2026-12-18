"""GUI state for one explicitly confirmed review or analysis retry."""
from __future__ import annotations

import re

from gui_qt.user_copy import REVIEW_RETRY_COPY
from gui_qt.workflows.translation_workflow import WorkflowUpdate


class ReviewRetry:
    """Accept only a command-bound CLI refusal, never a token from free text."""

    def __init__(self, command: str):
        self.command = command
        self.token = ""
        self.args: list[str] = []

    def completed(self, document: dict | None) -> WorkflowUpdate | None:
        self.token = ""
        self.args = []
        if not document or document.get("command") != self.command or document.get("ok") is not False:
            return None
        error = document.get("error")
        if not isinstance(error, dict):
            return None
        if error.get("code") == "REVIEW_RECOVERY_REFUSED":
            return WorkflowUpdate("failed", "无法恢复请求", REVIEW_RETRY_COPY["refused"], [])
        details = error.get("details")
        token = details.get("confirmation_token") if isinstance(details, dict) else None
        if (error.get("code") == "REVIEW_OUTCOME_UNKNOWN"
                and error.get("suggested_action") == "confirm_review_retry"
                and isinstance(token, str) and re.fullmatch("[0-9a-f]{64}", token)):
            self.token = token
            return WorkflowUpdate("stopped", REVIEW_RETRY_COPY["title"], REVIEW_RETRY_COPY["paused"], [])
        return None

    def confirm(self) -> WorkflowUpdate:
        if not self.token:
            raise ValueError("No pending request to retry")
        self.args = ["--retry-unknown", self.token]
        self.token = ""
        return WorkflowUpdate("running", REVIEW_RETRY_COPY["retrying"], REVIEW_RETRY_COPY["confirm"],
                              [], should_continue=True)
