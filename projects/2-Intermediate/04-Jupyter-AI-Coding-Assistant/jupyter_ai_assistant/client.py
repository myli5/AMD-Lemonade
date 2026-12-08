"""Kernel-side HTTP client for the assistant API."""

from __future__ import annotations

from typing import Optional

import httpx

from .config import get_settings
from .schemas import Action, AssistRequest, AssistResponse, HealthResponse, NotebookContext


class AssistantAPIError(RuntimeError):
    pass


class AssistantClient:
    def __init__(self, base_url: Optional[str] = None, timeout: Optional[float] = None,
                 transport: Optional[httpx.BaseTransport] = None):
        s = get_settings()
        self.base_url = (base_url or s.resolved_api_url).rstrip("/")
        self._http = httpx.Client(base_url=self.base_url, timeout=timeout or s.request_timeout + 10,
                                  transport=transport)

    def health(self) -> HealthResponse:
        try:
            r = self._http.get("/health", timeout=10)
        except httpx.HTTPError as exc:
            raise AssistantAPIError(f"Assistant API not reachable at {self.base_url}: {exc}") from exc
        r.raise_for_status()
        return HealthResponse.model_validate(r.json())

    def assist(self, action: Action | str, code: str = "", instruction: str = "",
               context: Optional[NotebookContext] = None) -> AssistResponse:
        req = AssistRequest(action=Action(action), code=code, instruction=instruction,
                            context=context or NotebookContext())
        try:
            r = self._http.post("/v1/assist", json=req.model_dump(mode="json"))
        except httpx.HTTPError as exc:
            raise AssistantAPIError(
                f"Assistant API not reachable at {self.base_url}: {exc}. "
                "Start it with `jupyter-ai-assistant-server` or `%ai_start`."
            ) from exc
        if r.status_code >= 400:
            try:
                detail = r.json().get("detail", r.text)
            except ValueError:
                detail = r.text
            raise AssistantAPIError(f"Assistant API error {r.status_code}: {detail}")
        return AssistResponse.model_validate(r.json())
