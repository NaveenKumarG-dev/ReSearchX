"""HTTP API client for the Streamlit frontend.

Communicates exclusively via the FastAPI contract without importing domain internals.
"""

import os
from typing import Any

import httpx

DEFAULT_API_URL = "http://127.0.0.1:8000"


class ApiError(Exception):
    """Sanitized client error raised for non-2xx or transport failures."""

    def __init__(self, status_code: int, code: str, message: str):
        super().__init__(message)
        self.status_code = status_code
        self.code = code
        self.message = message


def configured_api_url() -> str:
    return (os.getenv("RESEARCHX_API_URL") or "").strip().rstrip("/") or DEFAULT_API_URL


class ResearchXClient:
    """Thin synchronous client wrapping the ReSearchX FastAPI contract."""

    def __init__(
        self,
        base_url: str | None = None,
        *,
        timeout: float = 180.0,
        client: httpx.Client | None = None,
    ):
        self.base_url = (base_url or configured_api_url()).rstrip("/")
        self._owns_client = client is None
        self._client = client or httpx.Client(
            base_url=self.base_url,
            timeout=httpx.Timeout(timeout, connect=10.0),
        )

    def close(self) -> None:
        if self._owns_client:
            self._client.close()

    def _headers(self, session_id: str | None = None) -> dict[str, str]:
        return {"X-Session-Id": session_id} if session_id else {}

    def _request(
        self,
        method: str,
        path: str,
        *,
        session_id: str | None = None,
        json: dict[str, Any] | None = None,
        files: list[tuple[str, tuple[str, bytes, str]]] | None = None,
    ) -> Any:
        try:
            resp = self._client.request(
                method,
                path,
                headers=self._headers(session_id),
                json=json,
                files=files,
            )
        except httpx.TimeoutException as exc:
            raise ApiError(
                504,
                "CLIENT_TIMEOUT",
                "The backend request timed out. Retry or select fewer papers.",
            ) from exc
        except httpx.HTTPError as exc:
            raise ApiError(
                503,
                "BACKEND_UNAVAILABLE",
                "Cannot reach the ResearchX API backend. Verify it is running.",
            ) from exc

        if resp.status_code == 204:
            return None
        if resp.status_code >= 400:
            code = "API_ERROR"
            message = f"Request failed (HTTP {resp.status_code})."
            try:
                payload = resp.json()
                err = payload.get("error") if isinstance(payload, dict) else None
                if isinstance(err, dict):
                    code = str(err.get("code") or code)
                    message = str(err.get("message") or message)
            except ValueError:
                pass
            raise ApiError(resp.status_code, code, message)
        return resp.json()

    def health(self) -> dict[str, Any]:
        return self._request("GET", "/healthz")

    def ready(self) -> dict[str, Any]:
        return self._request("GET", "/readyz")

    def get_config(self) -> dict[str, Any]:
        return self._request("GET", "/api/v1/config")

    def create_session(self) -> dict[str, Any]:
        return self._request("POST", "/api/v1/sessions")

    def get_session(self, session_id: str) -> dict[str, Any]:
        return self._request(
            "GET", f"/api/v1/sessions/{session_id}", session_id=session_id
        )

    def delete_session(self, session_id: str) -> None:
        self._request("DELETE", f"/api/v1/sessions/{session_id}", session_id=session_id)

    def list_papers(self, session_id: str) -> dict[str, Any]:
        return self._request(
            "GET", f"/api/v1/sessions/{session_id}/papers", session_id=session_id
        )

    def upload_papers(
        self, session_id: str, files: list[tuple[str, bytes]]
    ) -> dict[str, Any]:
        multipart = [("files", (name, data, "application/pdf")) for name, data in files]
        return self._request(
            "POST",
            f"/api/v1/sessions/{session_id}/papers",
            session_id=session_id,
            files=multipart,
        )

    def set_scope(self, session_id: str, paper_ids: list[str]) -> dict[str, Any]:
        return self._request(
            "PUT",
            f"/api/v1/sessions/{session_id}/scope",
            session_id=session_id,
            json={"paper_ids": paper_ids},
        )

    def clear_papers(self, session_id: str) -> None:
        self._request(
            "DELETE", f"/api/v1/sessions/{session_id}/papers", session_id=session_id
        )

    def list_turns(self, session_id: str) -> dict[str, Any]:
        return self._request(
            "GET", f"/api/v1/sessions/{session_id}/turns", session_id=session_id
        )

    def clear_turns(self, session_id: str) -> None:
        self._request(
            "DELETE", f"/api/v1/sessions/{session_id}/turns", session_id=session_id
        )

    def search(
        self,
        session_id: str,
        query: str,
        paper_ids: list[str],
        ranking: str = "MiniLM-L6",
        limit: int = 10,
    ) -> dict[str, Any]:
        return self._request(
            "POST",
            f"/api/v1/sessions/{session_id}/search",
            session_id=session_id,
            json={
                "query": query,
                "paper_ids": paper_ids,
                "ranking": ranking,
                "limit": limit,
            },
        )

    def analyze(
        self,
        session_id: str,
        mode: str,
        question: str,
        paper_ids: list[str],
    ) -> dict[str, Any]:
        return self._request(
            "POST",
            f"/api/v1/sessions/{session_id}/analyze",
            session_id=session_id,
            json={
                "mode": mode,
                "question": question,
                "paper_ids": paper_ids,
            },
        )
