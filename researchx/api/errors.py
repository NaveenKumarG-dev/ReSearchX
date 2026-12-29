"""Unified error types, sanitized provider error mapping, and exception handlers."""

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from researchx.domain import LibraryError

from .schemas import ErrorDetail, ErrorResponse


class ApiServiceError(Exception):
    def __init__(self, status_code: int, code: str, message: str):
        super().__init__(message)
        self.status_code = status_code
        self.code = code
        self.message = message


def map_provider_error(exc: Exception) -> ApiServiceError:
    """Map LLM/provider failures to sanitized HTTP status codes and messages."""
    text = str(exc).lower()
    if "timeout" in text or "deadline" in text:
        return ApiServiceError(
            504,
            "PROVIDER_TIMEOUT",
            "The request timed out. Retry or select fewer papers.",
        )
    if "429" in text or "quota" in text or "rate limit" in text:
        return ApiServiceError(
            429,
            "PROVIDER_RATE_LIMIT",
            "Gemini quota reached. Check your API plan or retry later.",
        )
    if (
        "api_key" in text
        or "401" in text
        or "403" in text
        or "unauthenticated" in text
        or "permission_denied" in text
    ):
        return ApiServiceError(
            502,
            "PROVIDER_AUTH_ERROR",
            "Gemini access denied. Check the key and model permissions.",
        )
    if "404" in text or "not_found" in text or "model not found" in text:
        return ApiServiceError(
            502,
            "PROVIDER_MODEL_NOT_FOUND",
            "Configured Gemini model was not found. Check GEMINI_MODEL.",
        )
    return ApiServiceError(
        502,
        "PROVIDER_ERROR",
        "Request failed. Check connectivity and model settings, then retry with a shorter query.",
    )


def _error_response(
    status_code: int, code: str, message: str, request: Request
) -> JSONResponse:
    req_id = getattr(request.state, "request_id", None)
    body = ErrorResponse(
        error=ErrorDetail(code=code, message=message, request_id=req_id)
    )
    headers = {"X-Request-ID": req_id} if req_id else {}
    return JSONResponse(
        status_code=status_code, content=body.model_dump(), headers=headers
    )


def register_exception_handlers(app: FastAPI) -> None:
    @app.exception_handler(ApiServiceError)
    async def handle_api_error(request: Request, exc: ApiServiceError):
        return _error_response(exc.status_code, exc.code, exc.message, request)

    @app.exception_handler(LibraryError)
    async def handle_library_error(request: Request, exc: LibraryError):
        return _error_response(400, "DOMAIN_ERROR", str(exc), request)

    @app.exception_handler(RequestValidationError)
    async def handle_validation_error(request: Request, exc: RequestValidationError):
        details = "; ".join(
            f"{'.'.join(str(p) for p in err.get('loc', ()))}: {err.get('msg', 'invalid')}"
            for err in exc.errors()[:5]
        )
        return _error_response(
            422, "VALIDATION_ERROR", details or "Invalid request payload.", request
        )

    @app.exception_handler(HTTPException)
    async def handle_http_error(request: Request, exc: HTTPException):
        msg = exc.detail if isinstance(exc.detail, str) else "Request failed."
        return _error_response(exc.status_code, "HTTP_ERROR", msg, request)

    @app.exception_handler(Exception)
    async def handle_unexpected_error(request: Request, _exc: Exception):
        return _error_response(
            500, "INTERNAL_ERROR", "An unexpected server error occurred.", request
        )
