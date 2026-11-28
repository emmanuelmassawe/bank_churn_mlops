"""RFC 7807 problem details — one error shape for the whole API."""

from __future__ import annotations

from typing import Any

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

PROBLEM_CONTENT_TYPE = "application/problem+json"


def problem(
    status: int,
    title: str,
    detail: str = "",
    *,
    type_: str = "about:blank",
    request_id: str | None = None,
    **extra: Any,
) -> JSONResponse:
    """Build an RFC 7807 response."""
    body: dict[str, Any] = {"type": type_, "title": title, "status": status}
    if detail:
        body["detail"] = detail
    if request_id:
        body["request_id"] = request_id
    body.update(extra)
    headers = {"Content-Type": PROBLEM_CONTENT_TYPE}
    if status == 503:
        headers["Retry-After"] = "5"
    return JSONResponse(status_code=status, content=body, headers=headers)


def install_error_handlers(app: FastAPI) -> None:
    """Register the handlers on the app."""

    @app.exception_handler(RequestValidationError)
    async def _validation(_: Request, exc: RequestValidationError) -> JSONResponse:
        return problem(
            422,
            "Validation Error",
            "Request body failed validation.",
            type_="https://errors/churn/validation",
            errors=[{"loc": list(e.get("loc", [])), "msg": e.get("msg", "")} for e in exc.errors()][
                :20
            ],
        )

    @app.exception_handler(StarletteHTTPException)
    async def _http(_: Request, exc: StarletteHTTPException) -> JSONResponse:
        return problem(
            exc.status_code,
            str(exc.detail),
            type_=f"https://errors/churn/http/{exc.status_code}",
        )
