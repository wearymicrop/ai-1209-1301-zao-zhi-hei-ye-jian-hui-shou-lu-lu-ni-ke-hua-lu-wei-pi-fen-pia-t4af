"""Stdlib ThreadingHTTPServer API for causticizing micro-batch alignment."""

from __future__ import annotations

import json
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Callable, Dict, Tuple
from urllib.parse import urlparse

from caustify_align.pipeline import CaustifyAlignmentPipeline
from caustify_align.vat_ledger import (
    BatchPayloadChangedError,
    LedgerRuleMissingError,
    LedgerVersionConflictError,
)


RouteHandler = Callable[[Dict[str, Any]], Tuple[int, Dict[str, Any]]]


class CaustifyHttpApp:
    """In-process dispatchable HTTP application wrapping CaustifyAlignmentPipeline."""

    def __init__(self, pipeline: CaustifyAlignmentPipeline) -> None:
        self._pipeline = pipeline
        self._routes: Dict[Tuple[str, str], RouteHandler] = {
            ("GET", "/healthz"): self._handle_healthz,
            ("GET", "/routes"): self._handle_routes,
            ("GET", "/api/v1/caustify/ledger"): self._handle_ledger,
            ("POST", "/api/v1/caustify/align"): self._handle_align,
            ("POST", "/api/v1/caustify/reconcile"): self._handle_reconcile,
            ("POST", "/api/v1/caustify/revisions"): self._handle_revisions,
        }

    @property
    def pipeline(self) -> CaustifyAlignmentPipeline:
        return self._pipeline

    def dispatch(self, method: str, path: str, body_bytes: bytes = b"") -> Tuple[int, Dict[str, Any]]:
        clean_path = urlparse(path).path
        handler = self._routes.get((method.upper(), clean_path))
        if handler is None:
            return int(HTTPStatus.NOT_FOUND), {
                "error": "route_not_found",
                "method": method.upper(),
                "path": clean_path,
            }
        payload: Dict[str, Any] = {}
        if body_bytes:
            try:
                decoded = json.loads(body_bytes.decode("utf-8"))
                if not isinstance(decoded, dict):
                    return int(HTTPStatus.BAD_REQUEST), {"error": "json_body_must_be_object"}
                payload = decoded
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                return int(HTTPStatus.BAD_REQUEST), {"error": "invalid_json", "detail": str(exc)}
        try:
            return handler(payload)
        except BatchPayloadChangedError as exc:
            return int(HTTPStatus.CONFLICT), {
                "error": "batch_payload_changed",
                "detail": str(exc),
                "batch_id": exc.batch_id,
                "stored_payload_digest": exc.stored_digest,
                "submitted_payload_digest": exc.submitted_digest,
            }
        except LedgerVersionConflictError as exc:
            return int(HTTPStatus.CONFLICT), {"error": "revision_conflict", "detail": str(exc)}
        except LedgerRuleMissingError as exc:
            return int(HTTPStatus.NOT_FOUND), {"error": "rule_not_found", "detail": str(exc)}
        except (KeyError, TypeError, ValueError) as exc:
            return int(HTTPStatus.BAD_REQUEST), {"error": "invalid_request", "detail": str(exc)}

    def _handle_healthz(self, _payload: Dict[str, Any]) -> Tuple[int, Dict[str, Any]]:
        active = self._pipeline.ledger.fetch_active_rule()
        return int(HTTPStatus.OK), {
            "status": "ok",
            "service": "caustify_align",
            "active_rule_version": active.rule_version,
            "state_revision": self._pipeline.current_revision(),
        }

    def _handle_routes(self, _payload: Dict[str, Any]) -> Tuple[int, Dict[str, Any]]:
        listing = [
            {"method": method, "path": route_path}
            for method, route_path in sorted(self._routes)
        ]
        return int(HTTPStatus.OK), {"routes": listing}

    def _handle_ledger(self, _payload: Dict[str, Any]) -> Tuple[int, Dict[str, Any]]:
        return int(HTTPStatus.OK), self._pipeline.ledger_snapshot()

    def _handle_align(self, payload: Dict[str, Any]) -> Tuple[int, Dict[str, Any]]:
        batch_id = str(payload["batch_id"])
        records = payload["records"]
        if not isinstance(records, list):
            raise ValueError("records must be a list")
        result = self._pipeline.align_batch(
            batch_id=batch_id,
            records=records,
            window_start_ts=payload.get("window_start_ts"),
            window_end_ts=payload.get("window_end_ts"),
            micro_batch_size=int(payload.get("micro_batch_size", 4)),
            pad_to_multiple=bool(payload.get("pad_to_multiple", False)),
            expected_revision=payload.get("expected_revision"),
            rule_version=payload.get("rule_version"),
        )
        return int(HTTPStatus.OK), result

    def _handle_reconcile(self, payload: Dict[str, Any]) -> Tuple[int, Dict[str, Any]]:
        batch_id = str(payload.get("batch_id", "reconcile-probe"))
        records = payload["records"]
        if not isinstance(records, list):
            raise ValueError("records must be a list")
        result = self._pipeline.reconcile_batch(
            batch_id=batch_id,
            records=records,
            window_start_ts=payload.get("window_start_ts"),
            window_end_ts=payload.get("window_end_ts"),
        )
        return int(HTTPStatus.OK), result

    def _handle_revisions(self, payload: Dict[str, Any]) -> Tuple[int, Dict[str, Any]]:
        action = str(payload.get("action", "register"))
        if action == "retract":
            batch_id = str(payload["batch_id"])
            reason = str(payload.get("reason", "http_retraction"))
            return int(HTTPStatus.OK), self._pipeline.retract_batch(batch_id, reason=reason)
        activate = bool(payload.get("activate", True))
        return int(HTTPStatus.OK), self._pipeline.register_rule(payload, activate=activate)


def build_http_server(
    host: str,
    port: int,
    pipeline: CaustifyAlignmentPipeline,
) -> ThreadingHTTPServer:
    app = CaustifyHttpApp(pipeline)

    class CaustifyRequestHandler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:  # noqa: N802
            self._serve("GET")

        def do_POST(self) -> None:  # noqa: N802
            self._serve("POST")

        def _serve(self, method: str) -> None:
            length = int(self.headers.get("Content-Length", "0") or "0")
            body = self.rfile.read(length) if length > 0 else b""
            status, data = app.dispatch(method, self.path, body)
            encoded = json.dumps(data, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)

        def log_message(self, format: str, *args: object) -> None:  # noqa: A002
            return None

    server = ThreadingHTTPServer((host, port), CaustifyRequestHandler)
    return server
