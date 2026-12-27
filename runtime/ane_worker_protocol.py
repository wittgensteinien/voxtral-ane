#!/usr/bin/env python3
"""Local JSON-lines protocol for the Voxtral ANE worker (stdlib only)."""
from __future__ import annotations

import json
import socket
from pathlib import Path
from typing import Any

MAX_RESPONSE_BYTES = 32 * 1024 * 1024


class WorkerProtocolError(RuntimeError):
    pass


def request(socket_path: str | Path, payload: dict[str, Any], timeout: float = 900.0) -> dict[str, Any]:
    """Send a request and read a JSON response over a Unix socket connection."""
    path = str(socket_path)
    try:
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as connection:
            connection.settimeout(float(timeout))
            connection.connect(path)
            data = (json.dumps(payload, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8")
            connection.sendall(data)
            chunks = []
            total = 0
            while True:
                chunk = connection.recv(65536)
                if not chunk:
                    break
                chunks.append(chunk)
                total += len(chunk)
                if total > MAX_RESPONSE_BYTES:
                    raise WorkerProtocolError("worker response too large")
                if b"\n" in chunk:
                    break
            raw = b"".join(chunks).split(b"\n", 1)[0]
    except (OSError, socket.timeout) as error:
        raise WorkerProtocolError(f"cannot connect to worker: {error}") from error
    if not raw:
        raise WorkerProtocolError("empty response from worker")
    try:
        response = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, ValueError) as error:
        raise WorkerProtocolError(f"invalid JSON response: {error}") from error
    if not isinstance(response, dict):
        raise WorkerProtocolError("worker response is not a JSON object")
    if not response.get("ok", False):
        error = response.get("error", {})
        raise WorkerProtocolError(
            f"worker error {error.get('type', 'Error')}: {error.get('message', response)}"
        )
    result = response.get("result")
    if not isinstance(result, dict):
        raise WorkerProtocolError("missing or invalid worker result")
    return result
