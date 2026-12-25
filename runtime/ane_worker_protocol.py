#!/usr/bin/env python3
"""Protocole JSON-lines local pour le worker Voxtral ANE (stdlib uniquement)."""
from __future__ import annotations

import json
import socket
from pathlib import Path
from typing import Any

MAX_RESPONSE_BYTES = 32 * 1024 * 1024


class WorkerProtocolError(RuntimeError):
    pass


def request(socket_path: str | Path, payload: dict[str, Any], timeout: float = 900.0) -> dict[str, Any]:
    """Envoie une requête et lit une réponse JSON sur une connexion Unix."""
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
                    raise WorkerProtocolError("réponse du worker trop volumineuse")
                if b"\n" in chunk:
                    break
            raw = b"".join(chunks).split(b"\n", 1)[0]
    except (OSError, socket.timeout) as error:
        raise WorkerProtocolError(f"connexion au worker impossible: {error}") from error
    if not raw:
        raise WorkerProtocolError("réponse vide du worker")
    try:
        response = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, ValueError) as error:
        raise WorkerProtocolError(f"réponse JSON invalide: {error}") from error
    if not isinstance(response, dict):
        raise WorkerProtocolError("réponse du worker non objet")
    if not response.get("ok", False):
        error = response.get("error", {})
        raise WorkerProtocolError(
            f"erreur worker {error.get('type', 'Error')}: {error.get('message', response)}"
        )
    result = response.get("result")
    if not isinstance(result, dict):
        raise WorkerProtocolError("résultat du worker absent ou invalide")
    return result
