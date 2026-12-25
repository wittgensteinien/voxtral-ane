#!/usr/bin/env python3
"""Worker Voxtral ANE persistant sur socket Unix, protocole JSON-lines.

Exemple (après avoir activé le venv Core AI) :
  python3 runtime/ane_worker.py \
    --encoder assets/ane/encoder1600/encoder.aimodel \
    --chunks assets/ane/pal4/chunk0/decoder.aimodel assets/ane/pal4/chunk1/decoder.aimodel \
    --lm-head assets/ane/lmhead/lmhead.aimodel

Le serveur charge les assets une seule fois. Les requêtes `transcribe` sont
sérialisées par un verrou ; `AnePipeline` recrée les states KV et les wrappers
pour chaque essai. Les opérations sont `health`, `stats`, `transcribe` et
`shutdown`. Le client VAD doit utiliser le même venv et les mêmes sources : leur
`runtime_sha256` est comparé à celui du worker.
"""
from __future__ import annotations

import argparse
import asyncio
import importlib
import json
import math
import os
import socket
import stat
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

_PROCESS_STARTED = time.perf_counter()

import numpy as np
import soundfile as sf

from runtime.ane_asset_identity import assets_fingerprint, runtime_fingerprint  # noqa: E402
from runtime.ane_defaults import (  # noqa: E402
    DEFAULT_MIN_RMS_DB,
    DEFAULT_MIN_TEXT_LOGPROB,
    DEFAULT_MIN_TEXT_MARGIN,
    DEFAULT_VAD_THRESHOLD_DB,
)
from runtime.ane_pipeline import AnePipeline, PipelineConfig  # noqa: E402
from tools.paths import worker_socket  # noqa: E402

# Le paquet « export » s'importe via importlib (pas de syntaxe import dédiée).
ex_dec = importlib.import_module("export.export_voxtral_decoder")


def display_path(value) -> str:
    """Chemin affichable sans révéler le répertoire personnel."""
    text = str(value)
    home = str(Path.home())
    return text.replace(home, "~") if home and home in text else text


def json_safe(value):
    """Convertit les métriques en JSON strict et exclut les tableaux binaires."""
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, np.generic):
        return json_safe(value.item())
    if isinstance(value, np.ndarray):
        return f"<ndarray shape={list(value.shape)} dtype={value.dtype}>"
    if isinstance(value, Path):
        return display_path(value)
    if isinstance(value, dict):
        return {
            str(key): json_safe(item)
            for key, item in value.items()
            if not str(key).startswith("_")
        }
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    return str(value)


class WorkerState:
    def __init__(self, args):
        self.args = args
        self.pipeline = None
        self.lock = asyncio.Lock()
        self.shutdown_event = asyncio.Event()
        self.startup_seconds = 0.0
        self.last_timing = None
        self.loaded_assets_sha256 = None
        self.loaded_runtime_sha256 = None
        self.loaded_paths = None

    async def load(self):
        args = self.args
        # Résoudre une fois, dans le cwd du worker : le pipeline et les
        # empreintes désignent alors exactement les mêmes fichiers.
        paths = {
            "model_dir": Path(args.model_dir).expanduser().resolve(),
            "encoder": Path(args.encoder).expanduser().resolve(),
            "chunks": [Path(path).expanduser().resolve() for path in args.chunks],
            "lm_head": Path(args.lm_head).expanduser().resolve(),
        }
        assets_before = assets_fingerprint(
            paths["model_dir"], paths["encoder"], paths["chunks"], paths["lm_head"]
        )
        runtime_before = runtime_fingerprint()
        config = PipelineConfig(
            model_dir=paths["model_dir"],
            chunks=paths["chunks"],
            encoder=paths["encoder"],
            lm_head=paths["lm_head"],
            t_mel=args.t_mel,
            ctx=args.ctx,
            prefill_qlen=args.prefill_qlen,
            compute_unit=args.compute_unit,
            lm_device=args.lm_device,
            max_new=args.max_new,
        )
        self.pipeline = AnePipeline(config)
        await self.pipeline.load(load_encoder=True)
        assets_after = assets_fingerprint(
            paths["model_dir"], paths["encoder"], paths["chunks"], paths["lm_head"]
        )
        runtime_after = runtime_fingerprint()
        if assets_before != assets_after or runtime_before != runtime_after:
            raise RuntimeError("assets ou sources modifiés pendant le chargement du worker")
        self.loaded_paths = paths
        self.loaded_assets_sha256 = assets_after
        self.loaded_runtime_sha256 = runtime_after
        self.startup_seconds = time.perf_counter() - _PROCESS_STARTED

    def worker_meta(self):
        return {
            "pid": os.getpid(),
            "load_seconds": float(self.pipeline.load_seconds),
            "startup_seconds": float(self.startup_seconds),
            "request_count": int(self.pipeline.request_count),
        }

    def config_view(self):
        args = self.args
        paths = self.loaded_paths or {
            "model_dir": Path(args.model_dir).expanduser().resolve(),
            "encoder": Path(args.encoder).expanduser().resolve(),
            "chunks": [Path(path).expanduser().resolve() for path in args.chunks],
            "lm_head": Path(args.lm_head).expanduser().resolve(),
        }
        return {
            "model_dir": paths["model_dir"],
            "encoder": paths["encoder"],
            "chunks": paths["chunks"],
            "lm_head": paths["lm_head"],
            "assets_sha256": self.loaded_assets_sha256,
            "runtime_sha256": self.loaded_runtime_sha256,
            "t_mel": args.t_mel,
            "ctx": args.ctx,
            "prefill_qlen": args.prefill_qlen,
            "compute_unit": args.compute_unit,
            "lm_device": args.lm_device,
            "max_new": args.max_new,
            "default_spec_draft": args.spec_draft,
            "default_fallback": args.fallback,
        }

    def health(self):
        return {
            "status": "ok" if self.pipeline.loaded else "loading",
            "loaded": bool(self.pipeline.loaded),
            "socket": display_path(self.args.socket),
            "config": self.config_view(),
            "worker": self.worker_meta(),
        }

    def stats(self):
        return {
            "worker": self.worker_meta(),
            "profile_totals": dict(self.pipeline.profile_totals),
            "last_timing": self.last_timing,
        }

    async def transcribe(self, payload):
        if "wav" not in payload:
            raise ValueError("champ wav requis")
        wav_path = Path(payload["wav"]).expanduser()
        wav, sr = sf.read(str(wav_path), dtype="float32")
        if wav.ndim > 1:
            wav = wav.mean(axis=1)
        embeds_path = payload.get("audio_embeds")
        embeds = np.load(Path(embeds_path).expanduser()) if embeds_path else None
        temperatures = payload.get("temperatures", [0.2, 0.4])
        if isinstance(temperatures, str):
            temperatures = [item for item in temperatures.split(",") if item.strip()]
        temperatures = tuple(float(item) for item in temperatures)
        result = await self.pipeline.transcribe(
            wav,
            sr=int(sr),
            audio_embeds=embeds,
            spec_draft=int(payload.get("spec_draft", self.args.spec_draft)),
            max_new=int(payload.get("max_new", self.args.max_new)),
            fallback=str(payload.get("fallback", self.args.fallback)),
            shift_ms=int(payload.get("shift_ms", 120)),
            temperatures=temperatures,
            seed=int(payload.get("seed", 0)),
            vad_threshold_db=payload.get("vad_threshold_db", DEFAULT_VAD_THRESHOLD_DB),
            min_rms_db=(None if payload.get("min_rms_db", DEFAULT_MIN_RMS_DB) is None
                        else float(payload.get("min_rms_db", DEFAULT_MIN_RMS_DB))),
            min_text_margin=float(payload.get("min_text_margin", DEFAULT_MIN_TEXT_MARGIN)),
            min_text_logprob=float(payload.get("min_text_logprob", DEFAULT_MIN_TEXT_LOGPROB)),
            suppress_non_speech=bool(payload.get("suppress_non_speech", True)),
        )
        save_embeds = payload.get("save_embeds")
        if save_embeds:
            destination = Path(save_embeds).expanduser()
            destination.parent.mkdir(parents=True, exist_ok=True)
            np.save(destination, result["_audio_embeds"])
        self.last_timing = result["timing"]
        return {
            "generated_ids": result["generated_ids"],
            "text": result["text"],
            "timing": result["timing"],
            "detection": result["detection"],
            "initial_detection": result["initial_detection"],
            "attempts": result["timing"]["attempts"],
            "worker": self.worker_meta(),
        }

    async def handle(self, payload):
        operation = payload.get("op", "health")
        async with self.lock:
            if operation == "health":
                return self.health(), operation
            if operation == "stats":
                return self.stats(), operation
            if operation == "transcribe":
                return await self.transcribe(payload), operation
            if operation == "shutdown":
                return {"status": "shutting_down", "worker": self.worker_meta()}, operation
            raise ValueError(f"opération inconnue: {operation}")


async def handle_client(state, reader, writer):
    operation = None
    try:
        while True:
            line = await reader.readline()
            if not line:
                break
            try:
                payload = json.loads(line.decode("utf-8"))
                if not isinstance(payload, dict):
                    raise ValueError("requête JSON non objet")
                result, operation = await state.handle(payload)
                response = {"ok": True, "result": json_safe(result)}
            except Exception as error:
                operation = None
                response = {
                    "ok": False,
                    "error": {
                        "type": type(error).__name__,
                        "message": display_path(str(error)),
                    },
                }
            writer.write((json.dumps(response, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8"))
            await writer.drain()
            if operation == "shutdown":
                state.shutdown_event.set()
                break
    finally:
        writer.close()
        try:
            await writer.wait_closed()
        except (OSError, ConnectionError):
            pass


def prepare_socket(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists() and not path.is_symlink():
        return
    if not stat.S_ISSOCK(path.lstat().st_mode):
        raise RuntimeError(f"refus d'écraser un fichier non-socket: {display_path(path)}")
    probe = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    try:
        probe.settimeout(0.25)
        probe.connect(str(path))
    except OSError:
        path.unlink()
    else:
        raise RuntimeError(f"un worker répond déjà sur {display_path(path)}")
    finally:
        probe.close()


async def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--socket", type=Path, default=worker_socket())
    parser.add_argument("--model-dir", type=Path, default=ex_dec.MODEL_DIR)
    parser.add_argument("--encoder", type=Path, default=Path("assets/ane/encoder1600/encoder.aimodel"))
    parser.add_argument("--chunks", type=Path, nargs="+", required=True)
    parser.add_argument("--lm-head", type=Path, default=Path("assets/ane/lmhead/lmhead.aimodel"))
    parser.add_argument("--t-mel", type=int, default=1600)
    parser.add_argument("--ctx", type=int, default=512)
    parser.add_argument("--prefill-qlen", type=int, default=8, choices=(8, 16, 64))
    parser.add_argument("--compute-unit", default="neural-engine", choices=("neural-engine", "gpu", "cpu"))
    parser.add_argument("--lm-device", default="ane", choices=("ane", "gpu", "cpu"))
    parser.add_argument("--max-new", type=int, default=256)
    parser.add_argument("--spec-draft", type=int, default=32)
    parser.add_argument("--fallback", default="auto", choices=("none", "auto", "shift", "sample"))
    args = parser.parse_args()

    prepare_socket(args.socket)
    state = WorkerState(args)
    await state.load()
    server = await asyncio.start_unix_server(
        lambda reader, writer: handle_client(state, reader, writer),
        path=str(args.socket),
        limit=1024 * 1024,
    )
    os.chmod(args.socket, 0o600)
    print(
        f"WORKER_READY socket={display_path(args.socket)} "
        f"load_seconds={state.pipeline.load_seconds:.3f} "
        f"startup_seconds={state.startup_seconds:.3f}",
        flush=True,
    )
    try:
        async with server:
            await state.shutdown_event.wait()
    finally:
        if args.socket.exists() and stat.S_ISSOCK(args.socket.lstat().st_mode):
            args.socket.unlink()
        print("WORKER_STOPPED", flush=True)


if __name__ == "__main__":
    asyncio.run(main())
