#!/usr/bin/env python3
"""Transcription de fichiers longs par découpage VAD, validation et fusion.

Par défaut le pipeline ANE est chargé une fois dans ce processus. Avec
`--worker-socket`, les tranches sont envoyées séquentiellement au worker local
déjà démarré. `--prepare-only` écrit le plan et valide les limites processeur
sans charger les assets ANE.
"""
from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import math
import sys
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.paths import DEFAULT_MODEL_DIR, validation_dir  # noqa: E402

from eval.compute_validation_metrics import normalize_text, rate_metrics  # noqa: E402
from runtime import vad_chunking as _vad_chunking  # noqa: E402
from runtime.ane_asset_identity import assets_fingerprint, runtime_fingerprint  # noqa: E402
from runtime.ane_defaults import (  # noqa: E402
    DEFAULT_MIN_RMS_DB,
    DEFAULT_MIN_TEXT_LOGPROB,
    DEFAULT_MIN_TEXT_MARGIN,
    DEFAULT_VAD_THRESHOLD_DB,
)
from runtime.vad_chunking import (  # noqa: E402
    NoSilenceCutError,
    merge_vad_texts,
    plan_vad_segments,
    read_pcm16_wav,
    write_pcm16_segment,
)


class SegmentValidationError(ValueError):
    pass


def display_path(value) -> str:
    text = str(value)
    home = str(Path.home())
    return text.replace(home, "~") if home and home in text else text


def asset_path(value: Path) -> Path:
    value = Path(value).expanduser()
    return value if value.is_absolute() else ROOT / value


FINGERPRINT_VERSION = 1


def _hash_payload(payload) -> str:
    encoded = json.dumps(
        payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"), default=str
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _source_sha256(path) -> str:
    """SHA256 du fichier source ; pour le planificateur, celui du module
    runtime.vad_chunking effectivement importé."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def local_assets_fingerprint(args) -> str:
    return assets_fingerprint(
        asset_path(args.model_dir),
        asset_path(args.encoder),
        [asset_path(path) for path in args.chunks],
        asset_path(args.lm_head),
    )


def _identity_call(call):
    try:
        return call()
    except OSError as error:
        raise ValueError(f"empreinte des assets/runtime impossible: {display_path(error)}") from error


def transcription_fingerprint(args, assets_sha256=None, runtime_sha256=None) -> str:
    """Hash des poids chargés, du runtime et des paramètres de décodage."""
    return _hash_payload({
        "version": FINGERPRINT_VERSION,
        "assets_sha256": assets_sha256 or local_assets_fingerprint(args),
        "runtime_sha256": runtime_sha256 or runtime_fingerprint(),
        "t_mel": args.t_mel,
        "ctx": args.ctx,
        "prefill_qlen": args.prefill_qlen,
        "compute_unit": args.compute_unit,
        "lm_device": args.lm_device,
        "max_new": args.max_new,
        "spec_draft": args.spec_draft,
        "fallback": args.fallback,
        "fallback_shift_ms": args.fallback_shift_ms,
        "fallback_temperatures": list(args.fallback_temperatures),
        "seed": args.seed,
        "vad_threshold_db": args.vad_threshold_db,
        "min_rms_db": args.min_rms_db,
        "min_text_margin": args.min_text_margin,
        "min_text_logprob": args.min_text_logprob,
        "suppress_non_speech": not args.no_suppress_non_speech,
    })


def plan_fingerprint(args, item) -> str:
    """Hash du source PCM et de toutes les bornes du plan courant."""
    return _hash_payload({
        "version": FINGERPRINT_VERSION,
        "planner_source_sha256": _source_sha256(_vad_chunking.__file__),
        "source_sha256": item["source_sha256"],
        "sample_rate": item["sr"],
        "planning": {
            "target_seconds": args.target_seconds,
            "max_seconds": args.max_segment_seconds,
            "min_seconds": args.min_segment_seconds,
            "overlap_seconds": args.overlap_seconds,
            "allow_forced": args.allow_forced_cuts,
            "vad_threshold_db": args.vad_threshold_db,
            "min_silence_ms": args.min_silence_ms,
            "max_gap_ms": args.max_gap_ms,
            "edge_ms": args.edge_ms,
        },
        "segments": [
            {
                "index": meta["index"],
                "start_sample": meta["start_sample"],
                "end_sample": meta["end_sample"],
                "forced": meta["forced"],
                "overlap_seconds": meta["overlap_seconds"],
            }
            for meta in item["segments"]
        ],
    })


def make_fingerprints(args, item) -> dict:
    return {
        "version": FINGERPRINT_VERSION,
        "plan_sha256": plan_fingerprint(args, item),
        "transcription_sha256": transcription_fingerprint(args),
    }


def strict_json(value):
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, np.generic):
        return strict_json(value.item())
    if isinstance(value, np.ndarray):
        return f"<ndarray shape={list(value.shape)} dtype={value.dtype}>"
    if isinstance(value, Path):
        return display_path(value)
    if isinstance(value, dict):
        return {str(k): strict_json(v) for k, v in value.items() if not str(k).startswith("_")}
    if isinstance(value, (list, tuple)):
        return [strict_json(v) for v in value]
    if isinstance(value, str):
        # Notamment les messages d'erreur des replis : ne jamais persister un
        # chemin home absolu dans un artefact JSON.
        return display_path(value)
    return value


@contextmanager
def fp16_default():
    import torch
    previous = torch.get_default_dtype()
    torch.set_default_dtype(torch.float16)
    try:
        yield
    finally:
        torch.set_default_dtype(previous)


class ProcessorValidator:
    def __init__(self, model_dir: Path):
        from transformers import AutoProcessor
        self.proc = AutoProcessor.from_pretrained(str(asset_path(model_dir)))

    def measure(self, wav: np.ndarray, shift_ms: int = 0):
        if shift_ms:
            wav = np.concatenate([
                np.zeros(int(round(16000 * shift_ms / 1000)), dtype=np.float32), wav
            ])
        with fp16_default():
            encoded = self.proc(wav, return_tensors="pt")
        t_proc = int(encoded["input_features"].shape[-1])
        prompt_tokens = len(encoded["input_ids"][0])
        slots = (t_proc + 7) // 8
        return {
            "shift_ms": int(shift_ms),
            "t_proc": t_proc,
            "prompt_tokens": int(prompt_tokens),
            "generation_slots": int(slots),
        }

    def validate(self, wav, segments, t_mel, ctx, max_new, shift_ms):
        for meta in segments:
            sample = wav[meta["start_sample"]:meta["end_sample"]]
            records = []
            for shift in (0, shift_ms) if shift_ms > 0 else (0,):
                record = self.measure(sample, shift)
                bound = min(record["generation_slots"], record["prompt_tokens"] + max_new)
                record["generation_bound"] = int(bound)
                record["t_mel_ok"] = bool(record["t_proc"] <= t_mel)
                record["ctx_ok"] = bool(bound <= ctx)
                record["valid"] = bool(record["t_mel_ok"] and record["ctx_ok"])
                records.append(record)
            meta["validation"] = records
            if not all(record["valid"] for record in records):
                raise SegmentValidationError(
                    f"segment {meta['index']} invalide: {json.dumps(records, ensure_ascii=False)}"
                )


def public_result(result, timing=None):
    timing = dict(result["timing"] if timing is None else timing)
    return {
        "generated_ids": result["generated_ids"],
        "text": result["text"],
        "timing": timing,
        "detection": result.get("detection"),
        "initial_detection": result.get("initial_detection"),
        "attempts": timing.get("attempts", []),
    }


def quality_metrics(item, merged, manifest_parent):
    """Calcule les métriques avec la vérité du clip courant, jamais du voisin."""
    reference = item["clip"].get("transcript") or ""
    if reference.strip():
        truth = rate_metrics(normalize_text(reference), normalize_text(merged))
    else:
        # Une vérité absente n'est pas une correspondance parfaite, surtout si
        # la transcription est elle aussi vide.
        truth = {"wer": None, "cer": None, "exact_match": None}
    hf_path = manifest_parent / "hf-mps" / item["name"] / "hf_text.txt"
    hf = None
    if hf_path.exists():
        hf = rate_metrics(
            normalize_text(hf_path.read_text(encoding="utf-8")), normalize_text(merged)
        )
    return truth, hf


def write_result(directory: Path, result, fingerprint=None):
    directory.mkdir(parents=True, exist_ok=True)
    fingerprint_path = directory / "fingerprint.json"
    # Si une écriture est interrompue, l'absence d'empreinte interdit toute
    # réutilisation silencieuse d'un artefact potentiellement partiel. On la
    # retire aussi lorsqu'un appel historique ne fournit pas de nouvelle empreinte.
    fingerprint_path.unlink(missing_ok=True)
    (directory / "text.txt").write_text(result["text"], encoding="utf-8")
    (directory / "generated_ids.json").write_text(json.dumps(result["generated_ids"]), encoding="utf-8")
    (directory / "timing.json").write_text(
        json.dumps(strict_json(result["timing"]), ensure_ascii=False, indent=2, allow_nan=False),
        encoding="utf-8",
    )
    detection = {
        "initial": result.get("initial_detection"),
        "selected": result.get("detection"),
        "attempts": result.get("attempts", []),
    }
    (directory / "detection.json").write_text(
        json.dumps(strict_json(detection), ensure_ascii=False, indent=2, allow_nan=False),
        encoding="utf-8",
    )
    if fingerprint is not None:
        fingerprint_path.write_text(
            json.dumps(strict_json(fingerprint), ensure_ascii=False, indent=2, allow_nan=False),
            encoding="utf-8",
        )


def read_result(directory: Path):
    """Relit un artefact sans inventer les métadonnées absentes.

    Les anciens artefacts peuvent ne pas avoir de `detection.json` : dans ce
    cas, les résumés d'essais du timing sont conservés et les détections
    restent explicitement `None`.
    """
    timing = json.loads((directory / "timing.json").read_text(encoding="utf-8"))
    detection_path = directory / "detection.json"
    detection_doc = {}
    if detection_path.exists():
        detection_doc = json.loads(detection_path.read_text(encoding="utf-8"))
    attempts = detection_doc.get("attempts")
    if attempts is None:
        attempts = timing.get("attempts", [])
    return {
        "text": (directory / "text.txt").read_text(encoding="utf-8"),
        "generated_ids": json.loads((directory / "generated_ids.json").read_text(encoding="utf-8")),
        "timing": timing,
        "detection": detection_doc.get("selected"),
        "initial_detection": detection_doc.get("initial"),
        "attempts": attempts,
    }


def read_reusable_result(directory: Path, expected_fingerprint):
    """Retourne un résultat seulement si son empreinte correspond exactement.

    Les artefacts historiques sans `fingerprint.json`, ou dont le plan/les
    paramètres ont changé, sont volontairement retranscrits.
    """
    required = ("text.txt", "timing.json", "generated_ids.json", "fingerprint.json")
    if not all((directory / filename).exists() for filename in required):
        return None
    try:
        actual = json.loads((directory / "fingerprint.json").read_text(encoding="utf-8"))
        if actual != expected_fingerprint:
            return None
        return read_result(directory)
    except (OSError, ValueError, KeyError, TypeError):
        return None


class DirectTranscriber:
    def __init__(self, args):
        self.args = args
        self.pipeline = None
        self.assets_sha256 = None
        self.runtime_sha256 = None

    async def start(self):
        args = self.args
        assets_before = _identity_call(lambda: local_assets_fingerprint(args))
        runtime_before = _identity_call(runtime_fingerprint)
        from runtime.ane_pipeline import AnePipeline, PipelineConfig
        config = PipelineConfig(
            model_dir=asset_path(args.model_dir),
            chunks=[asset_path(path) for path in args.chunks],
            encoder=asset_path(args.encoder),
            lm_head=asset_path(args.lm_head),
            t_mel=args.t_mel,
            ctx=args.ctx,
            prefill_qlen=args.prefill_qlen,
            compute_unit=args.compute_unit,
            lm_device=args.lm_device,
            max_new=args.max_new,
        )
        self.pipeline = AnePipeline(config)
        await self.pipeline.load(load_encoder=True)
        assets_after = _identity_call(lambda: local_assets_fingerprint(args))
        runtime_after = _identity_call(runtime_fingerprint)
        if assets_before != assets_after or runtime_before != runtime_after:
            raise RuntimeError("assets ou sources modifiés pendant le chargement direct")
        self.assets_sha256 = assets_after
        self.runtime_sha256 = runtime_after

    def transcription_fingerprint_for(self, args):
        return transcription_fingerprint(
            args, assets_sha256=self.assets_sha256, runtime_sha256=self.runtime_sha256
        )

    async def transcribe(self, wav, sr, meta):
        args = self.args
        started = time.perf_counter()
        result = await self.pipeline.transcribe(
            wav,
            sr=sr,
            spec_draft=args.spec_draft,
            max_new=args.max_new,
            fallback=args.fallback,
            shift_ms=args.fallback_shift_ms,
            temperatures=args.fallback_temperatures,
            seed=args.seed,
            vad_threshold_db=args.vad_threshold_db,
            min_rms_db=args.min_rms_db,
            min_text_margin=args.min_text_margin,
            min_text_logprob=args.min_text_logprob,
            suppress_non_speech=not args.no_suppress_non_speech,
        )
        wall = time.perf_counter() - started
        timing = dict(result["timing"])
        timing["segment_wall_seconds"] = wall
        return public_result(result, timing)

    async def stats(self):
        return {
            "load_seconds": self.pipeline.load_seconds,
            "profile_totals": dict(self.pipeline.profile_totals),
            "request_count": self.pipeline.request_count,
        }


class WorkerTranscriber:
    def __init__(self, args):
        self.args = args
        self.health = None
        self.assets_sha256 = None
        self.runtime_sha256 = None

    async def start(self):
        from runtime.ane_worker_protocol import request
        self.health = request(self.args.worker_socket, {"op": "health"}, timeout=self.args.timeout)
        config = self.health.get("config", {})
        expected = {
            "t_mel": self.args.t_mel,
            "ctx": self.args.ctx,
            "prefill_qlen": self.args.prefill_qlen,
            "compute_unit": self.args.compute_unit,
            "lm_device": self.args.lm_device,
        }
        for key, value in expected.items():
            if config.get(key) != value:
                raise ValueError(f"worker config {key}={config.get(key)!r}, attendu {value!r}")
        # Le worker rapporte les empreintes calculées au moment de son chargement.
        # Ainsi un remplacement d'asset ou un worker lancé depuis un autre cwd
        # ne peut pas être confondu avec les poids demandés par le client.
        requested_assets = _identity_call(lambda: local_assets_fingerprint(self.args))
        requested_runtime = _identity_call(runtime_fingerprint)
        if config.get("assets_sha256") != requested_assets:
            raise ValueError("worker assets_sha256 différent : redémarrer le worker avec les assets demandés")
        if config.get("runtime_sha256") != requested_runtime:
            raise ValueError("worker runtime_sha256 différent : redémarrer le worker avec ce code et ce venv")
        self.assets_sha256 = config["assets_sha256"]
        self.runtime_sha256 = config["runtime_sha256"]

    def transcription_fingerprint_for(self, args):
        return transcription_fingerprint(
            args, assets_sha256=self.assets_sha256, runtime_sha256=self.runtime_sha256
        )

    async def transcribe(self, wav, sr, meta):
        from runtime.ane_worker_protocol import request
        args = self.args
        payload = {
            "op": "transcribe",
            "wav": str(meta["path"].resolve()),
            "spec_draft": args.spec_draft,
            "max_new": args.max_new,
            "fallback": args.fallback,
            "shift_ms": args.fallback_shift_ms,
            "temperatures": list(args.fallback_temperatures),
            "seed": args.seed,
            "vad_threshold_db": args.vad_threshold_db,
            "min_rms_db": args.min_rms_db,
            "min_text_margin": args.min_text_margin,
            "min_text_logprob": args.min_text_logprob,
            "suppress_non_speech": not args.no_suppress_non_speech,
        }
        started = time.perf_counter()
        result = request(args.worker_socket, payload, timeout=args.timeout)
        wall = time.perf_counter() - started
        timing = dict(result["timing"])
        timing["segment_wall_seconds"] = wall
        timing["worker_load_seconds"] = result["worker"]["load_seconds"]
        timing["worker_startup_seconds"] = result["worker"]["startup_seconds"]
        return public_result(result, timing)

    async def stats(self):
        from runtime.ane_worker_protocol import request
        stats = request(self.args.worker_socket, {"op": "stats"}, timeout=self.args.timeout)
        return {
            "load_seconds": stats["worker"]["load_seconds"],
            "startup_seconds": stats["worker"]["startup_seconds"],
            "profile_totals": stats["profile_totals"],
            "request_count": stats["worker"]["request_count"],
        }


def prepare_clip(args, name, clip, validator, derived_clips):
    wav_path = args.manifest.parent / clip["wav"]
    wav, sr, raw = read_pcm16_wav(wav_path, expected_sr=16000)
    started = time.perf_counter()
    segments, metrics = plan_vad_segments(
        wav,
        sr,
        target_seconds=args.target_seconds,
        max_seconds=args.max_segment_seconds,
        min_seconds=args.min_segment_seconds,
        overlap_seconds=args.overlap_seconds,
        allow_forced=args.allow_forced_cuts,
        threshold_db=args.vad_threshold_db,
        min_silence_ms=args.min_silence_ms,
        max_gap_ms=args.max_gap_ms,
        edge_ms=args.edge_ms,
    )
    validator.validate(wav, segments, args.t_mel, args.ctx, args.max_new, args.fallback_shift_ms)
    clip_dir = args.segments_dir / name
    for meta in segments:
        filename = f"seg{meta['index']:03d}.wav"
        meta["file"] = filename
        meta["path"] = clip_dir / filename
        write_pcm16_segment(meta["path"], raw, sr, meta["start_sample"], meta["end_sample"])
        derived_clips[f"{name}/seg{meta['index']:03d}"] = {
            "name": f"{name}/seg{meta['index']:03d}",
            "kind": "segment",
            "parent": name,
            "segment_index": meta["index"],
            "start_seconds": meta["start_seconds"],
            "end_seconds": meta["end_seconds"],
            "duration_seconds": meta["duration_seconds"],
            "wav": f"{name}/{filename}",
            "source_wav": clip["wav"],
            "license": clip.get("license", args.manifest_data.get("license")),
        }
    public_segments = [
        {key: value for key, value in meta.items() if key not in ("path", "wav")}
        for meta in segments
    ]
    doc = {
        "clip": name,
        "source_wav": clip["wav"],
        "sample_rate": sr,
        "duration_seconds": len(wav) / sr,
        "planning_seconds": time.perf_counter() - started,
        "method": "silences avec hystérésis ; coupes sans recouvrement sauf mode forcé",
        "target_seconds": args.target_seconds,
        "max_segment_seconds": args.max_segment_seconds,
        "min_segment_seconds": args.min_segment_seconds,
        "overlap_seconds": args.overlap_seconds,
        "allow_forced_cuts": args.allow_forced_cuts,
        "t_mel": args.t_mel,
        "ctx": args.ctx,
        "metrics": metrics,
        "segments": public_segments,
    }
    clip_dir.mkdir(parents=True, exist_ok=True)
    (clip_dir / "segments.json").write_text(
        json.dumps(strict_json(doc), ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8"
    )
    print(
        f"PLAN {name}: {len(segments)} tranches, "
        + ", ".join(f"{m['duration_seconds']:.2f}s" for m in segments)
        + f" (validation {time.perf_counter() - started:.2f}s)",
        flush=True,
    )
    item = {
        "name": name,
        "clip": clip,
        "wav": wav,
        "sr": sr,
        "segments": segments,
        "doc": doc,
        "source_sha256": hashlib.sha256(raw).hexdigest(),
    }
    item["fingerprint"] = make_fingerprints(args, item)
    return item


async def run(args):
    started = time.perf_counter()
    args.manifest_data = json.loads(args.manifest.read_text(encoding="utf-8"))
    selected = [
        (name, clip) for name, clip in args.manifest_data["clips"].items()
        if clip.get("kind") == "long_concatenated" and (args.names is None or name in args.names)
    ]
    if not selected:
        raise ValueError("aucun clip long_concatenated sélectionné")
    args.segments_dir.mkdir(parents=True, exist_ok=True)
    validator = ProcessorValidator(args.model_dir)
    derived_path = args.segments_dir / "manifest.json"
    existing_derived = {}
    if derived_path.exists():
        try:
            existing_derived = json.loads(derived_path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as error:
            raise ValueError(f"manifeste dérivé illisible: {display_path(derived_path)}") from error
        if not isinstance(existing_derived, dict) or not isinstance(existing_derived.get("clips", {}), dict):
            raise ValueError(f"manifeste dérivé invalide: {display_path(derived_path)}")
    # Conserver les entrées des clips non sélectionnés. Chaque clip re-planifié
    # utilise un dict temporaire : en cas d'échec, son ancien manifeste reste intact.
    derived_clips = dict(existing_derived.get("clips", {}))
    prepared = []
    errors = []
    completed = []
    for name, clip in selected:
        clip_derived = {}
        try:
            item = prepare_clip(args, name, clip, validator, clip_derived)
        except (NoSilenceCutError, SegmentValidationError, ValueError, OSError) as error:
            errors.append(f"{name}: {error}")
            print(f"ERREUR PLAN {name}: {error}", flush=True)
            continue
        prefix = f"{name}/seg"
        derived_clips = {
            key: value for key, value in derived_clips.items() if not key.startswith(prefix)
        }
        derived_clips.update(clip_derived)
        prepared.append(item)
    derived = {
        "sample_rate": 16000,
        "source_manifest": display_path(args.manifest),
        "method": "VAD silences avec hystérésis",
        "clips": derived_clips,
    }
    derived_path.write_text(
        json.dumps(strict_json(derived), ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8"
    )
    if args.prepare_only:
        return 1 if errors else 0
    if not prepared:
        return 1 if errors else 0

    transcriber = WorkerTranscriber(args) if args.worker_socket else DirectTranscriber(args)
    # La planification est déjà comptée dans chaque clip_wall_seconds. Ne la
    # compter une seconde fois dans startup_seconds : ce scope ne contient que
    # le chargement initial du transcriber (ou le health check du worker).
    startup_started = time.perf_counter()
    await transcriber.start()
    startup_seconds = time.perf_counter() - startup_started
    # En mode worker, l'empreinte doit décrire ce que le worker a réellement
    # chargé, pas l'état du disque au moment de la requête.
    for item in prepared:
        item["fingerprint"]["transcription_sha256"] = transcriber.transcription_fingerprint_for(args)
    for item in prepared:
        name = item["name"]
        clip_started = time.perf_counter()
        final_dir = args.output_dir / args.config_name / name
        texts, results = [], []
        try:
            for meta in item["segments"]:
                raw_dir = final_dir / f"seg{meta['index']:03d}"
                result = (
                    read_reusable_result(raw_dir, item["fingerprint"])
                    if args.skip_existing else None
                )
                if result is not None:
                    print(f"REUSE {name}/seg{meta['index']:03d} (empreinte identique)", flush=True)
                else:
                    sample = item["wav"][meta["start_sample"]:meta["end_sample"]]
                    result = await transcriber.transcribe(sample, item["sr"], meta)
                    write_result(raw_dir, result, item["fingerprint"])
                results.append(result)
                texts.append(result["text"])
            fusion_started = time.perf_counter()
            merged, seams, fusion_warnings = merge_vad_texts(texts, item["segments"])
            fusion_seconds = time.perf_counter() - fusion_started
            transcription_warnings = []
            for index, result in enumerate(results):
                timing = result["timing"]
                if (not result["text"].strip() and timing.get("vad", {}).get("speech")
                        and timing.get("fallback_gate") == "fallback_exhausted"):
                    transcription_warnings.append(
                        f"segment {index}: transcription vide après fallback épuisé"
                    )
            # Une alerte de transcription ne doit pas transformer un clip
            # mono-segment sans couture en « fusion non fiable ».
            fusion_reliable = not fusion_warnings and all(
                seam.get("reliable", False) for seam in seams
            )
            truth, hf = quality_metrics(item, merged, args.manifest.parent)
            stats = await transcriber.stats()
            segment_timings = [result["timing"] for result in results]
            def sum_field(key):
                return sum(float(t.get(key, 0.0) or 0.0) for t in segment_timings)
            def sum_all_field(key):
                return sum(float(t.get("all_attempts_timing", {}).get(key, 0.0) or 0.0) for t in segment_timings)
            total_hot = sum_field("total_seconds")
            total_decode = sum_field("decode_seconds")
            generated = sum(int(t.get("generated_tokens", 0) or 0) for t in segment_timings)
            clip_wall_seconds = (time.perf_counter() - clip_started) + item["doc"]["planning_seconds"]
            timing_agg = {
                "config": args.config_name,
                "clip": name,
                "kind": "long_concatenated",
                "segmented": True,
                "segmentation": "vad_silence",
                "n_segments": len(results),
                "audio_seconds": item["doc"]["duration_seconds"],
                "target_seconds": args.target_seconds,
                "max_segment_seconds": args.max_segment_seconds,
                "min_segment_seconds": args.min_segment_seconds,
                "encoder": display_path(args.encoder),
                "t_mel": args.t_mel,
                "ctx": args.ctx,
                "spec_draft": args.spec_draft,
                "prefill_qlen": args.prefill_qlen,
                "total_seconds": total_hot,
                "transcription_hot_seconds": total_hot,
                "sum_segment_wall_seconds": sum_field("segment_wall_seconds"),
                "clip_wall_seconds": clip_wall_seconds,
                "wall_seconds": clip_wall_seconds,
                "planning_seconds": item["doc"]["planning_seconds"],
                "startup_seconds": startup_seconds,
                "asset_load_seconds": stats.get("load_seconds"),
                "worker_startup_seconds": stats.get("startup_seconds"),
                "processor_seconds": sum_field("processor_seconds"),
                "encoder_seconds": sum_field("encoder_seconds"),
                "prefill_seconds": sum_field("prefill_seconds"),
                "decode_seconds": total_decode,
                "chain_seconds": sum_field("chain_seconds"),
                "lm_head_seconds": sum_field("lm_head_seconds"),
                "all_attempts_processor_seconds": sum_all_field("processor_seconds"),
                "all_attempts_encoder_seconds": sum_all_field("encoder_seconds"),
                "all_attempts_prefill_seconds": sum_all_field("prefill_seconds"),
                "all_attempts_decode_seconds": sum_all_field("decode_seconds"),
                "all_attempts_chain_seconds": sum_all_field("chain_seconds"),
                "all_attempts_lm_head_seconds": sum_all_field("lm_head_seconds"),
                "generated_tokens": generated,
                "passes": sum(int(t.get("passes", 0) or 0) for t in segment_timings),
                "decode_tokens_per_second": generated / total_decode if total_decode > 0 else None,
                "profile_totals_cumulative": stats.get("profile_totals"),
                "fusion_seconds": fusion_seconds,
                "fusion_reliable": fusion_reliable,
                "fusion_warnings": fusion_warnings,
                "transcription_warnings": transcription_warnings,
                "fusion_seams": seams,
                "plan_sha256": item["fingerprint"]["plan_sha256"],
                "transcription_sha256": item["fingerprint"]["transcription_sha256"],
                "wer_truth": truth["wer"],
                "cer_truth": truth["cer"],
                "exact_truth": truth["exact_match"],
                "wer_vs_hf": hf["wer"] if hf else None,
                "cer_vs_hf": hf["cer"] if hf else None,
                "exact_vs_hf": hf["exact_match"] if hf else None,
                "returncode": 0,
                "timed_out": False,
            }
            final_dir.mkdir(parents=True, exist_ok=True)
            (final_dir / "text.txt").write_text(merged, encoding="utf-8")
            (final_dir / "timing.json").write_text(
                json.dumps(strict_json(timing_agg), ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8"
            )
            segments_doc = {
                "clip": name,
                "config": args.config_name,
                "source_wav": item["clip"]["wav"],
                "plan": item["doc"],
                "segments": [
                    {
                        **{k: v for k, v in meta.items() if k not in ("path", "wav")},
                        "text_words": len(result["text"].split()),
                        "total_seconds": result["timing"].get("total_seconds"),
                        "segment_wall_seconds": result["timing"].get("segment_wall_seconds"),
                        "fallback_gate": result["timing"].get("fallback_gate"),
                    }
                    for meta, result in zip(item["segments"], results)
                ],
                "fusion": {
                    "method": "concaténation sans recouvrement sur silence ; recouvrement textuel avec garde-fou si forcé",
                    "seams": seams,
                    "warnings": fusion_warnings,
                    "reliable": fusion_reliable,
                },
                "transcription_warnings": transcription_warnings,
                "merged_words": len(merged.split()),
            }
            (final_dir / "segments.json").write_text(
                json.dumps(strict_json(segments_doc), ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8"
            )
            completed.append(name)
            if not fusion_reliable:
                state = "FUSION NON FIABLE"
            elif transcription_warnings:
                state = "TRANSCRIPTION À REVOIR"
            else:
                state = "OK"
            print(f"{state} {name}: {len(results)} tranches, wall {timing_agg['wall_seconds']:.2f}s, "
                  f"WER vérité {truth['wer']}", flush=True)
            if fusion_warnings:
                print(f"  /!\\ {len(fusion_warnings)} avertissement(s) de fusion ; WER non interprétable sans revue", flush=True)
            if transcription_warnings:
                print(f"  /!\\ {len(transcription_warnings)} avertissement(s) de transcription ; interpréter le WER avec prudence", flush=True)
            print(f"  texte: {merged[:180]}", flush=True)
        except Exception as error:
            errors.append(f"{name}: {error}")
            print(f"ERREUR TRANSCRIPTION {name}: {error}", flush=True)
    runner_wall = time.perf_counter() - started
    # Ne jamais patcher les walls d'un artefact ancien ou d'un clip ayant échoué
    # pendant cette exécution : seuls les clips terminés ici sont éligibles.
    for name in completed:
        timing_path = args.output_dir / args.config_name / name / "timing.json"
        if not timing_path.exists():
            continue
        timing = json.loads(timing_path.read_text(encoding="utf-8"))
        timing["runner_wall_seconds"] = runner_wall
        timing["startup_seconds"] = startup_seconds
        timing["wall_semantics"] = (
            "total_seconds=somme des temps chauds de transcription, tous essais de fallback inclus ; "
            "startup_seconds=démarrage du transcriber uniquement (chargement direct ou health check worker), "
            "hors planification ; "
            "clip_wall_seconds/wall_seconds=préparation du clip (plan, validation, WAV)+transcription+fusion+"
            "métriques, hors startup et écritures finales ; "
            "runner_wall_seconds=depuis l'entrée dans run : imports de module initiaux exclus, "
            "imports paresseux, planification et écritures inclus ; "
            "wall shell externe=processus Python complet, tous imports inclus"
        )
        timing_path.write_text(
            json.dumps(strict_json(timing), ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8"
        )
    print(f"Terminé en {runner_wall:.2f}s ; {len(errors)} erreur(s)", flush=True)
    return 1 if errors else 0


def main():
    parser = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--manifest", type=Path, default=validation_dir() / "manifest.json")
    parser.add_argument("--output-dir", type=Path, default=validation_dir() / "vad-ane")
    parser.add_argument("--segments-dir", type=Path, default=None)
    parser.add_argument("--config-name", default="pal4")
    parser.add_argument("--names", nargs="*", default=None)
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--encoder", type=Path, default=Path("assets/ane/encoder1600/encoder.aimodel"))
    parser.add_argument("--chunks", type=Path, nargs="+", default=[
        Path("assets/ane/pal4/chunk0/decoder.aimodel"), Path("assets/ane/pal4/chunk1/decoder.aimodel")
    ])
    parser.add_argument("--lm-head", type=Path, default=Path("assets/ane/lmhead/lmhead.aimodel"))
    parser.add_argument("--t-mel", type=int, default=1600)
    parser.add_argument("--ctx", type=int, default=512)
    parser.add_argument("--prefill-qlen", type=int, default=8, choices=(8, 16, 64))
    parser.add_argument("--compute-unit", default="neural-engine", choices=("neural-engine", "gpu", "cpu"))
    parser.add_argument("--lm-device", default="ane", choices=("ane", "gpu", "cpu"))
    parser.add_argument("--max-new", type=int, default=1024)
    parser.add_argument("--spec-draft", type=int, default=32)
    parser.add_argument("--target-seconds", type=float, default=8.5)
    parser.add_argument("--max-segment-seconds", type=float, default=10.5)
    parser.add_argument("--min-segment-seconds", type=float, default=3.0)
    parser.add_argument("--overlap-seconds", type=float, default=0.5)
    parser.add_argument("--allow-forced-cuts", action="store_true")
    parser.add_argument("--min-silence-ms", type=int, default=250)
    parser.add_argument("--max-gap-ms", type=int, default=80)
    parser.add_argument("--edge-ms", type=int, default=40)
    parser.add_argument("--vad-threshold-db", type=float, default=DEFAULT_VAD_THRESHOLD_DB)
    parser.add_argument("--fallback", choices=("none", "auto", "shift", "sample"), default="auto")
    parser.add_argument("--fallback-shift-ms", type=int, default=120)
    parser.add_argument("--fallback-temperatures", type=str, default="0.2,0.4")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--min-rms-db", type=float, default=DEFAULT_MIN_RMS_DB)
    parser.add_argument("--min-text-margin", type=float, default=DEFAULT_MIN_TEXT_MARGIN)
    parser.add_argument("--min-text-logprob", type=float, default=DEFAULT_MIN_TEXT_LOGPROB)
    parser.add_argument("--no-suppress-non-speech", action="store_true")
    parser.add_argument("--worker-socket", type=Path, default=None)
    parser.add_argument("--timeout", type=float, default=900.0)
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    args.segments_dir = args.segments_dir or args.manifest.parent / "vad-segments"
    args.fallback_temperatures = tuple(float(x) for x in args.fallback_temperatures.split(",") if x.strip())
    if not args.fallback_temperatures or any(x <= 0 for x in args.fallback_temperatures):
        parser.error("températures invalides")
    return asyncio.run(run(args))


if __name__ == "__main__":
    sys.exit(main())
