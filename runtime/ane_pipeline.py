"""Session Voxtral ANE réutilisable : assets chargés une fois, états neufs par requis.

Ce module contient la chaîne de `transcribe_ane.py` sous une forme importable pour le
worker chaud. Les programmes AIModel, la table d'embedding et les fonctions sont réutilisés ;
les states KV, les masques et les wrappers NDArray d'entrée sont recréés à chaque essai.
"""
from __future__ import annotations

import importlib
import time
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from coreai.runtime import AIModel, ComputeUnitKind, NDArray, SpecializationOptions
from coreai_models.primitives.ios.cache import causal_mask as ios_causal_mask

from runtime.ane_defaults import (
    DEFAULT_MIN_RMS_DB,
    DEFAULT_MIN_TEXT_LOGPROB,
    DEFAULT_MIN_TEXT_MARGIN,
    DEFAULT_VAD_THRESHOLD_DB,
)
from runtime.degeneracy import WAIT_TOKENS, detect_degeneracy, energy_vad

# Le paquet « export » s'importe via importlib (pas de syntaxe import dédiée).
ex_dec = importlib.import_module("export.export_voxtral_decoder")
ex_enc = importlib.import_module("export.export_voxtral_encoder")

EOS = 2
SILENCE_MEL = -0.625


@contextmanager
def _fp16_default():
    """Conserve la numérique historique sans fuite de dtype global."""
    previous = torch.get_default_dtype()
    torch.set_default_dtype(torch.float16)
    try:
        yield
    finally:
        torch.set_default_dtype(previous)


class AudioTooLongError(ValueError):
    pass


@dataclass
class PipelineConfig:
    model_dir: Path
    chunks: list[Path]
    encoder: Path | None = None
    lm_head: Path | None = None
    t_mel: int = 1600
    ctx: int = 512
    prefill_qlen: int = 8
    compute_unit: str = "neural-engine"
    lm_device: str = "ane"
    max_new: int = 256


class Chunk:
    """Fonctions d'un chunk ; les états KV sont créés par `new_state`."""

    def __init__(self, ai, ctx, qlen, prefill_qlen):
        self.ctx = ctx
        self.qlen = qlen
        self.fns = {qlen: ai.load_function(f"extend_{ctx}_{qlen}")}
        if prefill_qlen != qlen:
            name = f"extend_{ctx}_{prefill_qlen}"
            if name not in ai.function_names:
                raise ValueError(
                    f"{name} absent de l'asset ; ré-exporte avec --query-lens {qlen},{prefill_qlen}"
                )
            self.fns[prefill_qlen] = ai.load_function(name)
        self.desc = self.fns[qlen].desc
        for fn in self.fns.values():
            other = fn.desc
            if tuple(other.state_names) != tuple(self.desc.state_names):
                raise ValueError("Les rungs n'ont pas les mêmes states KV")
            for name in self.desc.state_names:
                left = self.desc.state_descriptor(name)
                right = other.state_descriptor(name)
                if tuple(left.shape) != tuple(right.shape) or str(left.dtype) != str(right.dtype):
                    raise ValueError(f"Descripteurs KV incompatibles entre rungs pour {name}")

    def new_state(self):
        return {
            name: NDArray.from_descriptor(self.desc.state_descriptor(name))
            for name in self.desc.state_names
        }

    async def run(self, h, pos, step, mask, table, qlen, state):
        out = await self.fns[qlen](
            inputs={
                "transformer_input": h,
                "position_ids": NDArray(pos),
                "in_step": NDArray(step),
                "causal_mask": NDArray(mask),
                "embedding_table": table,
            },
            state=state,
        )
        return out["out_hidden"] if "out_hidden" in out else out["out_logits"]


def _argmax_row(row: np.ndarray) -> int:
    values = np.asarray(row, dtype=np.float32)
    if not np.all(np.isfinite(values)):
        raise ValueError("logits non finis")
    return int(values.argmax())


def _sample_from_logits(row: np.ndarray, temperature: float, rng: np.random.Generator) -> int:
    """Échantillonne un token sur les logits déjà produits par le lm_head."""
    values = np.asarray(row, dtype=np.float32)
    if not np.all(np.isfinite(values)):
        raise ValueError("logits non finis")
    if temperature <= 0:
        return int(values.argmax())
    scaled = (values - float(values.max())) / float(temperature)
    weights = np.exp(scaled).astype(np.float32)
    probs = weights / max(float(weights.sum()), 1e-12)
    cumulative = np.cumsum(probs, dtype=np.float64)
    index = int(np.searchsorted(cumulative, float(rng.random()), side="right"))
    return min(index, len(values) - 1)


def _prediction_confidence(row: np.ndarray, token: int) -> tuple[float, float] | None:
    """Marge top1-top2 et log-probabilité, seulement pour les tokens de texte."""
    if token in WAIT_TOKENS or token == EOS:
        return None
    values = np.asarray(row, dtype=np.float32)
    if not np.all(np.isfinite(values)):
        return None
    top = np.partition(values, -2)[-2:]
    margin = float(top[1] - top[0])
    shifted = values - float(values.max())
    logprob = float(values[token] - values.max() - np.log(np.exp(shifted).sum()))
    if not np.isfinite(margin) or not np.isfinite(logprob):
        return None
    return margin, logprob


def _ceil_div(value: int, divisor: int) -> int:
    return -(-int(value) // int(divisor))


def _prefix_embeds(embeds: np.ndarray, slots: int, t_tok_max: int) -> np.ndarray:
    """Décale les features audio de `slots` positions, avec des slots nuls en tête."""
    if slots <= 0:
        return embeds
    result = np.zeros((1, t_tok_max, embeds.shape[2]), dtype=np.float32)
    source = embeds[0, :max(0, t_tok_max - slots)]
    result[0, slots:slots + len(source)] = source
    return result


class AnePipeline:
    def __init__(self, config: PipelineConfig):
        self.cfg = config
        self.loaded = False
        self.load_seconds = 0.0
        self.request_count = 0
        self.profile_totals = {
            "processor_seconds": 0.0,
            "encoder_seconds": 0.0,
            "prefill_seconds": 0.0,
            "decode_seconds": 0.0,
            "chain_seconds": 0.0,
            "lm_head_seconds": 0.0,
            "total_seconds": 0.0,
        }

    async def load(self, load_encoder: bool = True) -> None:
        if self.loaded:
            return
        with _fp16_default():
            await self._load(load_encoder)

    async def _load(self, load_encoder: bool = True) -> None:
        cfg = self.cfg
        from transformers import AutoProcessor
        from mistral_common.tokens.tokenizers.mistral import MistralTokenizer

        self.proc = AutoProcessor.from_pretrained(str(cfg.model_dir))
        self.tokenizer = MistralTokenizer.from_file(str(cfg.model_dir / "tekken.json"))
        self.audio_cfg, _ = ex_enc.build_encoder_config(cfg.model_dir)
        unit = {
            "neural-engine": ComputeUnitKind.neural_engine(),
            "gpu": ComputeUnitKind.gpu(),
            "cpu": ComputeUnitKind.cpu(),
        }[cfg.compute_unit]
        self.opts = SpecializationOptions.from_preferred_compute_unit_kind(unit)

        started = time.perf_counter()
        self.enc_fn = None
        if load_encoder:
            if cfg.encoder is None:
                raise ValueError("encodeur requis pour ce pipeline")
            self.enc_ai = await AIModel.load(cfg.encoder, specialization_options=self.opts)
            self.enc_fn = self.enc_ai.load_function("encode")

        self.chunks = []
        self.table = None
        self.gather_fns = {}
        required_qlens = {8, cfg.prefill_qlen}
        for index, path in enumerate(cfg.chunks):
            ai = await AIModel.load(path, specialization_options=self.opts)
            if index == 0:
                self.table = (await ai.load_function("load_embeddings")(inputs={}, state={}))["embedding_table"]
                for qlen in sorted(required_qlens):
                    name = f"gather_embeddings_{qlen}"
                    if name not in ai.function_names:
                        raise ValueError(
                            f"{name} absent du premier chunk ; ré-exporte avec "
                            f"--gather-query-lens 8,{cfg.prefill_qlen}"
                        )
                    self.gather_fns[qlen] = ai.load_function(name)
            self.chunks.append(Chunk(ai, cfg.ctx, 8, cfg.prefill_qlen))

        self.lm_fn = None
        self.lm_W_T = None
        self.lm_torch_device = None
        if cfg.lm_device == "ane":
            if cfg.lm_head is None:
                raise ValueError("lm_head ANE requis avec --lm-device ane")
            self.lm_ai = await AIModel.load(cfg.lm_head, specialization_options=self.opts)
            self.lm_fn = self.lm_ai.load_function("lm_head")
        else:
            from safetensors import safe_open

            self.lm_torch_device = torch.device("mps" if cfg.lm_device == "gpu" else "cpu")
            with safe_open(str(cfg.model_dir / "model.safetensors"), framework="pt", device="cpu") as handle:
                weights = handle.get_tensor("language_model.model.embed_tokens.weight")
            weights = weights.to(
                torch.float16 if cfg.lm_device == "gpu" else torch.float32
            ).to(self.lm_torch_device)
            self.lm_W_T = weights.t().contiguous()
        self.load_seconds = time.perf_counter() - started
        self.loaded = True
        print(f"assets chargés en {self.load_seconds:.2f}s", flush=True)

    def _encoder_inputs(self, mel: np.ndarray, t_proc: int):
        cfg = self.cfg
        if t_proc > cfg.t_mel:
            raise AudioTooLongError(f"mel {t_proc} > T_mel {cfg.t_mel} : audio trop long pour cet asset")
        t_enc = cfg.t_mel // 2
        inputs = ex_enc.make_encoder_inputs(
            cfg.t_mel,
            t_enc,
            self.audio_cfg["rope_parameters"]["rope_theta"],
            self.audio_cfg["head_dim"],
            self.audio_cfg["sliding_window"],
        )
        mel_np = mel.astype(np.float16)
        if t_proc < cfg.t_mel:
            pad = np.full((128, cfg.t_mel - t_proc), SILENCE_MEL, dtype=np.float16)
            mel_np = np.concatenate([mel_np, pad], axis=1)
        inputs["input_features"] = torch.from_numpy(mel_np).unsqueeze(0)
        return inputs

    async def _run_once(
        self,
        wav: np.ndarray,
        sr: int,
        audio_embeds: np.ndarray | None,
        spec_draft: int,
        max_new: int,
        sampling_temp: float,
        seed: int,
        label: str,
        shift_ms: int = 0,
    ) -> dict:
        cfg = self.cfg
        started = time.perf_counter()
        rng = np.random.default_rng(seed)
        original_duration = len(wav) / sr

        # Le décalage WAV est un vrai préfixe de silence. Le chemin injecté
        # utilise des vectors nuls (sa convention de padding) : ce n'est pas
        # équivalent à encoder(silence), et `shift_kind` le rend explicite.
        shift_slots = 0
        shift_kind = "none"
        original_t_proc = None
        processor_started = time.perf_counter()
        # Le processeur historique tournait avec le dtype global fp16. On
        # conserve ce calcul dans une portée restaurée après l'appel.
        with _fp16_default():
            if shift_ms and audio_embeds is None:
                # Mesure la borne d'origine pour compter les slots réellement
                # ajoutés ; ce second appel ne concerne que les replis WAV.
                original_encoded = self.proc(wav, return_tensors="pt")
                original_t_proc = int(original_encoded["input_features"].shape[-1])
                wav = np.concatenate([
                    np.zeros(int(sr * shift_ms / 1000), dtype=np.float32), wav
                ])
                shift_kind = "wav_silence"
            encoded = self.proc(wav, return_tensors="pt")
        processor_seconds = time.perf_counter() - processor_started
        input_ids = encoded["input_ids"][0].tolist()
        mel = encoded["input_features"]
        t_proc = mel.shape[-1]
        enc_inputs = self._encoder_inputs(mel[0].numpy(), t_proc)

        encoder_started = time.perf_counter()
        if audio_embeds is None:
            if self.enc_fn is None:
                raise ValueError("encodeur non chargé")
            out = await self.enc_fn(
                inputs={key: NDArray(value.numpy()) for key, value in enc_inputs.items()},
                state={},
            )
            embeds = out["audio_embeds"].numpy().astype(np.float32)
            t_tok_max = embeds.shape[1]
        else:
            injected = np.asarray(audio_embeds, dtype=np.float32)
            t_tok_max = cfg.t_mel // 8
            embeds = np.zeros((1, t_tok_max, injected.shape[2]), dtype=np.float32)
            count = min(injected.shape[1], t_tok_max)
            embeds[0, :count] = injected[0, :count]
            shift_kind = "injected_zero_prefix" if shift_ms else "injected"
            base_slots = max(1, _ceil_div(t_proc, 8))
            if shift_ms:
                # Estimation par la cadence mel mesurée du fichier, avec la
                # même arithmétique de plafond que le chemin WAV.
                frames_per_second = t_proc / max(original_duration, 1e-6)
                shifted_t_proc = t_proc + frames_per_second * shift_ms / 1000.0
                shift_slots = max(1, _ceil_div(int(np.ceil(shifted_t_proc)), 8) - base_slots)
                embeds = _prefix_embeds(embeds, shift_slots, t_tok_max)
            generation_slots = base_slots + shift_slots
        if audio_embeds is None:
            original_slots = original_t_proc if original_t_proc is not None else t_proc
            base_slots = max(1, _ceil_div(original_slots, 8))
            generation_slots = max(1, _ceil_div(t_proc, 8))
            if shift_ms:
                shift_slots = max(0, generation_slots - base_slots)
        encoder_seconds = time.perf_counter() - encoder_started
        if audio_embeds is not None:
            encoder_seconds = 0.0

        if generation_slots > t_tok_max:
            raise AudioTooLongError(
                f"génération {generation_slots} slots > capacité encodeur {t_tok_max}"
            )
        bound = min(
            generation_slots,
            t_tok_max,
            len(input_ids) + max_new,
        )
        prompt = list(input_ids)
        if bound > cfg.ctx:
            raise AudioTooLongError(f"borne {bound} > contexte {cfg.ctx} : chunking requis")
        states = [chunk.new_state() for chunk in self.chunks]

        async def run_chain(ids, offset, qlen):
            pos = np.arange(offset, offset + qlen, dtype=np.uint16)[None, :]
            step = np.array([offset], dtype=np.int32)
            mask = ios_causal_mask(cfg.ctx, qlen, offset, dtype=torch.float16).numpy().astype(np.float16)
            gathered = await self.gather_fns[qlen](
                inputs={
                    "in_new_token_ids": NDArray(np.array([ids], dtype=np.int32)),
                    "embedding_table": self.table,
                },
                state={},
            )
            hidden = gathered["gathered_embeddings"].numpy().astype(np.float32)
            hidden = hidden + embeds[0, offset:offset + qlen][:, None, :]
            hidden_nd = NDArray(hidden.astype(np.float16))
            for chunk, state in zip(self.chunks, states):
                hidden_nd = await chunk.run(hidden_nd, pos, step, mask, self.table, qlen, state)
            return hidden_nd

        prefill_started = time.perf_counter()
        offset = 0
        while offset < len(prompt):
            batch = prompt[offset:offset + cfg.prefill_qlen]
            batch = batch + [0] * (cfg.prefill_qlen - len(batch))
            await run_chain(batch, offset, cfg.prefill_qlen)
            offset += cfg.prefill_qlen
        prefill_seconds = time.perf_counter() - prefill_started

        generated = []
        pos = len(prompt)
        decode_started = time.perf_counter()
        chain_seconds = 0.0
        lm_seconds = 0.0
        passes = 0
        steps = 0
        margins = []
        logprobs = []
        spec = spec_draft >= 0 and sampling_temp <= 0

        def record(row, token):
            confidence = _prediction_confidence(row, token)
            if confidence is not None:
                margins.append(confidence[0])
                logprobs.append(confidence[1])

        while pos < bound and len(generated) < max_new:
            batch_start = ((pos - 1) // 8) * 8
            known = prompt + generated
            n_known = pos - batch_start
            n_draft = (8 - n_known) if spec else 0
            if spec:
                batch = known[batch_start:pos] + [spec_draft] * n_draft
            else:
                batch = known[batch_start:pos] + [0] * (8 - n_known)
            chain_started = time.perf_counter()
            hidden = await run_chain(batch, batch_start, 8)
            chain_seconds += time.perf_counter() - chain_started
            hidden_np = hidden.numpy()
            lm_started = time.perf_counter()
            if self.lm_fn is not None:
                logits_out = await self.lm_fn(inputs={"hidden": NDArray(hidden_np)}, state={})
                logits = logits_out["logits"].numpy()[0, :, 0, :].astype(np.float32)
            else:
                hidden_torch = torch.from_numpy(np.ascontiguousarray(hidden_np.reshape(8, -1)))
                hidden_torch = hidden_torch.to(dtype=self.lm_W_T.dtype, device=self.lm_torch_device)
                logits = (hidden_torch @ self.lm_W_T).float().cpu().numpy()
            lm_seconds += time.perf_counter() - lm_started
            passes += 1

            if not spec:
                index = pos - 1 - batch_start
                row = logits[index]
                next_token = _sample_from_logits(row, sampling_temp, rng)
                record(row, next_token)
                generated.append(next_token)
                pos += 1
                steps += 1
                if next_token == EOS:
                    break
                continue

            stop = False
            mismatch = False
            for draft_index in range(n_draft):
                position = pos + draft_index
                row = logits[position - 1 - batch_start]
                prediction = _argmax_row(row)
                record(row, prediction)
                generated.append(prediction)
                steps += 1
                if batch[n_known + draft_index] != prediction:
                    mismatch = True
                    break
                if prediction == EOS or position + 1 >= bound or len(generated) >= max_new:
                    stop = True
                    break
            if not mismatch and not stop:
                position = batch_start + 8
                if position < bound and len(generated) < max_new:
                    row = logits[7]
                    prediction = _argmax_row(row)
                    record(row, prediction)
                    generated.append(prediction)
                    steps += 1
                    if prediction == EOS:
                        stop = True
            pos = len(prompt) + len(generated)
            if stop or (generated and generated[-1] == EOS):
                break

        decode_seconds = time.perf_counter() - decode_started
        text = self.tokenizer.decode([token for token in generated if token != EOS])
        total_seconds = time.perf_counter() - started
        timing = {
            "audio_seconds": float(original_duration),
            "processed_audio_seconds": float(len(wav) / sr),
            "mel_frames": int(t_proc),
            "prompt_tokens": len(input_ids),
            "generation_bound": int(bound),
            "generated_tokens": steps,
            "passes": passes,
            "prefill_qlen": cfg.prefill_qlen,
            "spec_draft": spec_draft if spec else -1,
            "sampling_temp": float(sampling_temp),
            "processor_seconds": processor_seconds,
            "encoder_seconds": encoder_seconds,
            "prefill_seconds": prefill_seconds,
            "decode_seconds": decode_seconds,
            "chain_seconds": chain_seconds,
            "lm_head_seconds": lm_seconds,
            "decode_tokens_per_second": steps / max(decode_seconds, 1e-9),
            "total_seconds": total_seconds,
            "text_token_count": len(margins),
            "mean_text_margin": float(np.mean(margins)) if margins else None,
            "mean_text_logprob": float(np.mean(logprobs)) if logprobs else None,
            "attempt": label,
            "shift_ms": int(shift_ms),
            "shift_slots": int(shift_slots),
            "shift_kind": shift_kind,
            "generation_slots": int(generation_slots),
        }
        return {
            "generated_ids": generated,
            "text": text,
            "timing": timing,
            "_audio_embeds": embeds,
        }

    @staticmethod
    def _confidence_passes(result: dict, min_margin: float, min_logprob: float) -> bool:
        timing = result["timing"]
        if not result["text"].strip() or not timing["text_token_count"]:
            return False
        margin = timing["mean_text_margin"]
        logprob = timing["mean_text_logprob"]
        return (
            margin is not None and logprob is not None
            and margin >= min_margin and logprob >= min_logprob
        )

    @classmethod
    def _acceptable_candidate(cls, result: dict, min_margin: float, min_logprob: float) -> bool:
        # Un candidat de repli doit être non dégénéré ET assez confiant.
        return (
            not result["detection"]["reasons"]
            and cls._confidence_passes(result, min_margin, min_logprob)
        )

    async def transcribe(
        self,
        wav: np.ndarray,
        sr: int = 16000,
        audio_embeds: np.ndarray | None = None,
        spec_draft: int = 32,
        max_new: int | None = None,
        fallback: str = "auto",
        shift_ms: int = 120,
        temperatures=(0.2, 0.4),
        seed: int = 0,
        vad_threshold_db: float | None = DEFAULT_VAD_THRESHOLD_DB,
        min_rms_db: float | None = DEFAULT_MIN_RMS_DB,
        min_text_margin: float = DEFAULT_MIN_TEXT_MARGIN,
        min_text_logprob: float = DEFAULT_MIN_TEXT_LOGPROB,
        suppress_non_speech: bool = True,
    ) -> dict:
        if not self.loaded:
            raise RuntimeError("AnePipeline.load() doit être appelé avant transcribe()")
        if fallback not in {"none", "auto", "shift", "sample"}:
            raise ValueError(f"fallback inconnu: {fallback}")
        if sr != 16000:
            raise ValueError(f"WAV 16 kHz requis (reçu {sr} Hz)")
        wav = np.asarray(wav, dtype=np.float32).reshape(-1)
        if not len(wav):
            raise ValueError("WAV vide")
        max_new = self.cfg.max_new if max_new is None else int(max_new)
        started = time.perf_counter()
        rms_db = 20 * np.log10(max(float(np.sqrt(np.mean(wav * wav))), 1e-12))
        peak_db = 20 * np.log10(max(float(np.max(np.abs(wav))), 1e-12))
        vad = energy_vad(wav, sr, threshold_db=vad_threshold_db)
        vad["rms_dbfs"] = float(rms_db)
        vad["sample_peak_dbfs"] = float(peak_db)
        rms_ok = min_rms_db is None or rms_db >= float(min_rms_db)
        peak_ok = vad_threshold_db is None or peak_db >= float(vad_threshold_db)
        vad["rms_gate"] = bool(rms_ok)
        vad["peak_gate"] = bool(peak_ok)
        vad["speech"] = bool(vad["speech"] and rms_ok and peak_ok)

        attempts = []

        async def attempt(label, wav_value, embeds_value, draft, temp, attempt_seed, shift=0):
            result = await self._run_once(
                wav_value, sr, embeds_value, draft, max_new, temp, attempt_seed, label, shift
            )
            result["detection"] = detect_degeneracy(result["text"], result["generated_ids"], vad)
            attempts.append(result)
            return result

        async def attempt_safe(*args, **kwargs):
            # Seuls les replis sont rattrapés : une erreur de l'essai initial
            # doit rester visible. Un repli en erreur ne perd pas la sortie
            # initiale ni les autres températures.
            label = args[0] if args else kwargs.get("label", "attempt")
            try:
                return await attempt(*args, **kwargs)
            except Exception as error:
                attempts.append({
                    "attempt": label,
                    "error": str(error),
                    "error_type": type(error).__name__,
                })
                return None

        initial = await attempt("initial", wav, audio_embeds, spec_draft, 0.0, seed)
        selected = initial
        recovered = False
        gate = "not_triggered"
        initial_reasons = set(initial["detection"]["reasons"])

        if fallback == "none":
            gate = "disabled" if initial_reasons else "not_triggered"
        elif not vad["speech"]:
            gate = "vad_no_speech"
            # Ne jamais effacer une sortie propre et confiante à cause d'un
            # faux négatif du VAD-énergie. On supprime seulement un texte non
            # vide suspect (répétition ou confiance insuffisante) ; le texte
            # initial reste dans initial_detection et attempts.
            suspicious = bool(initial_reasons) and (
                "repetition" in initial_reasons
                or not self._confidence_passes(initial, min_text_margin, min_text_logprob)
            )
            if suppress_non_speech and initial["text"].strip() and suspicious:
                selected = dict(initial)
                selected["text"] = ""
                selected["generated_ids"] = []
                selected["timing"] = dict(initial["timing"])
                selected["timing"].update({
                    "text_suppressed": True,
                    "generated_tokens": 0,
                    "passes": 0,
                    "decode_seconds": 0.0,
                    "chain_seconds": 0.0,
                    "lm_head_seconds": 0.0,
                    "decode_tokens_per_second": 0.0,
                    "text_token_count": 0,
                    "mean_text_margin": None,
                    "mean_text_logprob": None,
                })
                selected["detection"] = detect_degeneracy("", [], vad)
                gate = "vad_no_speech_text_suppressed"
        elif initial["detection"]["triggered"]:
            # Un ratio d'attente juste au-dessus du seuil peut être normal sur
            # une phrase valide avec beaucoup de slots de streaming. Ne pas
            # remplacer une sortie initiale confiante pour ce seul motif.
            only_waiting = initial_reasons == {"waiting_tokens"}
            if only_waiting and self._confidence_passes(initial, min_text_margin, min_text_logprob):
                gate = "confident_initial"
            else:
                gate = "speech_detected"
                if fallback in ("auto", "shift") and shift_ms > 0:
                    candidate = await attempt_safe(
                        f"shift_{shift_ms}ms", wav, audio_embeds, spec_draft, 0.0,
                        seed + 1, shift_ms,
                    )
                    if candidate is not None and self._acceptable_candidate(
                        candidate, min_text_margin, min_text_logprob
                    ):
                        selected = candidate
                        recovered = True
                        gate = "recovered_shift"
                if gate == "speech_detected" and not recovered and fallback in ("auto", "sample"):
                    for index, temperature in enumerate(temperatures, start=2):
                        candidate = await attempt_safe(
                            f"sample_T{temperature}", wav, audio_embeds, -1,
                            float(temperature), seed + index, 0,
                        )
                        if candidate is not None and self._acceptable_candidate(
                            candidate, min_text_margin, min_text_logprob
                        ):
                            selected = candidate
                            recovered = True
                            gate = f"recovered_sample_T{temperature}"
                            break
                if gate == "speech_detected" and not recovered:
                    # Aucun candidat validé : conserver l'initial évite
                    # d'accepter une hallucination mieux scorée.
                    gate = "fallback_exhausted"
                    selected = initial

        hot_total = time.perf_counter() - started
        selected_timing = dict(selected["timing"])
        attempt_timings = [item["timing"] for item in attempts if item.get("timing")]

        def total(key):
            return sum(float(item.get(key, 0.0) or 0.0) for item in attempt_timings)

        all_generated = sum(int(item.get("generated_tokens", 0) or 0) for item in attempt_timings)
        all_passes = sum(int(item.get("passes", 0) or 0) for item in attempt_timings)
        all_decode = total("decode_seconds")
        # Les champs historiques décrivent la sortie sélectionnée, sauf
        # total_seconds qui est le temps de requête complet. Les scopes sont
        # dupliqués explicitement pour éviter toute ambiguïté en fallback.
        timing = dict(selected_timing)
        timing["selected_timing"] = dict(selected_timing)
        timing["selected_total_seconds"] = selected_timing.get("total_seconds")
        timing["total_seconds"] = hot_total
        timing["all_attempts_timing"] = {
            "processor_seconds": total("processor_seconds"),
            "encoder_seconds": total("encoder_seconds"),
            "prefill_seconds": total("prefill_seconds"),
            "decode_seconds": all_decode,
            "chain_seconds": total("chain_seconds"),
            "lm_head_seconds": total("lm_head_seconds"),
            "generated_tokens": all_generated,
            "passes": all_passes,
            "decode_tokens_per_second": (all_generated / all_decode) if all_decode > 0 else None,
            "total_seconds": hot_total,
        }
        timing["attempts"] = [
            {
                "attempt": item.get("timing", {}).get("attempt", item.get("attempt")),
                "total_seconds": item.get("timing", {}).get("total_seconds"),
                "text_chars": len(item.get("text", "")),
                "reasons": item.get("detection", {}).get("reasons", []),
                "waiting_ratio": item.get("detection", {}).get("waiting_ratio"),
                "mean_text_margin": item.get("timing", {}).get("mean_text_margin"),
                "mean_text_logprob": item.get("timing", {}).get("mean_text_logprob"),
                "shift_ms": item.get("timing", {}).get("shift_ms"),
                "shift_slots": item.get("timing", {}).get("shift_slots"),
                "shift_kind": item.get("timing", {}).get("shift_kind"),
                "generation_slots": item.get("timing", {}).get("generation_slots"),
                "error": item.get("error"),
                "error_type": item.get("error_type"),
            }
            for item in attempts
        ]
        timing["fallback"] = fallback
        timing["text_suppressed"] = bool(selected_timing.get("text_suppressed", False))
        timing["fallback_gate"] = gate
        timing["fallback_recovered"] = recovered
        timing["fallback_reasons"] = list(initial["detection"]["reasons"])
        timing["vad"] = vad
        timing["selected_attempt"] = selected_timing.get("attempt")
        self.request_count += 1
        for item in attempt_timings:
            for key in (
                "processor_seconds", "encoder_seconds", "prefill_seconds",
                "decode_seconds", "chain_seconds", "lm_head_seconds",
            ):
                self.profile_totals[key] += float(item.get(key, 0.0) or 0.0)
        self.profile_totals["total_seconds"] += float(hot_total)
        return {
            "generated_ids": selected["generated_ids"],
            "text": selected["text"],
            "timing": timing,
            "detection": selected["detection"],
            "initial_detection": initial["detection"],
            "attempts": attempts,
            "_audio_embeds": selected["_audio_embeds"],
        }
