#!/usr/bin/env python3
"""Référence HF : transcrit le même WAV avec le modèle complet sur CPU (fp16)
et sauvegarde les audio_embeds pour comparaison avec l'encodeur ANE.

Usage (depuis la racine du projet, avec le venv coreai) :
    python3 eval/hf_reference.py --wav "${VOXTRAL_WORK_DIR:-/tmp}/test_fr.wav"
"""
import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import torch
from tools.paths import DEFAULT_MODEL_DIR, work_dir  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--wav", type=Path, required=True)
    ap.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    ap.add_argument("--max-new", type=int, default=128)
    ap.add_argument("--device", choices=("cpu", "mps"), default="cpu")
    ap.add_argument("--output-dir", type=Path, default=work_dir())
    ap.add_argument("--features-only", action="store_true",
                    help="ne calcule que mel + audio_embeds HF, sans generate")
    args = ap.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    import soundfile as sf
    from transformers import AutoProcessor, VoxtralRealtimeForConditionalGeneration

    wav, sr = sf.read(str(args.wav), dtype="float32")
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    assert sr == 16000

    t0 = time.perf_counter()
    model = VoxtralRealtimeForConditionalGeneration.from_pretrained(
        str(args.model_dir), dtype=torch.float16, device_map=args.device
    )
    model.eval()
    print(f"modèle chargé en {time.perf_counter() - t0:.1f}s", flush=True)

    proc = AutoProcessor.from_pretrained(str(args.model_dir))
    inputs = proc(wav, return_tensors="pt")
    # Cast au dtype/device du modèle (fp16) — sinon conv1d fp16 vs input fp32 -> RuntimeError.
    device = next(model.parameters()).device
    inputs = {
        k: (v.to(device=device, dtype=model.dtype)
            if torch.is_tensor(v) and v.is_floating_point()
            else v.to(device) if torch.is_tensor(v) else v)
        for k, v in inputs.items()
    }
    np.save(args.output_dir / "proc_mel.npy",
            inputs["input_features"][0].float().cpu().numpy())
    print(f"input_ids: {tuple(inputs['input_ids'].shape)} "
          f"input_features: {tuple(inputs['input_features'].shape)}", flush=True)

    with torch.no_grad():
        t0 = time.perf_counter()
        audio_out = model.get_audio_features(input_features=inputs["input_features"])
        audio_embeds = audio_out.pooler_output  # [1, T_tok, 3072]
        print(f"audio_embeds HF: {tuple(audio_embeds.shape)} "
              f"({time.perf_counter() - t0:.1f}s)", flush=True)
        np.save(args.output_dir / "audio_embeds_hf.npy", audio_embeds.float().cpu().numpy())

        if args.features_only:
            print("features-only : generate sauté", flush=True)
            return

        t0 = time.perf_counter()
        gen = model.generate(**inputs, max_new_tokens=args.max_new)
        print(f"generate: {time.perf_counter() - t0:.1f}s", flush=True)

    gen_cpu = gen.detach().cpu()
    ids = gen_cpu[0].tolist()
    print(f"ids générés ({len(ids)}): {ids}", flush=True)
    (args.output_dir / "hf_generated_ids.json").write_text(json.dumps(ids))
    text = proc.batch_decode(gen_cpu, skip_special_tokens=True)
    (args.output_dir / "hf_text.txt").write_text(text[0])
    print(f"\n=== TRANSCRIPTION HF (référence) ===\n{text[0]}\n ==================================", flush=True)


if __name__ == "__main__":
    main()
