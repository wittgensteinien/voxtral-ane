#!/usr/bin/env python3
"""Génère les références HF pour un manifeste de validation, modèle chargé une fois."""
import argparse
import gc
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import torch
from tools.paths import DEFAULT_MODEL_DIR, validation_dir  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", type=Path, default=validation_dir() / "manifest.json")
    ap.add_argument("--output-dir", type=Path, default=validation_dir() / "hf")
    ap.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    ap.add_argument("--device", choices=("cpu", "mps"), default="cpu")
    ap.add_argument("--kind", choices=("short", "long_concatenated", "all"), default="short")
    ap.add_argument("--names", nargs="*", default=None)
    ap.add_argument("--max-new", type=int, default=1024)
    args = ap.parse_args()

    import soundfile as sf
    from transformers import AutoProcessor, VoxtralRealtimeForConditionalGeneration

    manifest = json.loads(args.manifest.read_text())
    selected = []
    for name, clip in manifest["clips"].items():
        if args.names is not None and name not in args.names:
            continue
        if args.kind != "all" and clip["kind"] != args.kind:
            continue
        selected.append((name, clip))
    if not selected:
        raise ValueError("Aucun clip sélectionné")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    model = VoxtralRealtimeForConditionalGeneration.from_pretrained(
        str(args.model_dir), dtype=torch.float16, device_map=args.device
    )
    model.eval()
    device = next(model.parameters()).device
    load_s = time.perf_counter() - t0
    print(f"Modèle {args.device} chargé en {load_s:.1f}s ; {len(selected)} clips", flush=True)
    proc = AutoProcessor.from_pretrained(str(args.model_dir))
    summary = {"device": args.device, "model_load_seconds": load_s, "clips": {}}

    for name, clip in selected:
        wav_path = args.manifest.parent / clip["wav"]
        wav, sr = sf.read(str(wav_path), dtype="float32")
        if wav.ndim > 1:
            wav = wav.mean(axis=1)
        if sr != 16000:
            raise ValueError(f"{name}: échantillonage {sr} Hz au lieu de 16000")
        inputs = proc(wav, return_tensors="pt")
        inputs = {
            key: (value.to(device=device, dtype=model.dtype)
                  if torch.is_tensor(value) and value.is_floating_point()
                  else value.to(device) if torch.is_tensor(value) else value)
            for key, value in inputs.items()
        }
        out_dir = args.output_dir / name
        out_dir.mkdir(parents=True, exist_ok=True)
        print(f"{name}: {len(wav) / sr:.2f}s, mel={inputs['input_features'].shape[-1]}", flush=True)
        t0 = time.perf_counter()
        with torch.no_grad():
            generated = model.generate(**inputs, max_new_tokens=args.max_new)
        generate_s = time.perf_counter() - t0
        generated_cpu = generated.detach().cpu()
        ids = generated_cpu[0].tolist()
        text = proc.batch_decode(generated_cpu, skip_special_tokens=True)[0]
        (out_dir / "hf_generated_ids.json").write_text(json.dumps(ids))
        (out_dir / "hf_text.txt").write_text(text)
        timing = {
            "device": args.device,
            "audio_seconds": len(wav) / sr,
            "prompt_tokens": int(inputs["input_ids"].shape[1]),
            "mel_frames": int(inputs["input_features"].shape[-1]),
            "generated_ids": len(ids),
            "generate_seconds": generate_s,
            "max_new_tokens": args.max_new,
        }
        (out_dir / "timing.json").write_text(json.dumps(timing, indent=2))
        summary["clips"][name] = timing
        print(f"  generate {generate_s:.1f}s, ids={len(ids)} : {text}", flush=True)
        del inputs, generated, generated_cpu, wav
        gc.collect()
        if args.device == "mps" and hasattr(torch, "mps"):
            torch.mps.empty_cache()

    (args.output_dir / "references.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2)
    )
    print(f"Références écrites dans {args.output_dir}", flush=True)


if __name__ == "__main__":
    main()
