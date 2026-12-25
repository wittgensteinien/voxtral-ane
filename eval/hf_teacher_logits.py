#!/usr/bin/env python3
"""Logits HF teacher-forced : forward sur prompt + ids générés HF (108 tokens),
sauvegarde les logits de toutes les positions pour comparaison avec la chaîne ANE.

Usage (depuis la racine du projet, avec le venv coreai) :
    python3 eval/hf_teacher_logits.py --wav "${VOXTRAL_WORK_DIR:-/tmp}/test_fr.wav"
"""
import argparse
import json
import sys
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
    ap.add_argument("--ids", type=Path, default=work_dir() / "hf_generated_ids.json")
    ap.add_argument("--out", type=Path, default=work_dir() / "hf_teacher_logits.npy")
    ap.add_argument("--argmax-out", type=Path, default=work_dir() / "hf_teacher_argmax.json")
    ap.add_argument("--device", choices=("cpu", "mps"), default="cpu")
    ap.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    args = ap.parse_args()

    import soundfile as sf
    from transformers import AutoProcessor, VoxtralRealtimeForConditionalGeneration

    ids = json.loads(args.ids.read_text())
    print(f"ids teacher-forced: {len(ids)} tokens", flush=True)

    wav, sr = sf.read(str(args.wav), dtype="float32")
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    proc = AutoProcessor.from_pretrained(str(args.model_dir))
    inputs = proc(wav, return_tensors="pt")

    model = VoxtralRealtimeForConditionalGeneration.from_pretrained(
        str(args.model_dir), dtype=torch.float16, device_map=args.device
    )
    model.eval()
    device = next(model.parameters()).device
    inputs = {k: (v.to(device=device, dtype=model.dtype)
                  if torch.is_tensor(v) and v.is_floating_point()
                  else v.to(device) if torch.is_tensor(v) else v)
              for k, v in inputs.items()}

    input_ids = torch.tensor([ids], dtype=torch.long).to(device)
    with torch.no_grad():
        out = model(
            input_ids=input_ids,
            input_features=inputs["input_features"],
            num_delay_tokens=inputs["num_delay_tokens"],
        )
    logits = out.logits  # [1, T, vocab]
    print(f"logits: {tuple(logits.shape)}", flush=True)
    np.save(args.out, logits[0].float().cpu().numpy())
    argmax = logits[0].argmax(-1).cpu().tolist()
    print(f"argmax par position: {argmax}", flush=True)
    args.argmax_out.write_text(json.dumps(argmax))


if __name__ == "__main__":
    main()
