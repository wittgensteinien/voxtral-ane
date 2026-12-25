#!/usr/bin/env python3
"""Logits ANE teacher-forced : chaîne de chunks sur les mêmes 108 tokens + audio_embeds HF,
sauvegarde les logits de chaque position pour comparaison avec les logits HF
teacher-forced (par défaut work_dir()/hf_teacher_logits.npy, cf. tools.paths).

Usage (depuis la racine du projet, avec le venv coreai) :
    python3 eval/ane_teacher_logits.py
"""
import argparse
import asyncio
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("USE_OS_COREAI", "1")

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.paths import exports_dir, work_dir  # noqa: E402

from coreai.runtime import AIModel, ComputeUnitKind, NDArray, SpecializationOptions  # noqa: E402
from coreai_models.primitives.ios.cache import causal_mask as ios_causal_mask  # noqa: E402

CTX = 512
LM_HEAD = exports_dir() / "lmhead" / "lmhead.aimodel"


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--chunks-dir", type=str, default=str(exports_dir()),
                    help="répertoire contenant chunk0..chunk3/decoder.aimodel")
    ap.add_argument("--chunks", type=Path, nargs="+", default=None,
                    help="chemins explicites des chunks (prioritaire sur --chunks-dir)")
    ap.add_argument("--lm-head", type=Path, default=LM_HEAD)
    ap.add_argument("--ids", type=Path, default=work_dir() / "hf_generated_ids.json")
    ap.add_argument("--audio-embeds", type=Path, default=work_dir() / "audio_embeds_hf.npy")
    ap.add_argument("--hf-logits", type=Path, default=work_dir() / "hf_teacher_logits.npy")
    ap.add_argument("--out", type=str, default=str(work_dir() / "ane_teacher_logits.npy"))
    ap.add_argument("--argmax-out", type=Path, default=work_dir() / "ane_teacher_argmax.json")
    args = ap.parse_args()
    CHUNKS = ([str(p) for p in args.chunks] if args.chunks else
              [f"{args.chunks_dir}/chunk{i}/decoder.aimodel" for i in range(4)])
    torch.set_default_dtype(torch.float16)
    ids = json.loads(args.ids.read_text())  # 108 tokens
    n = len(ids)
    hf_embeds = np.load(args.audio_embeds)  # [1, T, 3072]
    # slots audio nécessaires : assez pour les embeds ET pour toutes les positions teacher-forced
    t_tok_max = max(200, hf_embeds.shape[1], -(-n // 8) * 8)
    if n > t_tok_max:
        raise ValueError(f"{n} tokens > {t_tok_max} slots audio : asset encodeur trop petit")
    audio_embeds = np.zeros((1, t_tok_max, hf_embeds.shape[2]), dtype=np.float32)
    audio_embeds[0, : hf_embeds.shape[1]] = hf_embeds[0]
    print(f"tokens: {n} | audio_embeds HF: {hf_embeds.shape} -> paddés {audio_embeds.shape}")

    opts = SpecializationOptions.from_preferred_compute_unit_kind(ComputeUnitKind.neural_engine())
    chunks = []
    table = None
    gather_fn = None
    for i, path in enumerate(CHUNKS):
        ai = await AIModel.load(path, specialization_options=opts)
        if i == 0:
            table = (await ai.load_function("load_embeddings")(inputs={}, state={}))["embedding_table"]
            gather_fn = ai.load_function("gather_embeddings_8")
        fn = ai.load_function(f"extend_{CTX}_8")
        d = fn.desc
        state = {nm: NDArray.from_descriptor(d.state_descriptor(nm)) for nm in d.state_names}
        chunks.append((fn, state))
    lm_ai = await AIModel.load(args.lm_head, specialization_options=opts)
    lm_fn = lm_ai.load_function("lm_head")
    print("assets chargés", flush=True)

    all_logits = np.zeros((n, 131072), dtype=np.float32)

    async def run_batch(batch_ids, offset):
        pos = np.arange(offset, offset + 8, dtype=np.uint16)[None, :]
        step = np.array([offset], dtype=np.int32)
        m = ios_causal_mask(CTX, 8, offset, dtype=torch.float16).numpy().astype(np.float16)
        g = await gather_fn(
            inputs={"in_new_token_ids": NDArray(np.array([batch_ids], dtype=np.int32)),
                    "embedding_table": table},
            state={})
        h_np = g["gathered_embeddings"].numpy().astype(np.float32)
        h_np = h_np + audio_embeds[0, offset:offset + 8][:, None, :]
        h = NDArray(h_np.astype(np.float16))
        for fn, state in chunks:
            out = await fn(
                inputs={"transformer_input": h, "position_ids": NDArray(pos),
                        "in_step": NDArray(step), "causal_mask": NDArray(m),
                        "embedding_table": table},
                state=state)
            h = out["out_hidden"] if "out_hidden" in out else out["out_logits"]
        lout = await lm_fn(inputs={"hidden": NDArray(h.numpy())}, state={})
        return lout["logits"].numpy()[0, :, 0, :].astype(np.float32)  # [8, vocab]

    for offset in range(0, n, 8):
        batch = ids[offset:offset + 8]
        batch = batch + [0] * (8 - len(batch))
        logits = await run_batch(batch, offset)
        for j in range(8):
            p = offset + j
            if p < n:
                all_logits[p] = logits[j]
        print(f"batch offset {offset} OK", flush=True)

    np.save(args.out, all_logits)
    argmax = all_logits.argmax(-1).tolist()
    args.argmax_out.write_text(json.dumps(argmax))
    print(f"argmax ANE: {argmax}")

    # ---------- comparaison vs logits HF teacher-forced ----------
    hf_path = args.hf_logits
    if hf_path.exists():
        hf = np.load(hf_path)
        am_ane = all_logits.argmax(-1)
        am_hf = hf.argmax(-1)
        agree = (am_ane == am_hf)
        print(f"\nargmax agreement vs HF: {agree.mean():.4f} ({int(agree.sum())}/{n})")
        dot = (all_logits * hf).sum(-1)
        nm = np.linalg.norm(all_logits, axis=-1) * np.linalg.norm(hf, axis=-1)
        cos = dot / np.maximum(nm, 1e-9)
        print(f"cos logits vs HF: min={cos.min():.4f} mean={cos.mean():.4f}")
        dis = np.where(~agree)[0]
        print(f"positions en désaccord: {dis[:25]}{'...' if len(dis) > 25 else ''}")
        for p in dis[:6]:
            ta = np.argsort(all_logits[p])[-3:][::-1]
            th = np.argsort(hf[p])[-3:][::-1]
            print(f"  pos {p}: ANE={[(int(t), round(float(all_logits[p][t]), 2)) for t in ta]} "
                  f"HF={[(int(t), round(float(hf[p][t]), 2)) for t in th]}")


if __name__ == "__main__":
    asyncio.run(main())
