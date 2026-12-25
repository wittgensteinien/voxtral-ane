#!/usr/bin/env python3
"""Bench de scaling prefill/decode du décodeur pal4 jusqu'au contexte 512.

Mesure le décodeur SEUL (indépendant de l'encodeur audio) sur des entrées
synthétiques réalistes : les tokens et les audio_embeds sont tuilés
cycliquement depuis les ground truths HF durables
(assets/ane/hf_generated_ids.json et assets/ane/audio_embeds_hf.npy)
plutôt que du bruit aléatoire.

Modes :
  - parent (défaut) : exécute chaque longueur N dans un sous-processus isolé
    (« --single N ») pour contenir un éventuel crash ANE ; mesure le wall
    parent et le returncode, et sauvegarde results.json après CHAQUE cas
    (reprise via --skip-existing) ;
  - « --single N » : exécute un seul cas dans le processus courant et écrit
    cases/case_<N>.json (métriques fines + max RSS du processus).

Chaîne mesurée (même mécanique que runtime/transcribe_ane.py, sans encodeur) :
  - prefill par batches de --prefill-qlen tokens (q64 si les assets
    assets/ane/pal4-q64/chunk{0,1} sont présents, q8 sinon avec
    assets/ane/pal4/chunk{0,1}) ; les states KV sont partagés entre rungs ;
  - decode q8 glouton de --decode-steps pas (défaut 16) si N + pas <= 512,
    sinon decode ignoré avec la raison enregistrée ;
  - au-delà de 512, le cas est marqué « limit » SANS exécution (pas de crash).

Usage (depuis la racine du projet, avec le venv coreai) :
    python3 eval/context_bench.py
    python3 eval/context_bench.py --single 512
    python3 eval/context_bench.py \
        --tokens 64 128 256 --skip-existing --output-dir "${VOXTRAL_WORK_DIR:-/tmp}/ctxbench"
"""
import argparse
import asyncio
import json
import os
import platform
import resource
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

os.environ.setdefault("USE_OS_COREAI", "1")

ROOT = Path(__file__).resolve().parents[1]
CTX = 512                      # contexte des assets pal4 (rungs extend_512_*)
QLEN_DECODE = 8                # le decode est toujours en q8
HIDDEN = 3072
VOCAB = 131072                 # taille du vocabulaire (logits lm_head)
EOS = 2
DEFAULT_LENGTHS = (64, 128, 256, 384, 448, 480, 496, 512)
DEFAULT_DECODE_STEPS = 16
PREFILL_QLENS = (8, 16, 64)

ASSETS = ROOT / "assets" / "ane"
LM_HEAD = ASSETS / "lmhead" / "lmhead.aimodel"
AUDIO_EMBEDS = ASSETS / "audio_embeds_hf.npy"
GENERATED_IDS = ASSETS / "hf_generated_ids.json"


# ---------------------------------------------------------------------------
# Résolution des assets et entrées synthétiques (stdlib uniquement)
# ---------------------------------------------------------------------------

def resolve_assets(prefill_qlen):
    """Choisit les chunks selon le qlen demandé : q64 seulement pour un prefill q64.

    Auparavant les chunks pal4-q64 étaient choisis dès qu'ils existaient, même pour
    un bench q8 : leur cache absent ou corrompu faisait alors échouer le chargement
    avec une erreur ObjC générique. Retourne (nom_config, chemins_chunks, qlen_effectif).
    """
    q64 = [ASSETS / "pal4-q64" / f"chunk{i}" / "decoder.aimodel" for i in (0, 1)]
    pal4 = [ASSETS / "pal4" / f"chunk{i}" / "decoder.aimodel" for i in (0, 1)]
    have_q64 = all(p.exists() for p in q64)
    have_pal4 = all(p.exists() for p in pal4)
    if prefill_qlen == 64 and have_q64:
        name, chunks, default_q = "pal4-q64", q64, 64
    elif have_pal4:
        name, chunks, default_q = "pal4", pal4, 8
    elif have_q64:
        # repli : les assets q64 contiennent aussi les rungs q8
        name, chunks, default_q = "pal4-q64", q64, 64
    else:
        raise FileNotFoundError(
            "Aucun chunk pal4 trouvé : attendus assets/ane/pal4-q64/chunk{0,1} "
            "ou assets/ane/pal4/chunk{0,1} (decoder.aimodel)")
    q = prefill_qlen if prefill_qlen is not None else default_q
    if q not in PREFILL_QLENS:
        raise ValueError(f"--prefill-qlen doit être dans {PREFILL_QLENS} (reçu {q})")
    if not LM_HEAD.exists():
        raise FileNotFoundError(f"lm_head introuvable : {LM_HEAD}")
    return name, chunks, q


def load_realistic_inputs(n_total):
    """Tuile cycliquement les ground truths HF pour couvrir n_total positions.

    Retourne (ids, audio, source) : ids = liste de n_total token ids,
    audio = float32 [1, n_total, HIDDEN]. À défaut de ground truths, repli sur
    du bruit déterministe (source « random_fallback », enregistrée dans le cas).
    """
    import numpy as np
    if AUDIO_EMBEDS.exists() and GENERATED_IDS.exists():
        base_ids = json.loads(GENERATED_IDS.read_text())
        base_audio = np.load(AUDIO_EMBEDS)  # [1, T, HIDDEN] float32
        ids = (list(base_ids) * (-(-n_total // len(base_ids))))[:n_total]
        reps = -(-n_total // base_audio.shape[1])
        audio = np.tile(base_audio, (1, reps, 1))[:, :n_total]
        return ids, np.ascontiguousarray(audio, dtype=np.float32), "tiled_hf"
    rng = np.random.default_rng(123)
    ids = rng.integers(0, VOCAB, size=n_total).tolist()
    audio = rng.standard_normal((1, n_total, HIDDEN), dtype=np.float32)
    return ids, audio, "random_fallback"


# ---------------------------------------------------------------------------
# Helpers d'écriture / mesures processus
# ---------------------------------------------------------------------------

def _max_rss_bytes():
    """Max RSS du processus courant en octets (ru_maxrss : octets sur macOS, Ko sur Linux)."""
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(rss if sys.platform == "darwin" else rss * 1024)


def _write_json_atomic(path, payload):
    """Écriture atomique (tmp + rename) : jamais de JSON à moitié écrit."""
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2))
    os.replace(tmp, path)


def _finalize_case(case, cases_dir, t_start):
    """Complète le cas (max RSS, wall enfant) et l'écrit dans cases/case_<n>.json."""
    case["max_rss_bytes"] = _max_rss_bytes()
    case["wall_seconds_child"] = time.perf_counter() - t_start
    _write_json_atomic(cases_dir / f"case_{case['n']}.json", case)


# ---------------------------------------------------------------------------
# Mode --single N : un cas dans le processus courant
# ---------------------------------------------------------------------------

def _import_runtime():
    """Imports lourds paresseux : ni le mode parent ni --help n'en ont besoin."""
    global np, torch, AIModel, ComputeUnitKind, NDArray, SpecializationOptions, ios_causal_mask
    import numpy as np
    import torch
    from coreai.runtime import AIModel, ComputeUnitKind, NDArray, SpecializationOptions
    from coreai_models.primitives.ios.cache import causal_mask as ios_causal_mask


class Chunk:
    """Un chunk de couches ; les rungs (qlen decode et prefill) partagent les states KV."""

    def __init__(self, ai, ctx, qlen_decode, prefill_qlen):
        self.fns = {qlen_decode: ai.load_function(f"extend_{ctx}_{qlen_decode}")}
        if prefill_qlen != qlen_decode:
            name = f"extend_{ctx}_{prefill_qlen}"
            if name not in ai.function_names:
                raise ValueError(
                    f"{name} absent de l'asset ; ré-exporte avec --query-lens "
                    f"{qlen_decode},{prefill_qlen} (et --gather-query-lens identique)")
            self.fns[prefill_qlen] = ai.load_function(name)
        d = self.fns[qlen_decode].desc
        self.state = {n: NDArray.from_descriptor(d.state_descriptor(n)) for n in d.state_names}
        # Les rungs partagent les mêmes states KV. Vérifie au moins le contrat
        # des descripteurs ; l'équivalence numérique est testée par le pipeline.
        for fn in self.fns.values():
            other = fn.desc
            if tuple(other.state_names) != tuple(d.state_names):
                raise ValueError("Les rungs n'ont pas les mêmes states KV")
            for name in d.state_names:
                left = d.state_descriptor(name)
                right = other.state_descriptor(name)
                if tuple(left.shape) != tuple(right.shape) or str(left.dtype) != str(right.dtype):
                    raise ValueError(f"Descripteurs KV incompatibles entre rungs pour {name}")

    async def run(self, h, pos, step, mask, table, qlen):
        out = await self.fns[qlen](
            inputs={
                "transformer_input": h,
                "position_ids": NDArray(pos),
                "in_step": NDArray(step),
                "causal_mask": NDArray(mask),
                "embedding_table": table,
            },
            state=self.state,
        )
        return out["out_hidden"] if "out_hidden" in out else out["out_logits"]


async def _bench_one(args, case, chunk_paths, prefill_qlen):
    """Corps du bench --single : chargement, prefill, decode. Met à jour `case`."""
    n = args.single
    torch.set_default_dtype(torch.float16)
    # Tuilé à CTX positions pour couvrir prefill + decode sans jamais déborder.
    ids, audio, source = load_realistic_inputs(CTX)
    case["input_source"] = source

    # ---------- chargement des assets (chronométré) ----------
    opts = SpecializationOptions.from_preferred_compute_unit_kind(
        ComputeUnitKind.neural_engine())
    t0 = time.perf_counter()
    chunks = []
    table = None
    gather_fns = {}
    for i, path in enumerate(chunk_paths):
        ai = await AIModel.load(path, specialization_options=opts)
        if i == 0:
            table = (await ai.load_function("load_embeddings")(inputs={}, state={}))["embedding_table"]
            for q in sorted({QLEN_DECODE, prefill_qlen}):
                gname = f"gather_embeddings_{q}"
                if gname not in ai.function_names:
                    raise ValueError(
                        f"{gname} absent du premier chunk ; ré-exporte avec "
                        f"--gather-query-lens {QLEN_DECODE},{prefill_qlen}")
                gather_fns[q] = ai.load_function(gname)
        chunks.append(Chunk(ai, CTX, QLEN_DECODE, prefill_qlen))
    lm_ai = await AIModel.load(LM_HEAD, specialization_options=opts)
    lm_fn = lm_ai.load_function("lm_head")
    case["load_seconds"] = time.perf_counter() - t0
    print(f"[single {n}] assets chargés en {case['load_seconds']:.1f}s "
          f"(prefill q{prefill_qlen}, decode q{QLEN_DECODE})", flush=True)

    async def run_chain(batch_ids, offset, qlen):
        """Un batch de qlen tokens à travers les chunks ; retourne out_hidden (NDArray)."""
        pos = np.arange(offset, offset + qlen, dtype=np.uint16)[None, :]
        step = np.array([offset], dtype=np.int32)
        mask = ios_causal_mask(CTX, qlen, offset, dtype=torch.float16).numpy().astype(np.float16)
        g = await gather_fns[qlen](
            inputs={"in_new_token_ids": NDArray(np.array([batch_ids], dtype=np.int32)),
                    "embedding_table": table},
            state={})
        h_np = g["gathered_embeddings"].numpy().astype(np.float32)
        # mécanique HF : inputs_embeds += audio_embeds (tuilés cycliquement)
        h_np = h_np + audio[0, offset:offset + qlen][:, None, :]
        h = NDArray(h_np.astype(np.float16))
        for ch in chunks:
            h = await ch.run(h, pos, step, mask, table, qlen)
        return h

    # ---------- prefill par batches de prefill_qlen ----------
    prompt = ids[:n]
    per_batch = []
    t0 = time.perf_counter()
    offset = 0
    while offset < n:
        if offset + prefill_qlen > CTX:
            raise ValueError(
                f"prefill déborderait le contexte (offset {offset} + q {prefill_qlen} > {CTX})")
        batch = prompt[offset:offset + prefill_qlen]
        batch = batch + [0] * (prefill_qlen - len(batch))  # dummies, comme transcribe_ane
        tb = time.perf_counter()
        await run_chain(batch, offset, prefill_qlen)
        per_batch.append(time.perf_counter() - tb)
        offset += prefill_qlen
    t_prefill = time.perf_counter() - t0
    case["prefill"] = {
        "total_seconds": t_prefill,
        "batches": len(per_batch),
        "per_batch_seconds": per_batch,
        "mean_batch_seconds": sum(per_batch) / len(per_batch),
        "tok_s": n / max(t_prefill, 1e-9),
    }
    print(f"[single {n}] prefill: {t_prefill:.2f}s / {len(per_batch)} batches "
          f"(q{prefill_qlen}, {case['prefill']['tok_s']:.1f} tok/s)", flush=True)

    # ---------- decode q8 glouton ----------
    # Pas fixes (pas d'arrêt anticipé sur EOS) pour mesurer un scaling propre ;
    # la présence d'EOS est simplement enregistrée.
    decode = {"ran": False, "skip_reason": None}
    if args.decode_steps <= 0:
        decode["skip_reason"] = f"--decode-steps {args.decode_steps} : decode désactivé"
    elif n + args.decode_steps > CTX:
        decode["skip_reason"] = (f"n={n} + {args.decode_steps} pas > ctx={CTX} : "
                                 "decode ignoré (ne pas déborder le contexte)")
    else:
        generated = []
        pos = n
        per_pass = []
        t_chain = 0.0
        t_lm = 0.0
        t0 = time.perf_counter()
        while len(generated) < args.decode_steps:
            # re-traitement du batch de 8 contenant la position courante,
            # logits lus à la dernière position réelle (comme transcribe_ane)
            batch_start = ((pos - 1) // QLEN_DECODE) * QLEN_DECODE
            known = prompt + generated
            n_known = pos - batch_start               # positions connues dans le batch (1..8)
            batch = known[batch_start:pos] + [0] * (QLEN_DECODE - n_known)  # dummies
            tp = time.perf_counter()
            tc = time.perf_counter()
            h = await run_chain(batch, batch_start, QLEN_DECODE)
            t_chain += time.perf_counter() - tc
            h_np = h.numpy()
            tl = time.perf_counter()
            lout = await lm_fn(inputs={"hidden": NDArray(h_np)}, state={})
            logits = lout["logits"].numpy()[0, :, 0, :].astype(np.float32)  # [8, vocab]
            t_lm += time.perf_counter() - tl
            next_tok = int(logits[pos - 1 - batch_start].argmax())
            generated.append(next_tok)
            pos += 1
            per_pass.append(time.perf_counter() - tp)
        t_decode = time.perf_counter() - t0
        decode = {
            "ran": True,
            "skip_reason": None,
            "steps": len(generated),
            "passes": len(per_pass),
            "total_seconds": t_decode,
            "per_pass_seconds": per_pass,
            "mean_pass_seconds": sum(per_pass) / len(per_pass),
            "chain_seconds": t_chain,
            "lm_head_seconds": t_lm,
            "tok_s": len(generated) / max(t_decode, 1e-9),
            "generated_ids": generated,
            "eos_encountered": EOS in generated,
        }
        print(f"[single {n}] decode: {t_decode:.2f}s / {len(per_pass)} passes "
              f"({decode['tok_s']:.2f} tok/s, chain {t_chain:.1f}s + lm {t_lm:.1f}s)", flush=True)
    if not decode["ran"]:
        print(f"[single {n}] decode ignoré : {decode['skip_reason']}", flush=True)
    case["decode"] = decode


async def run_single(args):
    """Mode --single N : un cas dans le processus courant, JSON dans cases/case_<N>.json."""
    n = args.single
    cases_dir = args.output_dir / "cases"
    cases_dir.mkdir(parents=True, exist_ok=True)
    t_start = time.perf_counter()
    case = {"n": n, "status": "ok", "ctx": CTX,
            "decode_steps_requested": args.decode_steps}
    try:
        # Garde-fou contexte : au-delà de 512 on marque la limite SANS importer
        # torch/coreai ni charger les assets (cas instantané, pas de crash).
        if n > CTX:
            case.update(status="limit",
                        signature=f"limit:d{args.decode_steps}:ctx{CTX}",
                        reason=f"n={n} > ctx={CTX} : cas non exécuté (limite de contexte)")
        elif n < 1:
            raise ValueError(f"--single doit être >= 1 (reçu {n})")
        else:
            name, chunk_paths, prefill_qlen = resolve_assets(args.prefill_qlen)
            case.update(assets_config=name, prefill_qlen=prefill_qlen,
                        signature=f"{name}:q{prefill_qlen}:d{args.decode_steps}:ctx{CTX}",
                        chunks=[str(p) for p in chunk_paths], lm_head=str(LM_HEAD))
            _import_runtime()
            await _bench_one(args, case, chunk_paths, prefill_qlen)
    except Exception as exc:
        case["status"] = "error"
        case["error"] = f"{type(exc).__name__}: {exc}"
        _finalize_case(case, cases_dir, t_start)
        raise
    _finalize_case(case, cases_dir, t_start)
    print(f"[single {n}] cas écrit : {cases_dir / f'case_{n}.json'} "
          f"(status={case['status']})", flush=True)


# ---------------------------------------------------------------------------
# Mode parent : chaque longueur dans un sous-processus isolé
# ---------------------------------------------------------------------------

def run_parent(args):
    """Mode parent : isole chaque cas dans un sous-processus (contention de crash)."""
    out_dir = args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "logs").mkdir(parents=True, exist_ok=True)
    (out_dir / "cases").mkdir(parents=True, exist_ok=True)
    results_path = out_dir / "results.json"

    name, chunk_paths, prefill_qlen = resolve_assets(args.prefill_qlen)
    lengths = list(dict.fromkeys(args.tokens)) if args.tokens else list(DEFAULT_LENGTHS)
    bad = [n for n in lengths if n < 1]
    if bad:
        raise ValueError(f"longueurs invalides (>= 1 requis) : {bad}")

    signature = f"{name}:q{prefill_qlen}:d{args.decode_steps}:ctx{CTX}"
    config = {
        "assets_config": name,
        "chunks": [str(p.relative_to(ROOT)) for p in chunk_paths],
        "lm_head": str(LM_HEAD.relative_to(ROOT)),
        "prefill_qlen": prefill_qlen,
        "decode_qlen": QLEN_DECODE,
        "decode_steps": args.decode_steps,
        "ctx": CTX,
        "lengths": lengths,
        "input_source": ("tiled_hf" if AUDIO_EMBEDS.exists() and GENERATED_IDS.exists()
                         else "random_fallback"),
        "python": sys.executable,
        "platform": platform.platform(),
        "updated_utc": datetime.now(timezone.utc).isoformat(),
    }

    # Reprise : recharge les cas existants (--skip-existing + historisation des
    # autres configurations, distinguées par leur « signature »).
    cases = []
    if results_path.exists():
        try:
            cases = json.loads(results_path.read_text()).get("cases", [])
        except json.JSONDecodeError:
            print(f"results.json illisible, repart de zéro : {results_path}", flush=True)
            cases = []

    def save():
        _write_json_atomic(results_path, {"config": config, "cases": cases})

    def upsert(case):
        cases[:] = [c for c in cases
                    if not (c.get("n") == case.get("n")
                            and c.get("signature") == case.get("signature"))]
        cases.append(case)

    env = os.environ.copy()
    env["USE_OS_COREAI"] = "1"
    env["PYTHONUNBUFFERED"] = "1"
    env["PATH"] = str(Path(sys.executable).parent) + os.pathsep + env.get("PATH", "")

    for n in lengths:
        # Au-delà du contexte : on marque la limite SANS sous-processus (pas de crash).
        if n > CTX:
            upsert({"n": n, "signature": signature, "status": "limit",
                    "reason": f"n={n} > ctx={CTX} : cas non exécuté (limite de contexte)",
                    "returncode": None, "wall_seconds_parent": None, "timed_out": False})
            save()
            print(f"[parent] n={n} : LIMITE (n > ctx {CTX}), cas marqué sans exécution",
                  flush=True)
            continue
        existing = next((c for c in cases
                         if c.get("n") == n and c.get("signature") == signature), None)
        if args.skip_existing and existing is not None \
                and existing.get("status") in ("ok", "limit"):
            print(f"[parent] n={n} : SKIP (cas « {existing.get('status')} » déjà dans "
                  f"results.json)", flush=True)
            continue

        # Sous-processus isolé : un crash ANE éventuel ne tue pas le parent.
        case_json = out_dir / "cases" / f"case_{n}.json"
        if case_json.exists():
            case_json.unlink()  # évite de lire un JSON périmé si l'enfant crash
        log_path = out_dir / "logs" / f"case_{n}.log"
        cmd = [sys.executable, str(Path(__file__).resolve()),
               "--single", str(n),
               "--output-dir", str(out_dir),
               "--prefill-qlen", str(prefill_qlen),
               "--decode-steps", str(args.decode_steps)]
        print(f"[parent] n={n} : RUN (timeout {args.timeout}s, log {log_path.name})",
              flush=True)
        t0 = time.perf_counter()
        returncode = None
        timed_out = False
        with log_path.open("w") as log:
            try:
                completed = subprocess.run(cmd, cwd=ROOT, env=env, stdout=log,
                                           stderr=subprocess.STDOUT,
                                           timeout=args.timeout, check=False)
                returncode = completed.returncode
            except subprocess.TimeoutExpired:
                timed_out = True
                log.write(f"\nTIMEOUT après {args.timeout} s\n")
        wall = time.perf_counter() - t0

        # L'enfant écrire son JSON à la fin ; s'il a crashé, il n'y en a pas et
        # le returncode/wall parent restent les seules mesures (max RSS absent).
        child = {}
        if case_json.exists():
            try:
                child = json.loads(case_json.read_text())
            except json.JSONDecodeError:
                child = {"error": "JSON enfant illisible"}
        case = {**child, "n": n, "signature": signature}
        case["returncode"] = returncode
        case["wall_seconds_parent"] = wall
        case["timed_out"] = timed_out
        case["log"] = str(log_path.relative_to(out_dir))
        # Statut consolidé : le parent arbitre (timeout / crash) par-dessus l'enfant.
        if timed_out:
            case["status"] = "timeout"
        elif returncode != 0:
            case["status"] = "error"
            case.setdefault("error", f"sous-processus terminé avec returncode {returncode}")
        elif child.get("status") == "ok":
            case["status"] = "ok"
        elif child.get("status") in ("limit", "error"):
            case["status"] = child["status"]
        else:
            case["status"] = "error"
            case.setdefault("error", "returncode 0 mais JSON enfant absent ou incomplet")
        upsert(case)
        save()  # sauvegarde après CHAQUE cas pour reprise
        pre = case.get("prefill") or {}
        dec = case.get("decode") or {}
        parts = [f"[parent] n={n} : status={case['status']} rc={returncode} wall={wall:.1f}s"]
        if pre.get("total_seconds") is not None:
            parts.append(f"prefill={pre['total_seconds']:.2f}s/{pre.get('batches')}b")
        if dec.get("ran"):
            parts.append(f"decode={dec.get('tok_s'):.2f} tok/s")
        elif dec.get("skip_reason"):
            parts.append(f"decode ignoré ({dec['skip_reason']})")
        print(" ".join(parts), flush=True)

    save()
    print("\nRécapitulatif (configuration courante) :", flush=True)
    for c in cases:
        if c.get("signature") != signature:
            continue
        pre = c.get("prefill") or {}
        dec = c.get("decode") or {}
        line = f"  n={c.get('n')} status={c.get('status')}"
        if pre.get("total_seconds") is not None:
            line += f" prefill={pre['total_seconds']:.2f}s ({pre.get('tok_s'):.1f} tok/s)"
        if dec.get("ran"):
            line += f" decode={dec.get('tok_s'):.2f} tok/s"
        elif c.get("reason"):
            line += f" ({c['reason']})"
        print(line, flush=True)
    print(f"Résultats : {results_path}", flush=True)


# ---------------------------------------------------------------------------
# Interface en ligne de commande
# ---------------------------------------------------------------------------

def parse_args(argv=None):
    ap = argparse.ArgumentParser(
        description="Bench de scaling prefill/decode du décodeur pal4 jusqu'au "
                    "contexte 512 (entrées synthétiques tuilées depuis les ground "
                    "truths HF, indépendant de l'encodeur).")
    ap.add_argument("--single", type=int, default=None, metavar="N",
                    help="exécute UN cas de longueur N dans le processus courant "
                         "au lieu du mode parent (usage interne au parent, ou debug)")
    ap.add_argument("--tokens", type=int, nargs="+", default=None,
                    help=f"longueurs de contexte à bencher (défaut : {list(DEFAULT_LENGTHS)}) ; "
                         "au-delà de 512 le cas est marqué « limit » sans exécution")
    ap.add_argument("--prefill-qlen", type=int, choices=PREFILL_QLENS, default=None,
                    help="qlen du prefill (défaut : 64 si les assets pal4-q64 sont "
                         "présents, sinon 8) ; le decode reste en q8 et partage les "
                         "states KV du prefill")
    ap.add_argument("--decode-steps", type=int, default=DEFAULT_DECODE_STEPS,
                    help=f"pas de decode q8 après le prefill (défaut {DEFAULT_DECODE_STEPS}) ; "
                         "ignoré si N + pas > 512 (raison enregistrée dans le cas)")
    ap.add_argument("--output-dir", type=Path,
                    default=ROOT / "benchmarks" / "context_bench",
                    help="répertoire de sortie (results.json, cases/, logs/)")
    ap.add_argument("--timeout", type=int, default=900,
                    help="timeout par sous-processus en secondes (défaut 900)")
    ap.add_argument("--skip-existing", action="store_true",
                    help="ne pas relancer les cas déjà présents dans results.json "
                         "(status ok/limit, même configuration)")
    return ap.parse_args(argv)


def main():
    args = parse_args()
    # Chemin absolu partagé parent/enfant (le sous-processus tourne avec cwd=ROOT).
    args.output_dir = Path(args.output_dir).expanduser().resolve()
    if args.single is not None:
        asyncio.run(run_single(args))
    else:
        run_parent(args)


if __name__ == "__main__":
    main()
