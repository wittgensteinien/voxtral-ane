#!/usr/bin/env python3
"""Validation des clips « long_concatenated » par segmentation réelle.

Pour chaque clip long_concatenated du manifeste source :
  1. Découpe le WAV en segments de --segment-seconds (défaut 12 s) avec
     --overlap-seconds (défaut 2 s) de recouvrement — soit un stride de 10 s,
     ce ne sont PAS des segments de 10 s — dans <segments-dir>/<clip>/segXXX.wav,
     avec métadonnées start/end (secondes et samples) dans
     <segments-dir>/<clip>/segments.json. Découpe par copie d'octets PCM16
     (aucun réencodage, module wave de la stdlib).
  2. Écrit un manifeste dérivé <segments-dir>/manifest.json dont les clips
     « <clip>/segXXX » (kind "segment", wav relatif au manifeste dérivé) sont
     transcrits par eval/ane_batch_validate.py, appelé avec --kind all,
     --encoder assets/ane/encoder3000/encoder.aimodel et --t-mel 3000 par défaut.
  3. Exécute les --configs séquentiellement (défaut pal4) via ane_batch_validate.py.
     --skip-existing assure la reprise : segments déjà transcrits (sauté par
     ane_batch_validate.py) puis clips dont text.txt/timing.json/segments.json
     sont déjà présents (sauté par ce script).
  4. Fusionne les textes de segments en supprimant le recouvrement approximatif
     à chaque jonction — jamais de concaténation naïve silencieuse :
       - comparaison suffixe du texte accumulé / préfixe du nouveau segment sur
         les mots normalisés (minuscules, apostrophe typographique ramenée à ',
         ponctuation de bord retirée, accents conservés) ;
       - pour k de 30 à 1 mots, similarité SequenceMatcher 2*M/(len(a)+len(b))
         entre les k derniers mots accumulés et les k premiers du segment ;
         meilleur k retenu (à score égal, le plus grand k l'emporte) ;
       - jonction fiable si k >= 3 mots ET score >= 0,55 (--fusion-threshold) ;
         les mots originaux (casse, ponctuation) du texte accumulé sont conservés
         dans la zone de recouvrement, seul le suffixe non recouvrant du nouveau
         segment est ajouté ;
       - sinon : concaténation directe + avertissement explicite (segments.json
         et stderr), pour ne jamais perdre de mots silencieusement.
  5. Écrit dans <output-dir>/<config>/<clip>/ :
       - text.txt      texte fusionné (compatible compute_validation_metrics.py) ;
       - timing.json   agrégat : somme des temps segments, wall total, nb de segments ;
       - segments.json découpage (start/end par segment) + scores de fusion.

Sorties brutes des segments (text.txt, timing.json, run.log), produites via
ane_batch_validate.py : <segments-dir>/ane/<config>/<clip>/segXXX/.

Usage (depuis la racine du projet) :
    env/bin/python eval/long_chunk_validate.py --prepare-only
    env/bin/python eval/long_chunk_validate.py --configs pal4 --skip-existing
    python3 eval/long_chunk_validate.py --self-test   # tests synthétiques de fusion
"""
import argparse
import json
import os
import subprocess
import sys
import time
import wave
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from eval.ane_batch_validate import CONFIGS, DEFAULT_PREFILL  # noqa: E402
from tools.paths import validation_dir  # noqa: E402

# Règle de fusion documentée (voir docstring) : une jonction est fiable si le
# meilleur recouvrement porte sur au moins MIN_OVERLAP_WORDS mots ET atteint le
# seuil de similarité FUSION_THRESHOLD ; la recherche est bornée à
# MAX_OVERLAP_WORDS mots. Les constantes et fonctions de fusion sont définies
# dans runtime.fusion (source canonique) et réexportées ici pour compatibilité :
# les appelants historiques les importent depuis eval.long_chunk_validate.
from runtime.fusion import (  # noqa: E402
    FUSION_THRESHOLD,
    MAX_OVERLAP_WORDS,
    MIN_OVERLAP_WORDS,
    find_overlap,
    normalize_word,  # noqa: F401  (réexporté pour compatibilité)
    tokenize,
    word_similarity,  # noqa: F401  (réexporté pour compatibilité)
)


# ---------------------------------------------------------------------------
# Fusion des textes de segments
# ---------------------------------------------------------------------------

def merge_segment_texts(texts, threshold=FUSION_THRESHOLD,
                        min_words=MIN_OVERLAP_WORDS, max_words=MAX_OVERLAP_WORDS):
    """Fusionne les textes de segments dans l'ordre en supprimant le
    recouvrement approximatif à chaque jonction.

    Les mots originaux (casse, ponctuation) du texte accumulé sont conservés
    dans la zone de recouvrement ; seul le suffixe non recouvrant du nouveau
    segment est ajouté. Une jonction sans recouvrement fiable (k < min_words
    ou score < threshold) donne lieu à une concaténation directe TOUJOURS
    signalée dans les avertissements.

    Retourne (texte_fusionné, jonctions, avertissements) ; jonctions[i] décrit
    la jonction avec le segment d'index i+1 (index 0-based dans texts).
    """
    merged_tokens, merged_norms = [], []
    seams, warnings = [], []
    for i, text in enumerate(texts):
        tokens, norms = tokenize(text)
        if i == 0:
            merged_tokens, merged_norms = list(tokens), list(norms)
            continue
        acc_idx = [j for j, n in enumerate(merged_norms) if n]
        seg_idx = [j for j, n in enumerate(norms) if n]
        acc_words = [merged_norms[j] for j in acc_idx]
        seg_words = [norms[j] for j in seg_idx]
        k, score = find_overlap(acc_words, seg_words, max_words)
        reliable = k >= min_words and score >= threshold
        if reliable:
            cut = seg_idx[k - 1] + 1  # premier token après les k mots recouvrants
        else:
            cut = 0
            warnings.append(
                f"segment {i}: recouvrement non fiable (k={k} mots, "
                f"score={score:.3f}, seuil={threshold}, min={min_words} mots) ; "
                f"concaténation directe")
        seams.append({"segment": i, "overlap_words": k,
                      "score": round(score, 4), "reliable": reliable})
        merged_tokens.extend(tokens[cut:])
        merged_norms.extend(norms[cut:])
    return " ".join(merged_tokens), seams, warnings


# ---------------------------------------------------------------------------
# Découpe audio
# ---------------------------------------------------------------------------

def segmentation_plan(duration_seconds, segment_seconds, overlap_seconds):
    """Plan de découpe : segments de segment_seconds au stride
    segment_seconds - overlap_seconds, couvrant [0, duration] ; le dernier
    segment finit exactement à duration et aucun segment n'est redondant.
    Retourne une liste de (start_seconds, end_seconds)."""
    stride = segment_seconds - overlap_seconds
    if segment_seconds <= 0 or stride <= 0:
        raise ValueError("il faut 0 < overlap-seconds < segment-seconds")
    if duration_seconds <= 0:
        raise ValueError("durée audio nulle")
    starts, s = [], 0.0
    while True:
        starts.append(round(s, 6))
        if s + segment_seconds >= duration_seconds:
            break
        s += stride
    return [(st, round(min(st + segment_seconds, duration_seconds), 6))
            for st in starts]


def cut_wav_segments(wav_path, out_dir, segment_seconds, overlap_seconds, expected_sr):
    """Découpe un WAV mono PCM16 en segments par copie d'octets exacte (sans
    réencodage). Retourne (métadonnées des segments, sample_rate, durée)."""
    if not wav_path.exists():
        raise ValueError(f"WAV introuvable : {wav_path}")
    try:
        with wave.open(str(wav_path), "rb") as w:
            nch, sw = w.getnchannels(), w.getsampwidth()
            sr, nframes = w.getframerate(), w.getnframes()
            raw = w.readframes(nframes)
    except wave.Error as e:
        raise ValueError(f"{wav_path}: WAV illisible ({e})") from e
    if nch != 1 or sw != 2:
        raise ValueError(f"{wav_path}: WAV mono PCM 16 bits requis "
                         f"(reçu {nch} canal(aux), {sw * 8} bits)")
    if sr != expected_sr:
        raise ValueError(f"{wav_path}: échantillonnage {sr} Hz inattendu "
                         f"(attendu {expected_sr} Hz)")
    duration = nframes / sr
    plan = segmentation_plan(duration, segment_seconds, overlap_seconds)
    out_dir.mkdir(parents=True, exist_ok=True)
    metas = []
    for i, (start, end) in enumerate(plan):
        s0 = int(round(start * sr))
        s1 = min(int(round(end * sr)), nframes)
        fname = f"seg{i:03d}.wav"
        with wave.open(str(out_dir / fname), "wb") as o:
            o.setnchannels(1)
            o.setsampwidth(2)
            o.setframerate(sr)
            o.writeframes(raw[s0 * 2:s1 * 2])
        metas.append({
            "index": i,
            "file": fname,
            "start_seconds": start,
            "end_seconds": end,
            "duration_seconds": round((s1 - s0) / sr, 6),
            "start_sample": s0,
            "end_sample": s1,
        })
    return metas, sr, duration


# ---------------------------------------------------------------------------
# Préparation : segments WAV + manifeste dérivé pour ane_batch_validate.py
# ---------------------------------------------------------------------------

def prepare_segments(args, manifest, selected, segments_dir):
    """Découpe les clips retenus et écrit le manifeste dérivé.
    Retourne (plans, derived_manifest_path) ; plans[clip] = metas segments."""
    sample_rate = manifest.get("sample_rate", 16000)
    stride = round(args.segment_seconds - args.overlap_seconds, 6)
    plans, derived_clips = {}, {}
    for name, clip in selected:
        wav_path = args.manifest.parent / clip["wav"]
        metas, sr, duration = cut_wav_segments(
            wav_path, segments_dir / name,
            args.segment_seconds, args.overlap_seconds, sample_rate)
        plans[name] = metas
        decoupage = {
            "clip": name,
            "source_wav": str(wav_path),
            "sample_rate": sr,
            "duration_seconds": round(duration, 6),
            "segment_seconds": args.segment_seconds,
            "overlap_seconds": args.overlap_seconds,
            "stride_seconds": stride,
            "segments": metas,
        }
        (segments_dir / name / "segments.json").write_text(
            json.dumps(decoupage, ensure_ascii=False, indent=2), encoding="utf-8")
        for m in metas:
            seg_name = f"{name}/seg{m['index']:03d}"
            derived_clips[seg_name] = {
                "name": seg_name,
                "kind": "segment",
                "parent": name,
                "segment_index": m["index"],
                "start_seconds": m["start_seconds"],
                "end_seconds": m["end_seconds"],
                "duration_seconds": m["duration_seconds"],
                "wav": f"{name}/{m['file']}",
                "source_wav": clip["wav"],
                "license": clip.get("license", manifest.get("license")),
            }
        print(f"  {name}: {duration:.2f} s -> {len(metas)} segments "
              f"({args.segment_seconds:g} s, recouvrement {args.overlap_seconds:g} s, "
              f"stride {stride:g} s) dans {segments_dir / name}", flush=True)
    derived = {
        "sample_rate": sample_rate,
        "source_manifest": str(args.manifest),
        "method": (f"découpe des clips long_concatenated en segments de "
                   f"{args.segment_seconds:g} s avec {args.overlap_seconds:g} s de "
                   f"recouvrement (stride {stride:g} s)"),
        "segment_seconds": args.segment_seconds,
        "overlap_seconds": args.overlap_seconds,
        "stride_seconds": stride,
        "clips": derived_clips,
    }
    segments_dir.mkdir(parents=True, exist_ok=True)
    derived_path = segments_dir / "manifest.json"
    derived_path.write_text(json.dumps(derived, ensure_ascii=False, indent=2),
                            encoding="utf-8")
    return plans, derived_path


# ---------------------------------------------------------------------------
# Transcription ANE via ane_batch_validate.py + lecture des sorties brutes
# ---------------------------------------------------------------------------

def run_ane_batch(args, derived_path, segments_dir, config, clip_name,
                  n_segments, prefill_qlen):
    """Lance eval/ane_batch_validate.py sur les segments d'un clip pour une
    config. Sorties brutes : <segments-dir>/ane/<config>/<clip>/segXXX/."""
    seg_names = [f"{clip_name}/seg{i:03d}" for i in range(n_segments)]
    cmd = [
        sys.executable, "eval/ane_batch_validate.py",
        "--manifest", str(derived_path),
        "--output-dir", str(segments_dir / "ane"),
        "--encoder", str(args.encoder),
        "--t-mel", str(args.t_mel),
        "--configs", config,
        "--kind", "all",
        "--spec-draft", str(args.spec_draft),
        "--prefill-qlen", str(prefill_qlen),
        "--names", *seg_names,
    ]
    if args.skip_existing:
        cmd.append("--skip-existing")
    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    print(f"RUN {config}/{clip_name}: {n_segments} segment(s) via "
          f"ane_batch_validate.py (encoder={args.encoder}, t_mel={args.t_mel}, "
          f"spec_draft={args.spec_draft}, prefill_qlen={prefill_qlen})", flush=True)
    completed = subprocess.run(cmd, cwd=ROOT, env=env, check=False)
    return completed.returncode


def read_segment_outputs(segments_dir, config, clip_name, metas):
    """Lit text.txt/timing.json bruts des segments.
    Retourne (texts, timings, errors) ; texts/timings alignés sur metas si
    errors est vide."""
    texts, timings, errors = [], [], []
    for m in metas:
        raw = segments_dir / "ane" / config / clip_name / f"seg{m['index']:03d}"
        text_path, timing_path = raw / "text.txt", raw / "timing.json"
        if not text_path.exists() or not timing_path.exists():
            errors.append(f"seg{m['index']:03d}: text.txt/timing.json absents "
                          f"dans {raw} (voir run.log)")
            continue
        timing = json.loads(timing_path.read_text(encoding="utf-8"))
        if timing.get("timed_out") or timing.get("returncode") not in (0, None):
            errors.append(f"seg{m['index']:03d}: run en échec "
                          f"(returncode={timing.get('returncode')}, "
                          f"timed_out={timing.get('timed_out')}) ; "
                          f"voir {raw / 'run.log'}")
            continue
        texts.append(text_path.read_text(encoding="utf-8"))
        timings.append(timing)
    return texts, timings, errors


# ---------------------------------------------------------------------------
# Tests synthétiques de la fonction de fusion (aucun audio, aucun modèle)
# ---------------------------------------------------------------------------

def run_self_test():
    print("Self-test de la fusion de segments (synthétique, sans audio ni modèle) :")
    failures = []

    def check(name, ok, detail=""):
        line = f"  [{'OK' if ok else 'FAIL'}] {name}"
        if not ok and detail:
            line += f" -- {detail}"
        print(line)
        if not ok:
            failures.append(name)

    # 1. recouvrement exact
    s1 = "un deux trois quatre cinq six sept"
    s2 = "cinq six sept huit neuf dix"
    merged, seams, warnings = merge_segment_texts([s1, s2])
    check("recouvrement exact : texte fusionné",
          merged == "un deux trois quatre cinq six sept huit neuf dix", merged)
    check("recouvrement exact : k=3, score=1.0, fiable",
          seams[0]["overlap_words"] == 3 and seams[0]["score"] == 1.0
          and seams[0]["reliable"], str(seams[0]))
    check("recouvrement exact : aucun avertissement", not warnings, str(warnings))

    # 2. recouvrement approximatif (une substitution dans la zone de recouvrement)
    s1 = "alpha bravo charlie delta echo foxtrot golf hotel"
    s2 = "echo foxtrot xray hotel india juliet kilo lima"
    merged, seams, warnings = merge_segment_texts([s1, s2])
    check("recouvrement approximatif : texte fusionné",
          merged == "alpha bravo charlie delta echo foxtrot golf hotel "
                    "india juliet kilo lima", merged)
    check("recouvrement approximatif : k=4, score=0.75, fiable",
          seams[0]["overlap_words"] == 4 and abs(seams[0]["score"] - 0.75) < 1e-9
          and seams[0]["reliable"], str(seams[0]))
    check("recouvrement approximatif : mot substitué écarté, mots originaux préservés",
          "xray" not in merged.split() and merged.split().count("golf") == 1, merged)

    # 3. normalisation casse/ponctuation ; mots originaux préservés dans la sortie
    s1 = "Voici le Nouveau Système."
    s2 = "le nouveau système est prêt"
    merged, seams, warnings = merge_segment_texts([s1, s2])
    check("casse/ponctuation : texte fusionné",
          merged == "Voici le Nouveau Système. est prêt", merged)
    check("casse/ponctuation : k=3, score=1.0, fiable",
          seams[0]["overlap_words"] == 3 and seams[0]["score"] == 1.0
          and seams[0]["reliable"], str(seams[0]))

    # 4. chaîne de trois segments
    s1 = "the sun rises over the green hills"
    s2 = "the green hills are calm in spring"
    s3 = "calm in spring the flowers bloom"
    merged, seams, warnings = merge_segment_texts([s1, s2, s3])
    check("chaîne de 3 segments : texte fusionné",
          merged == "the sun rises over the green hills are calm in spring "
                    "the flowers bloom", merged)
    check("chaîne de 3 segments : 2 jonctions fiables",
          len(seams) == 2 and all(s["reliable"] for s in seams), str(seams))

    # 5. aucun recouvrement fiable -> concaténation directe signalée
    merged, seams, warnings = merge_segment_texts(["alpha bravo charlie delta",
                                                   "one two three four"])
    check("sans recouvrement : concaténation directe",
          merged == "alpha bravo charlie delta one two three four", merged)
    check("sans recouvrement : jonction non fiable + avertissement",
          not seams[0]["reliable"] and len(warnings) == 1, str((seams, warnings)))

    # 6. segment vide
    merged, seams, warnings = merge_segment_texts(["alpha bravo", "", "charlie delta"])
    check("segment vide : pas de crash, jonctions signalées",
          merged == "alpha bravo charlie delta" and len(seams) == 2
          and all(not s["reliable"] for s in seams) and len(warnings) == 2,
          str((merged, seams, warnings)))

    # 7. seuil de similarité respecté (même entrée qu'au test 2, seuil 0.9)
    s1 = "alpha bravo charlie delta echo foxtrot golf hotel"
    s2 = "echo foxtrot xray hotel india juliet kilo lima"
    merged, seams, warnings = merge_segment_texts([s1, s2], threshold=0.9)
    check("seuil : score 0.75 < 0.9 -> jonction non fiable, concaténation signalée",
          not seams[0]["reliable"] and len(warnings) == 1 and merged == s1 + " " + s2,
          str((seams[0], merged)))

    if failures:
        print(f"Self-test : {len(failures)} échec(s) : {failures}")
        return 1
    print("Self-test : tous les tests passent.")
    return 0


# ---------------------------------------------------------------------------
# Programme principal
# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(
        description="Validation des clips long_concatenated par segmentation "
                    "réelle (défaut 12 s / recouvrement 2 s), transcription ANE "
                    "via ane_batch_validate.py, puis fusion des textes de segments.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("--manifest", type=Path,
                    default=validation_dir() / "manifest.json",
                    help="manifeste de validation source")
    ap.add_argument("--output-dir", type=Path,
                    default=validation_dir() / "ane",
                    help="racine des résultats fusionnés <output-dir>/<config>/<clip>/ "
                         "(même défaut que ane_batch_validate.py)")
    ap.add_argument("--segments-dir", type=Path, default=None,
                    help="segments WAV + manifeste dérivé "
                         "(défaut: <manifest.parent>/segments)")
    ap.add_argument("--configs", nargs="+", choices=tuple(CONFIGS), default=["pal4"],
                    help="configs ANE exécutées séquentiellement")
    ap.add_argument("--names", nargs="*", default=None,
                    help="ne traiter que ces clips long_concatenated")
    ap.add_argument("--segment-seconds", type=float, default=12.0,
                    help="durée d'un segment")
    ap.add_argument("--overlap-seconds", type=float, default=2.0,
                    help="recouvrement entre segments consecutifs")
    ap.add_argument("--encoder", type=Path,
                    default=Path("assets/ane/encoder3000/encoder.aimodel"),
                    help="asset encodeur ANE transmis à ane_batch_validate.py")
    ap.add_argument("--t-mel", type=int, default=3000,
                    help="frames mel de l'encodeur (--t-mel d'ane_batch_validate.py)")
    ap.add_argument("--spec-draft", type=int, default=32,
                    help="token de draft spéculatif (-1 = désactivé)")
    ap.add_argument("--prefill-qlen", type=int, choices=(8, 16, 64), default=None,
                    help="qlen de prefill (défaut: valeur par config d'ane_batch_validate.py)")
    ap.add_argument("--fusion-threshold", type=float, default=FUSION_THRESHOLD,
                    help="seuil de similarité pour un recouvrement fiable "
                         f"(min {MIN_OVERLAP_WORDS} mots, max {MAX_OVERLAP_WORDS} mots)")
    ap.add_argument("--skip-existing", action="store_true",
                    help="reprise : saute les segments déjà transcrits et les clips "
                         "dont la fusion est déjà présente")
    ap.add_argument("--prepare-only", action="store_true",
                    help="génère les segments + le manifeste dérivé sans lancer l'ANE")
    ap.add_argument("--self-test", action="store_true",
                    help="tests synthétiques de la fonction de fusion "
                         "(sans audio ni modèle)")
    args = ap.parse_args()

    if args.self_test:
        return run_self_test()

    if not (0 < args.overlap_seconds < args.segment_seconds):
        ap.error("il faut 0 < --overlap-seconds < --segment-seconds")
    if not (0.0 <= args.fusion_threshold <= 1.0):
        ap.error("--fusion-threshold doit être dans [0, 1]")

    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    segments_dir = args.segments_dir or (args.manifest.parent / "segments")
    selected = [(name, clip) for name, clip in manifest["clips"].items()
                if clip.get("kind") == "long_concatenated"
                and (args.names is None or name in args.names)]
    if not selected:
        raise ValueError("aucun clip long_concatenated sélectionné dans le manifeste")

    print(f"Préparation des segments dans {segments_dir} ...", flush=True)
    plans, derived_path = prepare_segments(args, manifest, selected, segments_dir)
    total_seg = sum(len(m) for m in plans.values())
    print(f"Manifeste dérivé : {derived_path} ({total_seg} segments)", flush=True)
    if args.prepare_only:
        return 0

    errors = []
    for config in args.configs:
        prefill_qlen = args.prefill_qlen or DEFAULT_PREFILL[config]
        for name, clip in selected:
            out_clip = args.output_dir / config / name
            done = [out_clip / f for f in ("text.txt", "timing.json", "segments.json")]
            if args.skip_existing and all(p.exists() for p in done):
                print(f"SKIP {config}/{name} (fusion déjà présente dans {out_clip})",
                      flush=True)
                continue
            t0 = time.perf_counter()
            rc = run_ane_batch(args, derived_path, segments_dir, config, name,
                               len(plans[name]), prefill_qlen)
            if rc != 0:
                errors.append(f"{config}/{name}: ane_batch_validate.py a échoué (rc={rc})")
                print(f"ERREUR {config}/{name}: ane_batch_validate.py rc={rc}", flush=True)
                continue
            texts, timings, seg_errors = read_segment_outputs(
                segments_dir, config, name, plans[name])
            if seg_errors:
                errors.extend(f"{config}/{name}: {e}" for e in seg_errors)
                for e in seg_errors:
                    print(f"ERREUR {config}/{name} {e}", flush=True)
                continue
            t_f0 = time.perf_counter()
            merged_text, seams, warnings = merge_segment_texts(
                texts, threshold=args.fusion_threshold)
            fusion_s = time.perf_counter() - t_f0
            for w in warnings:
                print(f"WARN {config}/{name}: {w}", flush=True)
            wall_total = time.perf_counter() - t0

            out_clip.mkdir(parents=True, exist_ok=True)
            (out_clip / "text.txt").write_text(merged_text, encoding="utf-8")
            n = len(plans[name])
            timing_agg = {
                "config": config,
                "clip": name,
                "kind": "long_concatenated",
                "segmented": True,
                "n_segments": n,
                "audio_seconds": plans[name][-1]["end_seconds"],
                "segment_seconds": args.segment_seconds,
                "overlap_seconds": args.overlap_seconds,
                "stride_seconds": round(args.segment_seconds - args.overlap_seconds, 6),
                "encoder": str(args.encoder),
                "t_mel": args.t_mel,
                "spec_draft": args.spec_draft,
                "prefill_qlen": prefill_qlen,
                "sum_segment_total_seconds": round(
                    sum(t.get("total_seconds", 0.0) for t in timings), 3),
                "sum_segment_wall_seconds": round(
                    sum(t.get("wall_seconds", 0.0) for t in timings), 3),
                "total_seconds": round(sum(t.get("total_seconds", 0.0) for t in timings), 3),
                "wall_seconds": round(wall_total, 3),
                "wall_total_seconds": round(wall_total, 3),
                "prefill_seconds": round(sum(t.get("prefill_seconds", 0.0) for t in timings), 3),
                "decode_seconds": round(sum(t.get("decode_seconds", 0.0) for t in timings), 3),
                "encoder_seconds": round(sum(t.get("encoder_seconds", 0.0) for t in timings), 3),
                "asset_load_seconds": round(sum(t.get("asset_load_seconds", 0.0) for t in timings), 3),
                "generated_tokens": sum(t.get("generated_tokens", 0) for t in timings),
                "passes": sum(t.get("passes", 0) for t in timings),
                "decode_tokens_per_second": (
                    sum(t.get("generated_tokens", 0) for t in timings)
                    / sum(t.get("decode_seconds", 0.0) for t in timings)
                    if sum(t.get("decode_seconds", 0.0) for t in timings) > 0 else None
                ),
                "returncode": 0,
                "timed_out": False,
                "fusion_seconds": round(fusion_s, 4),
                "merged_words": len(merged_text.split()),
                # Une fusion avec avertissements est une concaténation directe :
                # le texte peut dupliquer ou perdre des mots aux coutures. On le
                # signale dans le timing pour que les métriques ne soient pas
                # interprétées comme une mesure de qualité du modèle.
                "fusion_reliable": not warnings,
                "fusion_warnings": warnings,
                "fusion_seams": seams,
            }
            (out_clip / "timing.json").write_text(
                json.dumps(timing_agg, ensure_ascii=False, indent=2), encoding="utf-8")
            segments_doc = {
                "clip": name,
                "config": config,
                "source_wav": clip["wav"],
                "segment_seconds": args.segment_seconds,
                "overlap_seconds": args.overlap_seconds,
                "stride_seconds": round(args.segment_seconds - args.overlap_seconds, 6),
                "segments": [
                    {**m,
                     "name": f"{name}/seg{m['index']:03d}",
                     "text_words": len(texts[i].split()),
                     "total_seconds": timings[i].get("total_seconds"),
                     "wall_seconds": timings[i].get("wall_seconds"),
                     "returncode": timings[i].get("returncode")}
                    for i, m in enumerate(plans[name])
                ],
                "fusion": {
                    "method": "meilleur recouvrement suffixe(texte accumulé)/"
                              "prefixe(segment) sur mots normalisés, similarité "
                              "SequenceMatcher, k de 30 à 1 mots",
                    "threshold": args.fusion_threshold,
                    "min_overlap_words": MIN_OVERLAP_WORDS,
                    "max_overlap_words": MAX_OVERLAP_WORDS,
                    "seams": seams,
                    "warnings": warnings,
                },
                "merged_words": len(merged_text.split()),
            }
            (out_clip / "segments.json").write_text(
                json.dumps(segments_doc, ensure_ascii=False, indent=2), encoding="utf-8")
            state = "OK" if not warnings else "FUSION NON FIABLE"
            print(f"{state} {config}/{name}: {n} segments fusionnés en {wall_total:.1f} s "
                  f"-> {out_clip / 'text.txt'}", flush=True)
            if warnings:
                print(f"  /!\\ {len(warnings)} couture(s) non fiable(s) : le WER de ce clip "
                      "mesure la fusion, pas le modèle. Préférer le direct ou revoir le "
                      "découpage.", flush=True)
            print(f"  texte: {merged_text[:160]}", flush=True)

    if errors:
        print(f"\n{len(errors)} erreur(s) :", file=sys.stderr)
        for e in errors:
            print(f"  - {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
