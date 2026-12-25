#!/usr/bin/env python3
"""Calcule les métriques WER/CER d'une campagne de validation Voxtral (ANE vs HF).

Entrées :
  - le manifeste de eval/prepare_validation_audio.py (clips : transcript,
    kind, wav, duration_seconds) ;
  - les références HF : <hf-dir>/<clip>/hf_text.txt (+ timing.json,
    hf_generated_ids.json) ;
  - les sorties ANE : <ane-dir>/<config>/<clip>/text.txt, generated_ids.json,
    timing.json (le runner eval/ane_batch_validate.py y ajoute wall_seconds,
    returncode, timed_out).

Sorties dans --output-dir : metrics.json (données complètes) et metrics.md
(rapport lisible en français). Stdlib uniquement. Les clips, références ou
configs manquants sont signalés (champ « present », listes de clips manquants,
avertissements) sans interrompre le rapport.

Usage (depuis la racine du projet) :
    python3 eval/compute_validation_metrics.py \
        --output-dir benchmarks/validation

Par défaut, --manifest/--hf-dir/--ane-dir sont lus sous tools.paths.validation_dir()
(variable VOXTRAL_VALIDATION_DIR, sinon <work_dir>/voxtral-validation) :
manifest.json, hf-mps et ane.
"""

import argparse
import json
import statistics
import sys
import unicodedata
from datetime import datetime, timezone
from itertools import combinations
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.paths import validation_dir  # noqa: E402

EOS_ID = 2  # token de fin de séquence du pipeline (cf. runtime/transcribe_ane.py)

# Apostrophes typographiques et variantes : ' ` ´ ‘ ’ ′ ‵ ʼ ＇
APOSTROPHES = frozenset("'`" + "´‘’′‵ʼ＇")


# ---------------------------------------------------------------------------
# Normalisation et distances
# ---------------------------------------------------------------------------

def display_path(value):
    """Chemin affichable sans révéler le répertoire personnel de l'opérateur."""
    text = str(value)
    home = str(Path.home())
    if home and home in text:
        text = text.replace(home, "~")
    return text


def normalize_text(text):
    """Normalise un texte : NFKC, minuscules, apostrophes/ponctuation → espace.

    Les variantes d'apostrophe et tout caractère de catégorie Unicode P*
    (ponctuation) sont remplacés par une espace, puis les espaces sont
    compactées. Exemple : « L’ÉCOLE, c’est ﬁni ! » → « l école c est fini ».
    """
    if not text:
        return ""
    text = unicodedata.normalize("NFKC", text).lower()
    out = []
    for ch in text:
        if ch in APOSTROPHES or unicodedata.category(ch).startswith("P"):
            out.append(" ")
        else:
            out.append(ch)
    return " ".join("".join(out).split())


def levenshtein(a, b):
    """Distance de Levenshtein entre deux séquences (chaînes ou listes)."""
    if a == b:
        return 0
    if len(b) > len(a):
        a, b = b, a  # b plus courte : mémoire O(len(b))
    previous = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        current = [i]
        for j, cb in enumerate(b, 1):
            current.append(min(
                previous[j] + 1,               # suppression
                current[j - 1] + 1,            # insertion
                previous[j - 1] + (ca != cb),  # substitution
            ))
        previous = current
    return previous[-1]


def word_error_rate(ref_norm, hyp_norm):
    """WER = Levenshtein(mots) / nb de mots de référence ; None si référence vide."""
    ref, hyp = ref_norm.split(), hyp_norm.split()
    if not ref:
        return 0.0 if not hyp else None
    return levenshtein(ref, hyp) / len(ref)


def char_error_rate(ref_norm, hyp_norm):
    """CER = Levenshtein(caractères hors espaces) / nb de caractères de référence."""
    ref = ref_norm.replace(" ", "")
    hyp = hyp_norm.replace(" ", "")
    if not ref:
        return 0.0 if not hyp else None
    return levenshtein(ref, hyp) / len(ref)


def rate_metrics(ref_norm, hyp_norm):
    """WER/CER/correspondance exacte d'une hypothèse normalisée vs une référence.

    Les deux textes sont déjà normalisés ; ref_norm ou hyp_norm peut être None
    (donnée absente) auquel cas les métriques valent None.
    """
    if ref_norm is None or hyp_norm is None:
        return {"wer": None, "cer": None, "exact_match": None}
    return {
        "wer": word_error_rate(ref_norm, hyp_norm),
        "cer": char_error_rate(ref_norm, hyp_norm),
        "exact_match": (hyp_norm == ref_norm) if ref_norm else None,
    }


# ---------------------------------------------------------------------------
# Comparaison des IDs générés
# ---------------------------------------------------------------------------

def compare_ids(ane_ids, hf_ids, hf_prompt_tokens=None):
    """Compare les IDs générés ANE à ceux de la référence HF.

    model.generate (HF) renvoie prompt + tokens générés : le prompt est retiré
    quand hf_prompt_tokens est connu. Une variante ignorant l'EOS final est
    aussi rapportée, car les deux pipelines ne le traitent pas pareil.
    """
    if not ane_ids or not hf_ids:
        return None
    hf_new = list(hf_ids)
    if isinstance(hf_prompt_tokens, (int, float)) and not isinstance(hf_prompt_tokens, bool):
        cut = int(hf_prompt_tokens)
        if 0 <= cut <= len(hf_new):
            hf_new = hf_new[cut:]
    ane = list(ane_ids)

    def strip_eos(seq):
        return seq[:-1] if seq and seq[-1] == EOS_ID else seq

    common = 0
    for x, y in zip(ane, hf_new):
        if x != y:
            break
        common += 1
    return {
        "n_ane": len(ane),
        "n_hf_new": len(hf_new),
        "equal": ane == hf_new,
        "equal_strip_eos": strip_eos(ane) == strip_eos(hf_new),
        "common_prefix": common,
        "first_divergence": None if ane == hf_new else common,
    }


# ---------------------------------------------------------------------------
# Lectures tolérantes aux fichiers manquants ou invalides
# ---------------------------------------------------------------------------

def _num(value):
    """Retourne value si c'est un nombre (hors booléen), sinon None."""
    if isinstance(value, bool):
        return None
    return value if isinstance(value, (int, float)) else None


def load_json(path, warnings, label):
    try:
        text = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return None
    except OSError as exc:
        warnings.append(f"{label} : lecture impossible ({path}) : {exc}")
        return None
    try:
        return json.loads(text)
    except ValueError as exc:
        warnings.append(f"{label} : JSON invalide ({path}) : {exc}")
        return None


def load_text(path, warnings, label):
    try:
        return path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return None
    except (OSError, UnicodeDecodeError) as exc:
        warnings.append(f"{label} : lecture impossible ({path}) : {exc}")
        return None


def load_ids(path, warnings, label):
    data = load_json(path, warnings, label)
    if data is None:
        return None
    if isinstance(data, list) and all(isinstance(x, int) and not isinstance(x, bool) for x in data):
        return data
    warnings.append(f"{label} : format d'IDs inattendu ({path}), ignoré")
    return None


# ---------------------------------------------------------------------------
# Vues de timing harmonisées HF / ANE
# ---------------------------------------------------------------------------

def hf_timing_view(timing, audio_fallback):
    """Extrait total, tok/s, prefill, wall et RTF d'un timing HF."""
    if not isinstance(timing, dict):
        return None
    audio_s = _num(timing.get("audio_seconds")) or audio_fallback
    total = _num(timing.get("generate_seconds")) or _num(timing.get("total_seconds"))
    wall = _num(timing.get("wall_seconds"))
    n_ids = timing.get("generated_ids")
    if isinstance(n_ids, list):
        n_ids = len(n_ids)
    n_ids = _num(n_ids)
    prompt = _num(timing.get("prompt_tokens"))
    generated = None
    if n_ids is not None:
        # generated_ids compte prompt + tokens générés chez HF.
        generated = max(n_ids - prompt, 0) if prompt is not None else n_ids
    tok_s = generated / total if (generated and total) else None
    rtf_base = wall if wall is not None else total
    return {
        "audio_seconds": audio_s,
        "total_seconds": total,
        "wall_seconds": wall,
        "prefill_seconds": _num(timing.get("prefill_seconds")),
        "decode_seconds": _num(timing.get("decode_seconds")),
        "generated_tokens": generated,
        "decode_tokens_per_second": tok_s,
        "rtf": rtf_base / audio_s if (rtf_base is not None and audio_s) else None,
    }


def ane_timing_view(timing, audio_fallback):
    """Extrait total, tok/s de décodage, prefill, wall et RTF d'un timing ANE."""
    if not isinstance(timing, dict):
        return None
    audio_s = _num(timing.get("audio_seconds")) or audio_fallback
    total = _num(timing.get("total_seconds"))
    wall = _num(timing.get("wall_seconds"))
    decode_s = _num(timing.get("decode_seconds"))
    generated = _num(timing.get("generated_tokens"))
    tok_s = _num(timing.get("decode_tokens_per_second"))
    if tok_s is None and generated and decode_s:
        tok_s = generated / decode_s
    rtf_wall = wall / audio_s if (wall is not None and audio_s) else None
    rtf_total = total / audio_s if (total is not None and audio_s) else None
    return {
        "audio_seconds": audio_s,
        "total_seconds": total,
        "wall_seconds": wall,
        "prefill_seconds": _num(timing.get("prefill_seconds")),
        "decode_seconds": decode_s,
        "encoder_seconds": _num(timing.get("encoder_seconds")),
        "asset_load_seconds": _num(timing.get("asset_load_seconds")),
        "generated_tokens": generated,
        "decode_tokens_per_second": tok_s,
        "rtf": rtf_wall if rtf_wall is not None else rtf_total,
        "rtf_wall": rtf_wall,
        "rtf_total": rtf_total,
        "returncode": timing.get("returncode"),
        "timed_out": timing.get("timed_out"),
    }


# ---------------------------------------------------------------------------
# Agrégation
# ---------------------------------------------------------------------------

def _agg(values):
    """Moyenne/médiane sur les valeurs non None."""
    vals = [v for v in values if v is not None]
    if not vals:
        return {"n": 0, "mean": None, "median": None}
    return {"n": len(vals), "mean": statistics.fmean(vals), "median": statistics.median(vals)}


def _rate(values):
    """Taux de vrai sur les booléens non None."""
    vals = [v for v in values if v is not None]
    if not vals:
        return {"n": 0, "rate": None}
    return {"n": len(vals), "rate": statistics.fmean(1.0 if v else 0.0 for v in vals)}


# ---------------------------------------------------------------------------
# Construction du rapport
# ---------------------------------------------------------------------------

def build_report(manifest_path, hf_dir, ane_dir):
    warnings = []
    manifest = load_json(manifest_path, warnings, "manifeste")
    if not isinstance(manifest, dict):
        for warning in warnings:
            print(f"  ! {warning}", file=sys.stderr)
        print(f"ERREUR : manifeste illisible ou invalide : {manifest_path}", file=sys.stderr)
        raise SystemExit(2)

    clips_raw = manifest.get("clips")
    if isinstance(clips_raw, list):
        clips = {c.get("name"): c for c in clips_raw
                 if isinstance(c, dict) and c.get("name")}
    elif isinstance(clips_raw, dict):
        clips = clips_raw
    else:
        print(f"ERREUR : manifeste sans section « clips » exploitable : {manifest_path}",
              file=sys.stderr)
        raise SystemExit(2)

    if ane_dir.is_dir():
        configs = sorted(p.name for p in ane_dir.iterdir() if p.is_dir())
    else:
        configs = []
        warnings.append(f"Répertoire ANE absent : {ane_dir} (métriques ANE ignorées)")
    if not hf_dir.is_dir():
        warnings.append(f"Répertoire HF absent : {hf_dir} (références HF ignorées)")

    report_clips = {}
    for name in sorted(clips):
        clip = clips[name]
        if not isinstance(clip, dict):
            warnings.append(f"Clip « {name} » : entrée de manifeste invalide, ignorée")
            continue
        kind = clip.get("kind")
        duration = _num(clip.get("duration_seconds"))
        transcript = clip.get("transcript")
        if isinstance(transcript, str) and transcript.strip():
            truth_norm = normalize_text(transcript)
        else:
            truth_norm = None
            warnings.append(f"Clip « {name} » : pas de transcription ground truth dans le manifeste")
        entry = {
            "kind": kind,
            "duration_seconds": duration,
            "transcript": transcript,
            "transcript_normalized": truth_norm,
            "hf": {"present": False},
            "ane": {},
        }

        # --- référence HF du clip ---
        hf_norm = None
        hf_ids = None
        hf_prompt_tokens = None
        if hf_dir.is_dir():
            hf_clip = hf_dir / name
            hf_text = None
            for candidate in ("hf_text.txt", "text.txt"):
                hf_text = load_text(hf_clip / candidate, warnings, f"HF/{name}")
                if hf_text is not None:
                    break
            hf_timing = load_json(hf_clip / "timing.json", warnings, f"HF/{name}")
            hf_ids = load_ids(hf_clip / "hf_generated_ids.json", warnings, f"HF/{name}")
            if hf_ids is None:
                hf_ids = load_ids(hf_clip / "generated_ids.json", warnings, f"HF/{name}")
            if isinstance(hf_timing, dict):
                hf_prompt_tokens = _num(hf_timing.get("prompt_tokens"))
            if hf_text is not None:
                hf_norm = normalize_text(hf_text)
                entry["hf"] = {
                    "present": True,
                    "text": hf_text,
                    "normalized": hf_norm,
                    "vs_truth": rate_metrics(truth_norm, hf_norm),
                    "timing": hf_timing_view(hf_timing, duration),
                }
            elif hf_timing is not None or hf_ids is not None:
                entry["hf"] = {"present": False, "timing": hf_timing_view(hf_timing, duration)}
                warnings.append(
                    f"Clip « {name} » : référence HF sans hf_text.txt "
                    "(timing/IDs seuls, métriques de texte ignorées)")

        # --- sorties ANE du clip, par config ---
        ids_by_config = {}
        norm_by_config = {}
        for config in configs:
            cfg_clip = ane_dir / config / name
            text = load_text(cfg_clip / "text.txt", warnings, f"ANE/{config}/{name}")
            timing = load_json(cfg_clip / "timing.json", warnings, f"ANE/{config}/{name}")
            ids = load_ids(cfg_clip / "generated_ids.json", warnings, f"ANE/{config}/{name}")
            if text is None and timing is None and ids is None:
                entry["ane"][config] = {"present": False}
                continue
            norm = normalize_text(text) if text is not None else None
            ids_by_config[config] = ids
            norm_by_config[config] = norm
            entry["ane"][config] = {
                "present": text is not None,
                "text": text,
                "normalized": norm,
                "vs_truth": rate_metrics(truth_norm, norm),
                "vs_hf": rate_metrics(hf_norm, norm),
                "timing": ane_timing_view(timing, duration),
                "ids_vs_hf": compare_ids(ids, hf_ids, hf_prompt_tokens),
            }
            if text is None:
                warnings.append(
                    f"Clip « {name} » / config « {config} » : pas de text.txt (run incomplet ?)")

        # --- comparaison croisée des IDs entre configs (ex. pal4 vs fp16) ---
        cross = {}
        comparable = [c for c in configs if ids_by_config.get(c)]
        for ca, cb in combinations(comparable, 2):
            a, b = ids_by_config[ca], ids_by_config[cb]
            common = 0
            for x, y in zip(a, b):
                if x != y:
                    break
                common += 1
            na, nb = norm_by_config.get(ca), norm_by_config.get(cb)
            cross[f"{ca}_vs_{cb}"] = {
                "ids_equal": a == b,
                "n_a": len(a),
                "n_b": len(b),
                "common_prefix": common,
                "first_divergence": None if a == b else common,
                "text_normalized_equal": na is not None and na == nb,
            }
        if cross:
            entry["ids_cross_config"] = cross

        report_clips[name] = entry

    # --- agrégats ---
    aggregate = {}
    hf_present = [(n, e["hf"]) for n, e in report_clips.items() if e["hf"].get("present")]
    aggregate["hf"] = {
        "n_clips_present": len(hf_present),
        "n_clips_missing": len(report_clips) - len(hf_present),
        "wer_vs_truth": _agg([h["vs_truth"]["wer"] for _, h in hf_present]),
        "cer_vs_truth": _agg([h["vs_truth"]["cer"] for _, h in hf_present]),
        "exact_match_truth": _rate([h["vs_truth"]["exact_match"] for _, h in hf_present]),
        "decode_tokens_per_second": _agg(
            [(h.get("timing") or {}).get("decode_tokens_per_second") for _, h in hf_present]),
        "total_seconds": _agg(
            [(h.get("timing") or {}).get("total_seconds") for _, h in hf_present]),
        "rtf": _agg([(h.get("timing") or {}).get("rtf") for _, h in hf_present]),
    }
    for config in configs:
        present, missing = [], []
        for clip_name, e in report_clips.items():
            src = e["ane"].get(config)
            if src and src.get("present"):
                present.append((clip_name, src))
            else:
                missing.append(clip_name)
        aggregate[config] = {
            "n_clips_present": len(present),
            "n_clips_missing": len(missing),
            "missing_clips": missing,
            "wer_vs_truth": _agg([s["vs_truth"]["wer"] for _, s in present]),
            "cer_vs_truth": _agg([s["vs_truth"]["cer"] for _, s in present]),
            "wer_vs_hf": _agg([s["vs_hf"]["wer"] for _, s in present]),
            "cer_vs_hf": _agg([s["vs_hf"]["cer"] for _, s in present]),
            "exact_match_truth": _rate([s["vs_truth"]["exact_match"] for _, s in present]),
            "exact_match_hf": _rate([s["vs_hf"]["exact_match"] for _, s in present]),
            "decode_tokens_per_second": _agg(
                [(s.get("timing") or {}).get("decode_tokens_per_second") for _, s in present]),
            "prefill_seconds": _agg(
                [(s.get("timing") or {}).get("prefill_seconds") for _, s in present]),
            "total_seconds": _agg(
                [(s.get("timing") or {}).get("total_seconds") for _, s in present]),
            "wall_seconds": _agg(
                [(s.get("timing") or {}).get("wall_seconds") for _, s in present]),
            "rtf": _agg([(s.get("timing") or {}).get("rtf") for _, s in present]),
        }

    by_kind = {}
    kinds = sorted({e.get("kind") for e in report_clips.values() if e.get("kind")})
    for kind in kinds:
        names = [n for n, e in report_clips.items() if e.get("kind") == kind]
        kind_entry = {"n_clips": len(names)}
        hf_kind = [report_clips[n]["hf"] for n in names if report_clips[n]["hf"].get("present")]
        kind_entry["hf"] = {
            "n_clips_present": len(hf_kind),
            "wer_vs_truth": _agg([h["vs_truth"]["wer"] for h in hf_kind]),
            "cer_vs_truth": _agg([h["vs_truth"]["cer"] for h in hf_kind]),
        }
        for config in configs:
            srcs = [report_clips[n]["ane"].get(config) for n in names]
            pres = [s for s in srcs if s and s.get("present")]
            kind_entry[config] = {
                "n_clips_present": len(pres),
                "wer_vs_truth": _agg([s["vs_truth"]["wer"] for s in pres]),
                "cer_vs_truth": _agg([s["vs_truth"]["cer"] for s in pres]),
            }
        by_kind[kind] = kind_entry

    return {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "inputs": {
            "manifest": display_path(manifest_path),
            "hf_dir": display_path(hf_dir),
            "ane_dir": display_path(ane_dir),
        },
        "normalization": ("NFKC, minuscules, apostrophes et ponctuation (catégories Unicode P*) "
                          "remplacées par une espace, espaces compactées ; CER calculé sans les espaces"),
        "eos_id": EOS_ID,
        "n_clips": len(report_clips),
        "configs": configs,
        "clips": report_clips,
        "aggregate": aggregate,
        "by_kind": by_kind,
        "warnings": warnings,
    }


# ---------------------------------------------------------------------------
# Rendu Markdown (français)
# ---------------------------------------------------------------------------

def _fmt(value, nd=2, pct=False):
    if value is None:
        return "—"
    if pct:
        return f"{value * 100:.{nd}f} %"
    return f"{value:.{nd}f}"


def _bool(value):
    if value is None:
        return "—"
    return "oui" if value else "non"


def _cell(text, limit=90):
    if text is None:
        return "—"
    text = " ".join(str(text).split())
    if len(text) > limit:
        text = text[: limit - 1] + "…"
    return text.replace("|", "\\|")


def _ids_cell(comp):
    if comp is None:
        return "—"
    if comp.get("equal"):
        return f"identiques ({comp['n_ane']})"
    if comp.get("equal_strip_eos"):
        return f"identiques hors EOS ({comp['n_ane']})"
    return (f"différents (préfixe commun {comp.get('common_prefix')}, "
            f"divergence à {comp.get('first_divergence')})")


def _timing_row(label, t):
    return (f"| {label} | {_fmt(t.get('total_seconds'))} | {_fmt(t.get('wall_seconds'))} "
            f"| {_fmt(t.get('prefill_seconds'))} | {_fmt(t.get('decode_seconds'))} "
            f"| {_fmt(t.get('decode_tokens_per_second'))} | {_fmt(t.get('rtf'), 3)} |")


def render_markdown(report):
    lines = []
    add = lines.append
    agg = report["aggregate"]
    configs = report["configs"]

    add("# Métriques de validation — Voxtral ANE vs HF")
    add("")
    add(f"Rapport généré le {report['generated_at']} (UTC).")
    add("")
    add("## Entrées")
    add("")
    add(f"- Manifeste : `{display_path(report['inputs']['manifest'])}` ({report['n_clips']} clips)")
    add(f"- Références HF : `{display_path(report['inputs']['hf_dir'])}`")
    add(f"- Sorties ANE : `{display_path(report['inputs']['ane_dir'])}`")
    add(f"- Configs ANE détectées : {', '.join(configs) if configs else 'aucune'}")
    add("")
    add("## Méthode")
    add("")
    add(f"Normalisation des textes : {report['normalization']}.")
    add("")
    add("- **WER** : distance de Levenshtein sur les mots normalisés / nombre de mots de la référence.")
    add("- **CER** : distance de Levenshtein sur les caractères (espaces retirés) / nombre de caractères de la référence.")
    add("- **Exact** : textes identiques après normalisation.")
    add("- **IDs vs HF** : `generated_ids.json` ANE comparés aux tokens générés HF (prompt retiré via `prompt_tokens`) ; variante hors EOS final rapportée.")
    add("- **RTF** : temps de traitement / durée audio (wall si disponible, sinon total) ; < 1 = plus rapide que le temps réel.")
    add("- WER/CER et taux « exact » affichés en % ; « — » = donnée absente ; moy = moyenne, méd = médiane.")
    add("")

    add("## Synthèse par config ANE")
    add("")
    if configs:
        add("| Config | Clips | WER vérité moy | WER vérité méd | CER vérité moy | WER vs HF moy | CER vs HF moy | Exact vérité | Exact vs HF | tok/s décod. moy | RTF moy | Wall moy (s) |")
        add("|" + "---|" * 12)
        for config in configs:
            a = agg.get(config)
            if not a:
                continue
            total = a["n_clips_present"] + a["n_clips_missing"]
            add(f"| {config} | {a['n_clips_present']}/{total} "
                f"| {_fmt(a['wer_vs_truth']['mean'], 1, True)} "
                f"| {_fmt(a['wer_vs_truth']['median'], 1, True)} "
                f"| {_fmt(a['cer_vs_truth']['mean'], 1, True)} "
                f"| {_fmt(a['wer_vs_hf']['mean'], 1, True)} "
                f"| {_fmt(a['cer_vs_hf']['mean'], 1, True)} "
                f"| {_fmt(a['exact_match_truth']['rate'], 0, True)} "
                f"| {_fmt(a['exact_match_hf']['rate'], 0, True)} "
                f"| {_fmt(a['decode_tokens_per_second']['mean'])} "
                f"| {_fmt(a['rtf']['mean'], 3)} "
                f"| {_fmt(a['wall_seconds']['mean'])} |")
        add("")
        for config in configs:
            a = agg.get(config)
            if a and a["missing_clips"]:
                add(f"- {config} : clips sans sortie : {', '.join(a['missing_clips'])}")
        add("")
    else:
        add("_Aucune config ANE détectée._")
        add("")

    add("## Référence HF (contre la vérité terrain)")
    add("")
    h = agg.get("hf")
    if h and h["n_clips_present"]:
        add("| Clips | WER moy | WER méd | CER moy | Exact | tok/s moy | RTF moy | Total moy (s) |")
        add("|---|---|---|---|---|---|---|---|")
        add(f"| {h['n_clips_present']}/{h['n_clips_present'] + h['n_clips_missing']} "
            f"| {_fmt(h['wer_vs_truth']['mean'], 1, True)} "
            f"| {_fmt(h['wer_vs_truth']['median'], 1, True)} "
            f"| {_fmt(h['cer_vs_truth']['mean'], 1, True)} "
            f"| {_fmt(h['exact_match_truth']['rate'], 0, True)} "
            f"| {_fmt(h['decode_tokens_per_second']['mean'])} "
            f"| {_fmt(h['rtf']['mean'], 3)} "
            f"| {_fmt(h['total_seconds']['mean'])} |")
        add("")
    else:
        add("_Aucune référence HF exploitable._")
        add("")

    if report["by_kind"]:
        add("## Par type de clip")
        add("")
        add("| Type | Source | Clips | WER vérité moy | CER vérité moy |")
        add("|---|---|---|---|---|")
        for kind, ke in report["by_kind"].items():
            hfk = ke.get("hf")
            if hfk:
                add(f"| {kind} | HF | {hfk['n_clips_present']}/{ke['n_clips']} "
                    f"| {_fmt(hfk['wer_vs_truth']['mean'], 1, True)} "
                    f"| {_fmt(hfk['cer_vs_truth']['mean'], 1, True)} |")
            for config in configs:
                ck = ke.get(config)
                if ck:
                    add(f"| {kind} | {config} | {ck['n_clips_present']}/{ke['n_clips']} "
                        f"| {_fmt(ck['wer_vs_truth']['mean'], 1, True)} "
                        f"| {_fmt(ck['cer_vs_truth']['mean'], 1, True)} |")
        add("")

    add("## Détails par clip")
    add("")
    for name, e in report["clips"].items():
        add(f"### {name} — {e.get('kind') or '?'} — {_fmt(e.get('duration_seconds'))} s")
        add("")
        if e.get("transcript_normalized"):
            add(f"Vérité (normalisée) : « {_cell(e['transcript_normalized'])} »")
        else:
            add("Vérité : _absente du manifeste_")
        add("")
        hf = e.get("hf") or {}
        if not hf.get("present"):
            add("_Référence HF absente pour ce clip._")
            add("")
        add("| Source | WER vérité | CER vérité | WER vs HF | CER vs HF | Exact vérité | Exact vs HF | IDs vs HF |")
        add("|---|---|---|---|---|---|---|---|")
        n_rows = 0
        if hf.get("present"):
            vt = hf.get("vs_truth") or {}
            add(f"| HF | {_fmt(vt.get('wer'), 1, True)} | {_fmt(vt.get('cer'), 1, True)} "
                f"| — | — | {_bool(vt.get('exact_match'))} | — | — |")
            n_rows += 1
        for config in configs:
            src = (e.get("ane") or {}).get(config)
            if not src or not src.get("present"):
                continue
            vt = src.get("vs_truth") or {}
            vh = src.get("vs_hf") or {}
            add(f"| {config} | {_fmt(vt.get('wer'), 1, True)} | {_fmt(vt.get('cer'), 1, True)} "
                f"| {_fmt(vh.get('wer'), 1, True)} | {_fmt(vh.get('cer'), 1, True)} "
                f"| {_bool(vt.get('exact_match'))} | {_bool(vh.get('exact_match'))} "
                f"| {_ids_cell(src.get('ids_vs_hf'))} |")
            n_rows += 1
        if n_rows == 0:
            add("| — | — | — | — | — | — | — | — |")
        add("")
        missing = [c for c in configs
                   if not ((e.get("ane") or {}).get(c) or {}).get("present")]
        if missing:
            add(f"Sorties ANE absentes pour ce clip : {', '.join(missing)}.")
            add("")
        rows = []
        if hf.get("present") and hf.get("timing"):
            rows.append(_timing_row("HF", hf["timing"]))
        for config in configs:
            src = (e.get("ane") or {}).get(config)
            if src and src.get("present") and src.get("timing"):
                rows.append(_timing_row(config, src["timing"]))
        if rows:
            add("Timings :")
            add("")
            add("| Source | Total (s) | Wall (s) | Préfill (s) | Décodage (s) | tok/s décod. | RTF |")
            add("|---|---|---|---|---|---|---|")
            for row in rows:
                add(row)
            add("")
        cross = e.get("ids_cross_config") or {}
        if cross:
            add("Comparaison des IDs entre configs :")
            add("")
            for pair, comp in cross.items():
                label = pair.replace("_vs_", " vs ")
                texts = ("textes normalisés identiques" if comp["text_normalized_equal"]
                         else "textes normalisés différents")
                if comp["ids_equal"]:
                    add(f"- {label} : IDs identiques ({comp['n_a']} tokens) ; {texts}.")
                else:
                    add(f"- {label} : IDs différents (préfixe commun {comp['common_prefix']}, "
                        f"divergence à l'index {comp['first_divergence']}, "
                        f"{comp['n_a']} vs {comp['n_b']} tokens) ; {texts}.")
            add("")

    add("## Avertissements")
    add("")
    if report["warnings"]:
        for warning in report["warnings"]:
            add(f"- {warning}")
    else:
        add("Aucun.")
    add("")
    add("---")
    add("Généré par `eval/compute_validation_metrics.py` (stdlib Python uniquement).")
    add("")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(
        description="Calcule les métriques WER/CER de validation (ANE vs HF) "
                    "et écrit metrics.json / metrics.md.")
    ap.add_argument("--manifest", type=Path,
                    default=validation_dir() / "manifest.json")
    ap.add_argument("--hf-dir", type=Path,
                    default=validation_dir() / "hf-mps")
    ap.add_argument("--ane-dir", type=Path,
                    default=validation_dir() / "ane")
    ap.add_argument("--output-dir", type=Path, default=Path("benchmarks/validation"))
    args = ap.parse_args()

    report = build_report(args.manifest, args.hf_dir, args.ane_dir)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    json_path = args.output_dir / "metrics.json"
    md_path = args.output_dir / "metrics.md"
    json_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n",
                         encoding="utf-8")
    md_path.write_text(render_markdown(report), encoding="utf-8")

    print(f"metrics.json : {json_path}")
    print(f"metrics.md   : {md_path}")
    print(f"{report['n_clips']} clips ; configs ANE : "
          f"{', '.join(report['configs']) or 'aucune'} ; "
          f"{len(report['warnings'])} avertissement(s)")
    for warning in report["warnings"]:
        print(f"  ! {warning}")


if __name__ == "__main__":
    main()
