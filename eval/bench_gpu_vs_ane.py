#!/usr/bin/env python3
"""Benchmark de release GPU (HF MPS FP16) vs ANE — protocole strictement séquentiel.

Parent : exécute UN sous-processus par configuration ET par cas, strictement
séquentiellement (jamais un process par config : encoder1600 et encoder3000 ne
restent pas résidents ensemble). Ordre : tous les cas HF d'abord, puis les
configurations ANE dans l'ordre du protocole. Le parent passe
``--parent-start <time.perf_counter()>`` ; l'enfant calcule
``cold_wall_seconds = time.perf_counter() - parent_start`` à la fin du premier
appel, ce qui inclut imports + chargement + préparation/validation + premier
appel. Le parent mesure aussi son propre wall total par enfant.

Enfant : chargement unique, préparation/validation tracée, premier appel froid
(warmup, ignoré pour la médiane mais ses métriques sont conservées), puis
``--runs`` appels chauds dans le MÊME process (3 pour la release), médiane +
min + max. Résultats JSON atomiques sanitisés (home masqué, aucun float non
fini) dans ``benchmarks/release/gpu-vs-ane-v5`` par défaut ; logs bruts et
sidecars de réception hors dépôt dans ``work_dir()/voxtral-ane-bench-logs-v5``.
La campagne /4 dans ``gpu-vs-ane`` est ainsi préservée sans écrasement.

Compliance : ``preconditions_compliant`` concerne swap/CPU idle/processus
ANE/runs ; le loadavg est conservé comme métadonnée informative, pas comme un
seuil de blocage. ``release_metrics_complete`` exige EN PLUS toutes les
métriques requises, des runs identiques, une fusion VAD fiable, une référence
HF stable et une puissance demandée puis validée (powermetrics requested=true
et parsed=true). Si l'une de ces conditions manque,
``release_metrics_complete=false`` : ``preconditions_compliant=true`` ne laisse
jamais croire que la release est complète. Toute reprise ``--resume``
est également marquée diagnostique/incomplète, car elle mélange des campagnes.

Imports lourds (torch, transformers, coreai, numpy, soundfile, pipeline ANE,
VAD) uniquement paresseux, dans les fonctions enfant : ``--help``,
``--dry-run`` et les tests restent légers (stdlib uniquement).

Usage recommandé (depuis la racine du projet, dans un terminal interactif) :
    bash tools/run_release_benchmark.sh         # reprise HF + ANE, diagnostic incomplet
    bash tools/run_release_benchmark.sh --full  # neuf enfants, candidate release

Usage Python direct :
    python3 eval/bench_gpu_vs_ane.py --dry-run
    python3 eval/bench_gpu_vs_ane.py --powermetrics-probe
    python3 eval/bench_gpu_vs_ane.py --powermetrics --resume
    python3 eval/bench_gpu_vs_ane.py --runs 5   # exploration, non conforme release
"""
from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import math
import os
import platform
import re
import signal
import statistics
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.paths import (  # noqa: E402
    DEFAULT_ANE_ASSETS_DIR,
    DEFAULT_MODEL_DIR,
    PROJECT_ROOT,
    validation_dir,
    work_dir,
)
from eval.compute_validation_metrics import compare_ids, normalize_text, rate_metrics  # noqa: E402
from eval.powermetrics_capture import timing_path_for  # noqa: E402
from runtime.ane_defaults import DEFAULT_VAD_THRESHOLD_DB  # noqa: E402

try:
    import resource
except ImportError:  # pragma: no cover - plate-forme sans resource
    resource = None

SCHEMA = "bench-gpu-vs-ane/5"
LEGACY_SCHEMA = "bench-gpu-vs-ane/3"
PREVIOUS_SCHEMA = "bench-gpu-vs-ane/4"
RESUMABLE_SCHEMAS = frozenset((SCHEMA, PREVIOUS_SCHEMA, LEGACY_SCHEMA))
POWERMETRICS_CAPTURE_SCRIPT = Path(__file__).with_name("powermetrics_capture.py")
SOURCE_REVISION = "8160ae27f7475eb76809dc4ac296817a05fc60e8"
COREAI_MODELS_COMMIT = "4854e6536ce29da9e4c6637b1b07d5c5d84294c0"
EXPECTED_RUNS = 3
CPU_IDLE_THRESHOLD_PERCENT = 90.0
CPU_IDLE_SAMPLE_COUNT = 3
CPU_IDLE_TOP_COMMAND = ("top", "-l", str(CPU_IDLE_SAMPLE_COUNT + 1), "-n", "0", "-stats", "cpu")
ANE_PROCESS_MARKERS = (
    "transcribe_ane.py",
    "ane_worker.py",
    "bench_gpu_vs_ane.py",
    "ane_load_probe.py",
    "ane_prewarm",
    "run_aimodel_ane.py",
    "validate_voxtral",
    "vad_chunk_validate.py",
    "chain_validate.py",
    "smoke_lmhead.py",
    "powermetrics_capture.py",
    ".aimodel",
)
HF_CONFIG = "hf-mps-fp16"
DEFAULT_MAX_NEW = 1024
DEFAULT_CTX = 512
DEFAULT_PREFILL_QLEN = 8
POWERMETRICS_STARTUP_GRACE_SECONDS = 1.5
POWERMETRICS_POLL_SECONDS = 0.2
POWERMETRICS_PROBE_TIMEOUT_SECONDS = 30
POWERMETRICS_FATAL_MARKERS = (
    b"sudo: a password is required",
    b"sudo: a terminal is required",
    b"sudo: no tty present",
    b"sudo: sorry, you must have a tty to run sudo",
    b"operation not permitted",
    b"permission denied",
)

# Ordre du protocole : la baseline HF d'abord (tous ses cas), puis les deux
# configurations ANE. fallback='none' pour les DEUX configs ANE afin d'isoler
# le decode ; le fallback auto est validé séparément par le smoke
# (benchmarks/release/step1-smoke.md), pas par ce benchmark.
CONFIGS = (
    {"name": HF_CONFIG, "kind": "hf"},
    {"name": "ane-pal4-greedy", "kind": "ane", "spec_draft": -1},
    {"name": "ane-pal4-spec32", "kind": "ane", "spec_draft": 32},
)

# Cas du protocole. Le nom du cas est le nom du clip dans le manifeste.
CASES = (
    {"name": "fr_10", "mode": "direct", "encoder": "encoder1600", "t_mel": 1600},
    {"name": "fr_long_24", "mode": "direct", "encoder": "encoder3000", "t_mel": 3000},
    {"name": "en_long_58", "mode": "vad", "encoder": "encoder1600", "t_mel": 1600},
)

# Défauts du CLI VAD (eval/vad_chunk_validate.py) : planification faite UNE
# fois avant le warmup, jamais répétée dans les runs chauds.
VAD_DEFAULTS = {
    "target_seconds": 8.5,
    "max_seconds": 10.5,
    "min_seconds": 3.0,
    "overlap_seconds": 0.5,
    "allow_forced": False,
    "threshold_db": DEFAULT_VAD_THRESHOLD_DB,
    "min_silence_ms": 250,
    "max_gap_ms": 80,
    "edge_ms": 40,
}

VAD_IDS_NOTE = (
    "ids_vs_hf NON calculé pour en_long_58 (VAD) : les IDs ANE concaténés par "
    "tranches ne sont pas comparables à une génération HF mono-passe ; les IDs "
    "bruts sont conservés dans runs[].generated_ids et runs[].segments pour "
    "trace seulement. prompt_tokens_sum_segments = somme des prompts des "
    "tranches, PAS un prompt mono-passe."
)
DIRECT_IDS_NOTE = (
    "ids_vs_hf calculé en mono-passe (même clip, prompt HF retiré via "
    "prompt_tokens) ; variante hors EOS rapportée par compare_ids."
)

# Fichiers hashés pour source_tree_sha256 : modules canoniques + tests +
# wrappers scripts/ + pyproject + lock + wrapper de campagne shell. La valeur
# ÉVOLUE avec les sources ; depuis l'ajout du wrapper shell, le périmètre n'est
# plus strictement identique à celui du smoke historique.
SOURCE_TREE_DIRS = ("runtime", "eval", "export", "tools", "tests", "scripts")
SOURCE_TREE_EXTRA_FILES = (
    "pyproject.toml",
    "requirements-lock.txt",
    "tools/run_release_benchmark.sh",
)
SOURCE_TREE_ALGORITHM = (
    "sha256 streaming, fichiers triés par chemin relatif POSIX : "
    "relative_path + NUL + octets du fichier + NUL ; groupes Python "
    "runtime/eval/export/tools/tests/scripts + pyproject.toml + "
    "requirements-lock.txt + tools/run_release_benchmark.sh. Le wrapper shell "
    "est inclus depuis le correctif powermetrics/reprise ; le périmètre n'est "
    "donc plus strictement identique à celui du smoke historique."
)

PACKAGE_NAMES = (
    "torch",
    "transformers",
    "numpy",
    "soundfile",
    "coreai-core",
    "coreai-torch",
    "coreai-opt",
    "coreai-models",
    "mistral-common",
    "huggingface-hub",
)

MEMORY_METHOD = (
    "max_rss_bytes = ru_maxrss du processus enfant (octets sur macOS, Ko*1024 "
    "ailleurs) : RSS du process, PAS une mesure exhaustive de la mémoire "
    "unifiée ANE ; vm_stat_before/after = instantanés système (page size lue "
    "dans l'en-tête vm_stat, 16384 sur arm64) ; mps_*_bytes = instantané "
    "courant en fin d'enfant (torch.mps.current_allocated_memory / "
    "driver_allocated_memory), pas un pic."
)

POWERMETRICS_NOTE = (
    "Flux brut powermetrics capturé hors dépôt avec SHA256 du brut et du sidecar "
    "de réception. capture_valid qualifie seulement le flux technique. parsed=true "
    "exige le format métier validé, les timestamps absolus des runs chauds, les "
    "timestamps de réception des échantillons, les résidus dans les tolérances et "
    "une couverture chaude suffisante. Les puissances restent des estimations "
    "powermetrics ; aucune exclusivité ANE n'en est déduite."
)

NOTES = (
    "Baseline hf-mps-fp16 = runtime officiel Mistral PyTorch MPS "
    "(VoxtralRealtimeForConditionalGeneration.from_pretrained, dtype=float16, "
    "device_map='mps', eval, generate do_sample=False num_beams=1), FP16 non "
    "quantifiée ; ce n'est pas un runtime GPU quantifié tiers et le dtype est "
    "figé (ne pas le considérer interchangeable avec du BF16).",
    "Scopes : cold_wall_seconds = imports + chargement + préparation/validation "
    "+ premier appel, mesurés depuis --parent-start ; le premier appel (warmup) "
    "est ignoré pour la médiane mais conservé ; les runs chauds ont lieu dans "
    "le même processus, modèle déjà chargé ; planning_seconds et "
    "validation_seconds (cas VAD) sont hors chaud mais inclus dans cold_wall.",
    "ANE : fallback='none' pour ane-pal4-greedy ET ane-pal4-spec32 afin "
    "d'isoler le decode ; le fallback auto est validé séparément par le smoke "
    "(benchmarks/release/step1-smoke.md).",
    "Cas VAD en_long_58 : plan_vad_segments calculé UNE fois avant le warmup "
    "avec les défauts du CLI (target 8.5, max 10.5, min 3, overlap 0.5, "
    "allow_forced=False, threshold -80 dB, min_silence 250 ms, max_gap 80 ms, "
    "edge 40 ms) et ProcessorValidator.validate une fois ; la planification "
    "n'est pas répétée à chaque run ; à chaque appel chaud les tranches sont "
    "séquentielles (slices start_sample:end_sample, même pipeline) puis "
    "merge_vad_texts, fusion DANS le timing chaud ; WER calculé après le "
    "timing. ids_vs_hf n'y est JAMAIS calculé (IDs concaténés par tranches non "
    "comparables au mono-passe HF) ; si fusion_reliable=false pour un run, "
    "quality_interpretable=false et les WER/CER/exact de CE run sont None et "
    "exclus des agrégats (comme eval/vad_chunk_validate.py).",
    "Mémoire : max_rss_bytes = RSS max du processus enfant, pas une mesure "
    "exhaustive de la mémoire unifiée ANE ; les champs mps_* sont des "
    "instantanés courants, pas des pics (voir memory_method).",
    "powermetrics : " + POWERMETRICS_NOTE,
    "Références HF pour WER/CER vs HF et compare_ids = les JSON hf-mps-fp16 "
    "nouveaux ou repris avec validation via --hf-json ; les anciennes "
    "références hf-mps de validation ne sont jamais utilisées. Une reprise est "
    "tracée par le SHA256 du JSON et rend le résumé diagnostique incomplet. "
    "Si texts_ids_identical_across_runs=false côté "
    "HF, la référence est instable : la comparaison vs HF est signalée comme "
    "non stable dans les avertissements.",
    "HF : les IDs générés = prompt + tokens générés, prompt_tokens est "
    "enregistré ; le wall HF inclut recréation des inputs (preprocessing, "
    "comme ANE) + generate sous no_grad + batch_decode ; tok/s HF = tokens "
    "générés / generate_seconds ; pas de empty_cache entre les runs d'un même "
    "cas (nettoyage entre enfants = fin de process).",
    "ANE direct : AnePipeline(PipelineConfig(...)).load une fois puis "
    "transcribe(wav, sr, spec_draft=..., max_new=1024, fallback='none', "
    "seed=0) ; states/wrappers recréés par le pipeline à chaque appel, jamais "
    "réutilisés.",
    "Exécution strictement séquentielle : un sous-processus par config ET par "
    "cas ; encoder1600 et encoder3000 ne résident jamais ensemble.",
    "Bimodalité éventuelle des runs à examiner via min/max ; aucune conclusion "
    "non prouvée n'est tirée de ces écarts.",
    "preconditions_compliant (swap/CPU idle/processus ANE/runs) ne préjuge PAS de "
    "release_metrics_complete : cette dernière exige aussi toutes les "
    "métriques requises, des runs identiques, une fusion fiable, une "
    "référence HF stable et une puissance demandée puis validée "
    "(powermetrics requested=true et parsed=true) ; si l'une de ces conditions "
    "manque, release_metrics_complete=false.",
    "source_tree_sha256 : " + SOURCE_TREE_ALGORITHM + ".",
)


# ---------------------------------------------------------------------------
# Sanitisation et écritures atomiques
# ---------------------------------------------------------------------------

def display_path(value) -> str:
    """Chemin affichable sans révéler le répertoire personnel de l'opérateur."""
    text = str(value)
    home = str(Path.home())
    return text.replace(home, "~") if home and home in text else text


def sanitize_json(value):
    """Rend une structure sérialisable strictement : home masqué, floats non
    finis -> None, types numpy convertis, clés privées (``_``) retirées."""
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {
            str(k): sanitize_json(v)
            for k, v in value.items()
            if not str(k).startswith("_")
        }
    if isinstance(value, (list, tuple)):
        return [sanitize_json(v) for v in value]
    if isinstance(value, Path):
        return display_path(value)
    if isinstance(value, str):
        return display_path(value)
    if isinstance(value, (bool, int)) or value is None:
        return value
    # Types numpy et assimilés, sans importer numpy (duck typing prudent).
    module = type(value).__module__
    if module.startswith("numpy"):
        if type(value).__name__ == "ndarray":
            return (
                f"<ndarray shape={list(getattr(value, 'shape', []))} "
                f"dtype={getattr(value, 'dtype', None)}>"
            )
        try:
            return sanitize_json(value.item())
        except (ValueError, AttributeError):
            return str(value)
    return str(value)


def atomic_write_text(path: Path, text: str) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=str(path.parent), prefix=path.name + ".", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(text)
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def atomic_write_json(path: Path, payload) -> None:
    text = json.dumps(
        sanitize_json(payload), ensure_ascii=False, indent=2, allow_nan=False
    ) + "\n"
    atomic_write_text(path, text)


# ---------------------------------------------------------------------------
# Mesures système (stdlib uniquement)
# ---------------------------------------------------------------------------

def max_rss_bytes():
    """RSS max du processus : octets sur macOS, Ko*1024 ailleurs."""
    if resource is None:
        return None
    usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(usage if sys.platform == "darwin" else usage * 1024)


def parse_vm_stat(text: str) -> dict:
    """Parse la sortie de `vm_stat` : page size de l'en-tête + compteurs."""
    page_size = None
    counters = {}
    for line in text.splitlines():
        header = re.match(r"Mach Virtual Memory Statistics: \(page size of (\d+) bytes\)", line)
        if header:
            page_size = int(header.group(1))
            continue
        match = re.match(r"^\s*(.+?):\s+([0-9]+)\.?\s*$", line)
        if not match:
            continue
        label, raw_value = match.group(1), match.group(2)
        key = re.sub(r"[^a-z0-9]+", "_", label.lower()).strip("_")
        if key:
            counters[key] = int(raw_value)
    return {"page_size": page_size, "counters": counters}


def vm_stat_snapshot(runner=subprocess.run) -> dict:
    """Instantané vm_stat avec conversion en octets (page size 16384 arm64).

    Vérifie le code retour : tout échec retourne une erreur EXPLICITE, jamais
    un instantané silencieusement vide.
    """
    try:
        proc = runner(["vm_stat"], capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.SubprocessError) as error:
        return {"error": f"{type(error).__name__}: {error}"}
    if proc.returncode != 0:
        return {
            "error": f"vm_stat a échoué (code {proc.returncode})",
            "stderr": (proc.stderr or "").strip()[:500],
        }
    parsed = parse_vm_stat(proc.stdout or "")
    if not parsed["counters"]:
        return {"error": "sortie vm_stat sans compteurs exploitables"}
    page_size = parsed["page_size"] or (16384 if platform.machine() == "arm64" else 4096)
    counters = parsed["counters"]
    snapshot = {"page_size": page_size, "counters": counters}
    for name in (
        "pages_free",
        "pages_active",
        "pages_inactive",
        "pages_speculative",
        "pages_wired_down",
        "pages_purgeable",
        "pages_stored_in_compressor",
        "pages_occupied_by_compressor",
    ):
        if name in counters:
            snapshot[name + "_bytes"] = counters[name] * page_size
    return snapshot


_SWAP_RE = re.compile(r"used\s*=\s*([0-9]+(?:[.,][0-9]+)?)\s*([KMGT]?)\b", re.IGNORECASE)


def parse_swap_usage(text: str) -> int:
    """Octets de swap utilisés depuis la sortie de `sysctl -n vm.swapusage`."""
    match = _SWAP_RE.search(text)
    if not match:
        raise ValueError(f"vm.swapusage illisible: {text!r}")
    value = float(match.group(1).replace(",", "."))
    unit = match.group(2).upper()
    factor = {"": 1, "B": 1, "K": 1024, "M": 1024 ** 2, "G": 1024 ** 3, "T": 1024 ** 4}[unit]
    return int(value * factor)


def read_swap_usage(runner=subprocess.run) -> dict:
    try:
        proc = runner(["sysctl", "-n", "vm.swapusage"], capture_output=True, text=True, timeout=30)
        if proc.returncode != 0:
            return {"used_bytes": None, "error": f"sysctl vm.swapusage : code {proc.returncode}"}
        raw = proc.stdout.strip()
        return {"used_bytes": parse_swap_usage(raw), "raw": raw}
    except (OSError, ValueError, subprocess.SubprocessError) as error:
        return {"used_bytes": None, "error": f"{type(error).__name__}: {error}"}


def read_loadavg() -> list | None:
    try:
        return [round(value, 3) for value in os.getloadavg()]
    except OSError:
        pass
    try:
        proc = subprocess.run(["uptime"], capture_output=True, text=True, timeout=30)
        match = re.search(
            r"load averages?:\s*([0-9.]+)[,\s]+([0-9.]+)[,\s]+([0-9.]+)", proc.stdout
        )
        if match:
            return [float(match.group(i)) for i in (1, 2, 3)]
    except (OSError, subprocess.SubprocessError):
        pass
    return None


def parse_cpu_idle_samples(text: str) -> list[float]:
    """Extrait les pourcentages ``idle`` des lignes ``CPU usage:`` de top."""
    samples = []
    for line in text.splitlines():
        if "CPU usage:" not in line:
            continue
        match = re.search(r"([0-9]+(?:[.,][0-9]+)?)%\s+idle\b", line, re.IGNORECASE)
        if match:
            samples.append(float(match.group(1).replace(",", ".")))
    return samples


def measure_cpu_idle(runner=subprocess.run) -> dict:
    """Mesure la médiane de trois échantillons d'intervalle de ``top``.

    Sur macOS, le premier échantillon de ``top -l 4`` est cumulatif depuis le
    boot : il est conservé pour traçabilité mais ignoré dans le calcul. Les
    trois échantillons suivants sont des intervalles d'environ une seconde.
    Toute erreur ou sortie incomplète produit ``median_idle_percent=None`` ;
    jamais une valeur supposée calme.
    """
    result = {
        "method": (
            "top -l 4 -n 0 -stats cpu ; premier échantillon cumulatif ignoré, "
            "médiane des trois échantillons d'intervalle suivants"
        ),
        "command": list(CPU_IDLE_TOP_COMMAND),
        "threshold_percent": CPU_IDLE_THRESHOLD_PERCENT,
        "sample_count": CPU_IDLE_SAMPLE_COUNT,
        "ignored_first_sample_percent": None,
        "samples_percent": [],
        "median_idle_percent": None,
        "min_idle_percent": None,
        "error": None,
    }
    try:
        proc = runner(
            list(CPU_IDLE_TOP_COMMAND), capture_output=True, text=True, timeout=30
        )
    except (OSError, subprocess.SubprocessError) as error:
        result["error"] = f"{type(error).__name__}: {error}"
        return result
    if proc.returncode != 0:
        result["error"] = (
            f"top a échoué (code {proc.returncode}) : "
            f"{(proc.stderr or '').strip()[:300]}"
        )
        return result
    samples = parse_cpu_idle_samples(proc.stdout or "")
    expected = CPU_IDLE_SAMPLE_COUNT + 1
    if len(samples) != expected:
        result["error"] = (
            f"top a fourni {len(samples)} échantillons CPU exploitables ; "
            f"{expected} requis (premier échantillon + {CPU_IDLE_SAMPLE_COUNT} intervalles)"
        )
        return result
    interval_samples = samples[1:]
    result.update(
        {
            "ignored_first_sample_percent": samples[0],
            "samples_percent": interval_samples,
            "median_idle_percent": round(statistics.median(interval_samples), 3),
            "min_idle_percent": round(min(interval_samples), 3),
        }
    )
    return result


def find_active_ane_processes(runner=subprocess.run, own_pid=None) -> dict:
    """Détecte les processus ANE/benchmark connus, sans se détecter soi-même.

    La détection est volontairement basée sur les points d'entrée du projet et
    les arguments ``.aimodel`` des processus Python. Une erreur ``ps`` est
    explicite et doit bloquer le pré-vol plutôt que d'être assimilée à aucun
    processus actif.
    """
    own_pid = os.getpid() if own_pid is None else own_pid
    result = {
        "method": "ps -eo pid=,comm=,args= ; points d'entrée ANE du projet et arguments .aimodel",
        "processes": [],
        "error": None,
    }
    try:
        proc = runner(
            ["ps", "-eo", "pid=,comm=,args="],
            capture_output=True,
            text=True,
            timeout=30,
        )
    except (OSError, subprocess.SubprocessError) as error:
        result["processes"] = None
        result["error"] = f"{type(error).__name__}: {error}"
        return result
    if proc.returncode != 0:
        result["processes"] = None
        result["error"] = (
            f"ps a échoué (code {proc.returncode}) : "
            f"{(proc.stderr or '').strip()[:300]}"
        )
        return result
    seen_process = False
    for line in (proc.stdout or "").splitlines():
        parts = line.strip().split(None, 2)
        if len(parts) != 3:
            continue
        raw_pid, comm, args = parts
        try:
            pid = int(raw_pid)
        except ValueError:
            continue
        seen_process = True
        if pid == own_pid:
            continue
        comm_lower = comm.lower()
        args_lower = args.lower()
        marker = None
        if comm_lower == "powermetrics":
            marker = "powermetrics"
        elif "python" in comm_lower:
            marker = next(
                (item for item in ANE_PROCESS_MARKERS if item in args_lower),
                None,
            )
        if marker is not None:
            result["processes"].append(
                {"pid": pid, "comm": comm, "marker": marker}
            )
    if not seen_process:
        result["processes"] = None
        result["error"] = "sortie ps sans processus exploitable"
    return result


def read_sysctl(name: str, runner=subprocess.run) -> dict:
    """Lit `sysctl -n <name>` ; erreurs EXPLICITES, jamais de valeur inventée."""
    try:
        proc = runner(["sysctl", "-n", name], capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.SubprocessError) as error:
        return {"value": None, "error": f"{type(error).__name__}: {error}"}
    if proc.returncode != 0:
        return {
            "value": None,
            "error": f"sysctl {name} : code {proc.returncode} ({(proc.stderr or '').strip()[:200]})",
        }
    return {"value": proc.stdout.strip(), "error": None}


def source_tree_sha256(root: Path) -> tuple[str, int]:
    """SHA256 streaming trié : relative_path + NUL + octets + NUL par fichier.

    Groupes Python runtime/eval/export/tools/tests/scripts, pyproject, lock et
    wrapper shell de campagne. La valeur change à chaque modification de source ;
    le wrapper shell a étendu le périmètre après le smoke historique.
    """
    root = Path(root)
    files = []
    for dirname in SOURCE_TREE_DIRS:
        base = root / dirname
        if base.is_dir():
            files.extend(
                path for path in base.rglob("*.py") if "__pycache__" not in path.parts
            )
    for name in SOURCE_TREE_EXTRA_FILES:
        path = root / name
        if path.exists():
            files.append(path)
    ordered = sorted(files, key=lambda p: p.relative_to(root).as_posix())
    digest = hashlib.sha256()
    for path in ordered:
        relative = path.relative_to(root).as_posix()
        digest.update(relative.encode("utf-8"))
        digest.update(b"\0")
        with path.open("rb") as handle:
            for block in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(block)
        digest.update(b"\0")
    return digest.hexdigest(), len(ordered)


def package_versions(names=PACKAGE_NAMES) -> dict:
    from importlib.metadata import PackageNotFoundError, version

    versions = {}
    for name in names:
        try:
            versions[name] = version(name)
        except PackageNotFoundError:
            versions[name] = None
    return versions


# ---------------------------------------------------------------------------
# Préconditions du protocole
# ---------------------------------------------------------------------------

def evaluate_preconditions(
    swap_used_bytes,
    cpu_idle,
    runs,
    runs_explicit,
    active_processes=None,
    allow_nonzero_swap=False,
    expected_runs=EXPECTED_RUNS,
):
    """Retourne (violations, derogations) pour le pré-vol release.

    ``cpu_idle`` est le dictionnaire produit par :func:`measure_cpu_idle` (ou
    une médiane numérique pour les tests). ``active_processes`` est le
    dictionnaire produit par :func:`find_active_ane_processes` (ou une liste
    pour les tests). Une mesure absente/erronée est toujours refusée. Le
    loadavg n'est plus une précondition : il reste une métadonnée informative.
    """
    violations, derogations = [], []
    if swap_used_bytes is None:
        violations.append(
            "swap non mesurable (sysctl vm.swapusage indisponible ou illisible) : "
            "précondition invérifiable, run refusé"
        )
    elif swap_used_bytes > 0:
        if allow_nonzero_swap:
            derogations.append(
                f"swap used={swap_used_bytes} octets accepté via --allow-nonzero-swap"
            )
        else:
            violations.append(
                f"swap used > 0 ({swap_used_bytes} octets) ; machine non calme, "
                "libérez le swap ou passez --allow-nonzero-swap (dérogation)"
            )

    if isinstance(cpu_idle, dict):
        cpu_median = cpu_idle.get("median_idle_percent")
        cpu_error = cpu_idle.get("error")
    else:
        cpu_median = cpu_idle
        cpu_error = None
    try:
        cpu_median = float(cpu_median) if cpu_median is not None else None
    except (TypeError, ValueError):
        cpu_median = None
    if cpu_error:
        violations.append(f"CPU idle non mesurable : {cpu_error}")
    elif cpu_median is None or not math.isfinite(cpu_median):
        violations.append(
            "CPU idle non mesurable : médiane absente ou non finie, "
            "précondition invérifiable, run refusé"
        )
    elif cpu_median < CPU_IDLE_THRESHOLD_PERCENT:
        violations.append(
            f"CPU idle médian={cpu_median:.2f} % < "
            f"{CPU_IDLE_THRESHOLD_PERCENT:.2f} % ; machine trop occupée, "
            "réessayez quand le CPU sera plus disponible"
        )

    if active_processes is None:
        violations.append(
            "processus ANE/benchmark non vérifiables : mesure absente, run refusé"
        )
    else:
        if isinstance(active_processes, dict):
            processes = active_processes.get("processes")
            process_error = active_processes.get("error")
        else:
            processes = active_processes
            process_error = None
        if process_error or processes is None:
            detail = process_error or "liste de processus absente"
            violations.append(
                f"détection des processus ANE/benchmark impossible : {detail}"
            )
        elif processes:
            details = []
            for process in processes:
                if isinstance(process, dict):
                    details.append(
                        f"pid {process.get('pid')} "
                        f"({process.get('comm')}, {process.get('marker')})"
                    )
                else:
                    details.append(str(process))
            violations.append(
                "processus ANE/benchmark actifs détectés : " + ", ".join(details)
            )

    if runs < 1:
        violations.append(
            f"runs={runs} < 1 : au moins un run chaud est requis "
            "(refus même avec dérogation, sinon médiane sur liste vide)"
        )
    elif runs != expected_runs:
        if runs_explicit:
            derogations.append(
                f"runs={runs} au lieu de {expected_runs} (exploration via --runs)"
            )
        else:
            violations.append(f"runs={runs} != {expected_runs} requis pour la release")
    return violations, derogations


def powermetrics_sudo_ready(runner=subprocess.run) -> bool:
    """Vérifie sudo SANS jamais présenter de prompt (`sudo -n true`)."""
    try:
        proc = runner(["sudo", "-n", "true"], capture_output=True, timeout=30)
        return proc.returncode == 0
    except (OSError, subprocess.SubprocessError):
        return False


def start_powermetrics(log_path: Path, popen=subprocess.Popen):
    """Démarre powermetrics dans un groupe dédié **sans quitter le TTY**.

    ``process_group=0`` crée le groupe nécessaire au ``killpg`` tout en
    conservant la session et le terminal contrôlant. C'est essentiel sur macOS
    lorsque le timestamp sudo est associé au TTY : ``start_new_session=True``
    détacherait sudo du terminal authentifié. Python >= 3.11 est requis.
    """
    log_path = Path(log_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    handle = open(log_path, "wb")
    try:
        proc = popen(
            [
                sys.executable,
                str(POWERMETRICS_CAPTURE_SCRIPT),
                "--timing-path", str(timing_path_for(log_path)),
                "--samplers", "gpu_power,ane_power,cpu_power",
                "--sample-rate-ms", "200",
                "--sample-count", "-1",
            ],
            stdout=handle,
            stderr=subprocess.STDOUT,
            process_group=0,
        )
    except BaseException:
        handle.close()
        raise
    return proc, handle


def _as_bytes(value) -> bytes:
    if value is None:
        return b""
    if isinstance(value, bytes):
        return value
    if isinstance(value, str):
        return value.encode("utf-8", errors="replace")
    return bytes(value)


def inspect_powermetrics_raw(raw) -> tuple[bool, str | None]:
    """Valide seulement l'absence d'erreur évidente, pas le format métier.

    ``parsed`` reste volontairement False : cette fonction ne prétend pas
    extraire des watts. Elle empêche notamment qu'un message sudo de 29 octets
    soit pris pour une capture de puissance exploitable.
    """
    raw = _as_bytes(raw)
    if not raw:
        return False, "brut powermetrics vide (0 octet) : capture inexploitable"
    lower = raw.lower()
    for marker in POWERMETRICS_FATAL_MARKERS:
        if marker in lower:
            return False, (
                "brut powermetrics invalide : erreur détectée "
                f"({marker.decode('ascii')})"
            )
    return True, None


def _read_powermetrics_tail(log_path: Path, handle=None, max_bytes=65536) -> bytes:
    """Lit au plus les derniers octets, sans fermer le flux encore actif."""
    if handle is not None:
        handle.flush()
    with Path(log_path).open("rb") as raw_handle:
        raw_handle.seek(0, os.SEEK_END)
        size = raw_handle.tell()
        raw_handle.seek(max(0, size - max_bytes), os.SEEK_SET)
        return raw_handle.read(max_bytes)


def powermetrics_runtime_error(proc, handle, log_path: Path) -> str | None:
    """Retourne une erreur si le flux est mort ou contient un échec sudo."""
    try:
        raw = _read_powermetrics_tail(log_path, handle=handle)
    except OSError as error:
        return f"lecture du brut powermetrics impossible : {error}"
    _valid, error = inspect_powermetrics_raw(raw)
    if error and raw:
        return error
    poll = getattr(proc, "poll", None)
    returncode = poll() if callable(poll) else None
    if returncode is not None:
        return f"processus powermetrics terminé prématurément (code {returncode})"
    return None


def wait_powermetrics_ready(
    proc,
    handle,
    log_path: Path,
    grace_seconds=POWERMETRICS_STARTUP_GRACE_SECONDS,
    clock=time.monotonic,
    sleep=time.sleep,
) -> str | None:
    """Surveille le démarrage AVANT de lancer le long enfant de benchmark."""
    deadline = clock() + max(0.0, float(grace_seconds))
    while True:
        error = powermetrics_runtime_error(proc, handle, log_path)
        if error:
            return error
        remaining = deadline - clock()
        if remaining <= 0:
            return None
        sleep(min(0.1, remaining))


def _signal_group(proc, sig) -> None:
    """Signale le groupe de processus de powermetrics (repli : le process)."""
    try:
        os.killpg(proc.pid, sig)
        return
    except OSError:
        pass
    try:
        proc.send_signal(sig)
    except OSError:
        pass


def powermetrics_timing_metadata(log_path: Path) -> dict:
    """Empreinte du sidecar de réception, absent des captures legacy."""
    timing_path = timing_path_for(log_path)
    try:
        timing_sha = hashlib.sha256(timing_path.read_bytes()).hexdigest()
    except OSError:
        return {"timing_log": None, "timing_sha256": None}
    return {
        "timing_log": display_path(timing_path),
        "timing_sha256": timing_sha,
    }


def stop_powermetrics(proc, handle, log_path: Path) -> dict:
    """Arrête le groupe, puis qualifie le brut sans jamais inventer de watts.

    ``capture_valid`` concerne uniquement l’intégrité du flux (non vide, pas
    d'erreur sudo, processus encore vivant avant l'arrêt demandé). ``parsed``
    reste False tant que le format réel n'a pas été validé séparément.
    """
    poll = getattr(proc, "poll", None)
    early_returncode = poll() if callable(poll) else None
    try:
        # Même si le leader sudo est déjà mort, son groupe peut encore contenir
        # powermetrics : killpg doit donc être tenté dans tous les cas.
        for sig in (signal.SIGINT, signal.SIGKILL):
            _signal_group(proc, sig)
            try:
                proc.wait(timeout=10)
                break
            except subprocess.TimeoutExpired:
                continue
    except Exception:
        pass
    finally:
        try:
            handle.close()
        except Exception:
            pass
    try:
        raw = Path(log_path).read_bytes()
    except OSError as error:
        return {
            "raw_sha256": None,
            "raw_bytes": None,
            "capture_valid": False,
            "parsed": False,
            "alignment_valid": False,
            "log": display_path(log_path),
            "error": f"{type(error).__name__}: {error}",
            "note": POWERMETRICS_NOTE,
            **powermetrics_timing_metadata(log_path),
        }
    capture_valid, error = inspect_powermetrics_raw(raw)
    if early_returncode is not None:
        capture_valid = False
        error = (
            error or
            f"processus powermetrics terminé avant l'arrêt demandé (code {early_returncode})"
        )
    return {
        "raw_sha256": hashlib.sha256(raw).hexdigest() if raw else None,
        "raw_bytes": len(raw),
        "capture_valid": capture_valid,
        "parsed": False,
        "alignment_valid": False,
        "log": display_path(log_path),
        "error": error,
        "note": POWERMETRICS_NOTE,
        **powermetrics_timing_metadata(log_path),
    }


def probe_powermetrics(log_path: Path, runner=subprocess.run) -> dict:
    """Exécute et valide UN échantillon via le nouveau captureur horodaté."""
    log_path = Path(log_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    argv = [
        sys.executable,
        str(POWERMETRICS_CAPTURE_SCRIPT),
        "--timing-path", str(timing_path_for(log_path)),
        "--samplers", "gpu_power,ane_power,cpu_power",
        "--sample-rate-ms", "200",
        "--sample-count", "1",
    ]
    returncode = None
    try:
        proc = runner(
            argv,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            timeout=POWERMETRICS_PROBE_TIMEOUT_SECONDS,
        )
        returncode = proc.returncode
        raw = _as_bytes(proc.stdout)
    except subprocess.TimeoutExpired as error:
        raw = _as_bytes(error.stdout)
        capture_valid, capture_error = inspect_powermetrics_raw(raw)
        capture_valid = False
        capture_error = (
            f"powermetrics a dépassé {POWERMETRICS_PROBE_TIMEOUT_SECONDS} s"
            + (f" ; {capture_error}" if capture_error else "")
        )
    except (OSError, subprocess.SubprocessError) as error:
        raw = b""
        capture_valid = False
        capture_error = f"{type(error).__name__}: {error}"
    else:
        capture_valid, capture_error = inspect_powermetrics_raw(raw)
        if returncode != 0:
            capture_valid = False
            capture_error = capture_error or f"powermetrics a échoué (code {returncode})"
    try:
        log_path.write_bytes(raw)
        write_error = None
    except OSError as error:
        write_error = f"écriture du brut impossible : {error}"
        capture_valid = False
        capture_error = capture_error or write_error
    info = {
        "command": argv,
        "returncode": returncode,
        "raw_sha256": hashlib.sha256(raw).hexdigest() if raw else None,
        "raw_bytes": len(raw),
        "capture_valid": capture_valid,
        "parsed": False,
        "alignment_valid": False,
        "log": display_path(log_path),
        "error": capture_error,
        "note": POWERMETRICS_NOTE,
        **powermetrics_timing_metadata(log_path),
    }
    if capture_valid:
        try:
            from eval.powermetrics_release import validate_probe_capture

            validated = validate_probe_capture(log_path, timing_path_for(log_path), info)
            validated["command"] = argv
            validated["returncode"] = returncode
            info = validated
        except Exception as error:
            info.update({
                "parsed": False,
                "alignment_valid": False,
                "error": f"validateur de sonde en échec : {type(error).__name__}: {error}",
            })
    return info


# ---------------------------------------------------------------------------
# Mesure chaud : 1 warmup ignoré + n runs dans le même process
# ---------------------------------------------------------------------------

def _finalize_hot(cold: dict, cold_wall_seconds: float, hot_runs: list, audio_seconds) -> dict:
    walls = [float(run["wall_seconds"]) for run in hot_runs]
    result = {
        "cold_wall_seconds": float(cold_wall_seconds),
        "warmup": cold,
        "runs": hot_runs,
        "runs_requested": len(hot_runs),
        "wall_median_seconds": statistics.median(walls),
        "wall_min_seconds": min(walls),
        "wall_max_seconds": max(walls),
        "absolute_timing_grade": "run-wall-clock/1",
    }
    if hot_runs and all(
        isinstance(run.get("start_unix"), (int, float))
        and isinstance(run.get("end_unix"), (int, float))
        for run in hot_runs
    ):
        result["hot_start_unix"] = hot_runs[0]["start_unix"]
        result["hot_end_unix"] = hot_runs[-1]["end_unix"]
    if audio_seconds:
        result["rtf_median"] = result["wall_median_seconds"] / audio_seconds
        result["rtf_min"] = result["wall_min_seconds"] / audio_seconds
        result["rtf_max"] = result["wall_max_seconds"] / audio_seconds
    tok = [
        float(run["decode_tokens_per_second"])
        for run in hot_runs
        if isinstance(run.get("decode_tokens_per_second"), (int, float))
        and not isinstance(run.get("decode_tokens_per_second"), bool)
    ]
    result["decode_tokens_per_second_median"] = statistics.median(tok) if tok else None
    generated = [
        run["generated_tokens"]
        for run in hot_runs
        if isinstance(run.get("generated_tokens"), int)
        and not isinstance(run.get("generated_tokens"), bool)
    ]
    result["generated_tokens_median"] = statistics.median(generated) if generated else None
    first = hot_runs[0] if hot_runs else cold
    result["texts_ids_identical_across_runs"] = all(
        run.get("text") == first.get("text")
        and run.get("generated_ids") == first.get("generated_ids")
        for run in hot_runs
    )
    return result


def measure_hot(
    invoke,
    runs,
    parent_start,
    audio_seconds=None,
    clock=time.perf_counter,
    wall_clock=time.time,
) -> dict:
    """Version synchrone avec walls monotones ET timestamps absolus.

    ``wall_seconds`` reste mesuré par ``perf_counter``. ``start_unix`` /
    ``end_unix`` sont pris juste avant/après les bornes monotones avec
    ``time.time()`` pour aligner powermetrics ; leur léger recouvrement des
    appels d'horloge est contrôlé par le validateur release.
    """
    if runs < 1:
        raise ValueError(f"runs={runs} < 1 : measure_hot exige au moins un run chaud")
    started_unix = wall_clock()
    started = clock()
    cold = invoke()
    cold_end = clock()
    cold_end_unix = wall_clock()
    cold["wall_seconds"] = cold_end - started
    cold["start_unix"] = started_unix
    cold["end_unix"] = cold_end_unix
    cold["wall_clock_seconds"] = cold_end_unix - started_unix
    cold_wall_seconds = cold_end - parent_start
    hot_runs = []
    for _ in range(runs):
        start_unix = wall_clock()
        start = clock()
        row = invoke()
        end = clock()
        end_unix = wall_clock()
        row["wall_seconds"] = end - start
        row["start_unix"] = start_unix
        row["end_unix"] = end_unix
        row["wall_clock_seconds"] = end_unix - start_unix
        hot_runs.append(row)
    return _finalize_hot(cold, cold_wall_seconds, hot_runs, audio_seconds)


async def measure_hot_async(
    invoke,
    runs,
    parent_start,
    audio_seconds=None,
    clock=time.perf_counter,
    wall_clock=time.time,
) -> dict:
    """Version async (enfant ANE) avec les mêmes horloges que la version sync."""
    if runs < 1:
        raise ValueError(f"runs={runs} < 1 : measure_hot_async exige au moins un run chaud")
    started_unix = wall_clock()
    started = clock()
    cold = await invoke()
    cold_end = clock()
    cold_end_unix = wall_clock()
    cold["wall_seconds"] = cold_end - started
    cold["start_unix"] = started_unix
    cold["end_unix"] = cold_end_unix
    cold["wall_clock_seconds"] = cold_end_unix - started_unix
    cold_wall_seconds = cold_end - parent_start
    hot_runs = []
    for _ in range(runs):
        start_unix = wall_clock()
        start = clock()
        row = await invoke()
        end = clock()
        end_unix = wall_clock()
        row["wall_seconds"] = end - start
        row["start_unix"] = start_unix
        row["end_unix"] = end_unix
        row["wall_clock_seconds"] = end_unix - start_unix
        hot_runs.append(row)
    return _finalize_hot(cold, cold_wall_seconds, hot_runs, audio_seconds)


# ---------------------------------------------------------------------------
# Qualité et comparaison d'IDs
# ---------------------------------------------------------------------------

EMPTY_QUALITY = {
    "wer_truth": None,
    "cer_truth": None,
    "exact_truth": None,
    "wer_vs_hf": None,
    "cer_vs_hf": None,
    "exact_vs_hf": None,
}


def compute_run_quality(transcript, text, hf_reference=None) -> dict:
    """WER/CER contre la vérité du clip et contre la référence HF de CETTE
    campagne (jamais les anciennes références hf-mps). Calculé après le timing."""
    quality = dict(EMPTY_QUALITY)
    hyp_norm = normalize_text(text)
    if transcript and transcript.strip():
        metrics = rate_metrics(normalize_text(transcript), hyp_norm)
        quality["wer_truth"] = metrics["wer"]
        quality["cer_truth"] = metrics["cer"]
        quality["exact_truth"] = metrics["exact_match"]
    if hf_reference and hf_reference.get("text") is not None:
        metrics = rate_metrics(normalize_text(hf_reference["text"]), hyp_norm)
        quality["wer_vs_hf"] = metrics["wer"]
        quality["cer_vs_hf"] = metrics["cer"]
        quality["exact_vs_hf"] = metrics["exact_match"]
    return quality


def _median_or_none(values):
    vals = [
        float(v)
        for v in values
        if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v))
    ]
    return statistics.median(vals) if vals else None


def _rate_or_none(values):
    vals = [v for v in values if isinstance(v, bool)]
    return statistics.fmean(1.0 if v else 0.0 for v in vals) if vals else None


def aggregate_quality(runs: list) -> dict:
    """Médianes sur les runs INTERPRÉTABLES seulement.

    Un run VAD avec fusion_reliable=false (quality_interpretable=false) est
    exclu : ses métriques sont None et ne doivent jamais alimenter un résumé.
    """
    interpretable = [run for run in runs if run.get("quality_interpretable", True)]
    excluded = len(runs) - len(interpretable)
    qualities = [run.get("quality") or {} for run in interpretable]
    return {
        "wer_truth": _median_or_none([q.get("wer_truth") for q in qualities]),
        "cer_truth": _median_or_none([q.get("cer_truth") for q in qualities]),
        "wer_vs_hf": _median_or_none([q.get("wer_vs_hf") for q in qualities]),
        "cer_vs_hf": _median_or_none([q.get("cer_vs_hf") for q in qualities]),
        "exact_truth_rate": _rate_or_none([q.get("exact_truth") for q in qualities]),
        "exact_vs_hf_rate": _rate_or_none([q.get("exact_vs_hf") for q in qualities]),
        "n_runs_interpretable": len(interpretable),
        "n_runs_excluded": excluded,
    }


def attach_quality(hot: dict, transcript, hf_reference=None, compare_ids_enabled=True,
                   ids_comparison_note=None) -> None:
    """Qualité par run (warmup compris) APRÈS le timing.

    - Run VAD avec ``fusion_reliable`` false : ``quality_interpretable=false``
      et toutes les métriques WER/CER/exact de CE run passent à None, exclues
      des agrégats (même règle que eval/vad_chunk_validate.py).
    - ``compare_ids_enabled=false`` (VAD en_long_58) : ``ids_vs_hf`` n'est
      JAMAIS calculé ; ``ids_comparison_note`` explicite et IDs bruts conservés
      pour trace seulement.
    """
    for run in [hot["warmup"]] + hot["runs"]:
        fusion_reliable = run.get("fusion_reliable")
        if fusion_reliable is False:
            run["quality_interpretable"] = False
            run["quality"] = dict(EMPTY_QUALITY)
        else:
            if fusion_reliable is True:
                run["quality_interpretable"] = True
            run["quality"] = compute_run_quality(transcript, run.get("text"), hf_reference)
        interpretable = run.get("quality_interpretable", True)
        if not compare_ids_enabled:
            run["ids_comparison_note"] = ids_comparison_note or VAD_IDS_NOTE
        elif interpretable and hf_reference and hf_reference.get("generated_ids"):
            run["ids_vs_hf"] = compare_ids(
                run.get("generated_ids"),
                hf_reference["generated_ids"],
                hf_reference.get("prompt_tokens"),
            )
    hot["quality_median"] = aggregate_quality(hot["runs"])
    hot["quality_runs_excluded"] = sum(
        1 for run in hot["runs"] if run.get("quality_interpretable") is False
    )


# ---------------------------------------------------------------------------
# Manifeste, plan, commandes enfant
# ---------------------------------------------------------------------------

def load_manifest(path: Path) -> dict:
    """Retourne {nom_clip: clip} depuis le manifeste de validation."""
    path = Path(path)
    doc = json.loads(path.read_text(encoding="utf-8"))
    clips = doc.get("clips") if isinstance(doc, dict) else None
    if isinstance(clips, list):
        return {
            clip["name"]: clip
            for clip in clips
            if isinstance(clip, dict) and clip.get("name")
        }
    if isinstance(clips, dict):
        return clips
    raise ValueError(f"manifeste sans section « clips » exploitable : {display_path(path)}")


def asset_paths(assets_dir: Path, case: dict) -> dict:
    assets_dir = Path(assets_dir)
    return {
        "encoder": assets_dir / case["encoder"] / "encoder.aimodel",
        "chunks": [
            assets_dir / "pal4" / "chunk0" / "decoder.aimodel",
            assets_dir / "pal4" / "chunk1" / "decoder.aimodel",
        ],
        "lm_head": assets_dir / "lmhead" / "lmhead.aimodel",
    }


def find_missing_assets(args) -> list:
    """Liste des assets requis absents (encodeurs, chunks, lm_head, model_dir).

    Factorisé entre --dry-run et le run réel : le parent refuse AVANT de
    lancer les longs runs HF si un asset ANE manque.
    """
    missing = []
    for case in CASES:
        paths = asset_paths(args.assets_dir, case)
        candidates = [("encoder", paths["encoder"]), ("lm_head", paths["lm_head"])]
        candidates += [
            (f"chunk{index}", chunk) for index, chunk in enumerate(paths["chunks"])
        ]
        for label, path in candidates:
            if not Path(path).exists():
                missing.append(f"{case['name']}:{label}={display_path(path)}")
    if not Path(args.model_dir).is_dir():
        missing.append(f"model_dir={display_path(args.model_dir)}")
    return missing


@dataclass
class ChildSpec:
    config: dict
    case: dict
    clip: dict


def plan_children(args, manifest: dict) -> list:
    """Plan strict : configs dans l'ordre (HF d'abord puis ANE), cas dans
    l'ordre ; un enfant par config ET par cas."""
    missing = [case["name"] for case in CASES if case["name"] not in manifest]
    if missing:
        raise ValueError(
            "cas du protocole absents du manifeste "
            f"{display_path(args.manifest)} : {', '.join(missing)}"
        )
    plan = []
    for config in CONFIGS:
        for case in CASES:
            plan.append(ChildSpec(config=config, case=case, clip=manifest[case["name"]]))
    return plan


def child_output_path(args, config_name: str, case_name: str) -> Path:
    return Path(args.output_dir) / config_name / f"{case_name}.json"


def child_argv(spec: ChildSpec, args, parent_start: float, output_path: Path, hf_json_path) -> list:
    argv = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--child",
        "--config", spec.config["name"],
        "--case", spec.case["name"],
        "--parent-start", repr(float(parent_start)),
        "--manifest", str(args.manifest),
        "--model-dir", str(args.model_dir),
        "--assets-dir", str(args.assets_dir),
        "--runs", str(args.runs),
        "--max-new", str(args.max_new),
        "--ctx", str(args.ctx),
        "--prefill-qlen", str(args.prefill_qlen),
        "--output", str(output_path),
    ]
    if hf_json_path is not None:
        argv += ["--hf-json", str(hf_json_path)]
    return argv


# ---------------------------------------------------------------------------
# Campagne parent
# ---------------------------------------------------------------------------

def campaign_metadata(
    args,
    swap=None,
    load=None,
    derogations=(),
    sysctl_reader=read_sysctl,
    cpu_idle=None,
    active_processes=None,
) -> dict:
    if swap is None:
        swap = read_swap_usage()
    if load is None:
        load = read_loadavg()
    if cpu_idle is None:
        cpu_idle = measure_cpu_idle()
    if active_processes is None:
        active_processes = find_active_ane_processes()
    tree_sha, n_files = source_tree_sha256(PROJECT_ROOT)
    cpu_brand = sysctl_reader("machdep.cpu.brand_string")
    hw_memsize = sysctl_reader("hw.memsize")
    memsize_bytes = None
    if hw_memsize["value"]:
        try:
            memsize_bytes = int(hw_memsize["value"])
        except ValueError:
            memsize_bytes = None
    return {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "source_revision": SOURCE_REVISION,
        "coreai_models_commit": COREAI_MODELS_COMMIT,
        "source_tree_sha256": tree_sha,
        "source_tree_files": n_files,
        "source_tree_algorithm": SOURCE_TREE_ALGORITHM,
        "machine": {
            "system": platform.system(),
            "machine": platform.machine(),
            "release": platform.release(),
            "cpu_brand": cpu_brand["value"],
            "cpu_brand_error": cpu_brand["error"],
            "memsize_bytes": memsize_bytes,
            "memsize_error": hw_memsize["error"],
        },
        "python_version": platform.python_version(),
        "dtype": "float16",
        "runs": args.runs,
        "swap": swap,
        "loadavg": load,
        "loadavg_role": "informatif uniquement ; ne bloque pas la campagne",
        "cpu_idle": cpu_idle,
        "active_processes": active_processes,
        "preconditions_compliant": not derogations,
        "derogations": list(derogations),
        "powermetrics": {
            "requested": bool(getattr(args, "powermetrics", False)),
            "parsed": False,
            "alignment_valid": False,
            "alignment_grade": "absolute_receipt_wall_clock/1",
            "validated_children": [],
            "note": POWERMETRICS_NOTE,
        },
        "resume_requested": bool(getattr(args, "resume", False)),
        "resumed_children": [],
        "resume_warnings": [],
        "memory_method": MEMORY_METHOD,
        "manifest": display_path(args.manifest),
        "output_dir": display_path(args.output_dir),
        "log_dir": display_path(args.log_dir),
        "model_dir": display_path(args.model_dir),
        "assets_dir": display_path(args.assets_dir),
    }


def validate_resume_doc(doc, spec: ChildSpec, args, meta: dict) -> tuple[list, list]:
    """Contrôle un JSON avant ``--resume`` ; retourne (erreurs, avertissements).

    Les anciens JSON /3 restent utilisables pour un résumé DE DIAGNOSTIC, mais
    leurs empreintes et captures legacy non vérifiées sont signalées. Toute
    reprise rend de toute façon ``release_metrics_complete=false`` : elle mélange
    nécessairement des enfants de campagnes différentes.
    """
    errors, warnings = [], []
    label = f"{spec.config['name']}/{spec.case['name']}"
    if not isinstance(doc, dict):
        return [f"{label} : JSON repris non objet"], warnings
    schema = doc.get("schema")
    if schema not in RESUMABLE_SCHEMAS:
        errors.append(f"{label} : schéma {schema!r} non reprenable")
    elif schema != SCHEMA:
        warnings.append(
            f"{label} : schéma legacy {schema} "
            "(scopes cold/powermetrics et timestamps absolus potentiellement différents)"
        )
    expected_kind = "hf" if spec.config["kind"] == "hf" else f"ane-{spec.case['mode']}"
    expected = {
        "config": spec.config["name"],
        "case": spec.case["name"],
        "kind": expected_kind,
        "runs_requested": args.runs,
        "max_new": args.max_new,
        "ctx": args.ctx,
        "prefill_qlen": args.prefill_qlen,
        "source_revision": SOURCE_REVISION,
        "coreai_models_commit": COREAI_MODELS_COMMIT,
        "dtype": "float16",
    }
    if spec.config["kind"] == "ane":
        expected.update({
            "spec_draft": spec.config["spec_draft"],
            "fallback": "none",
            "encoder": spec.case["encoder"],
            "t_mel": spec.case["t_mel"],
        })
    for field, value in expected.items():
        if doc.get(field) != value:
            errors.append(f"{label} : {field}={doc.get(field)!r}, attendu {value!r}")
    runs = doc.get("runs")
    if not isinstance(runs, list) or len(runs) != args.runs:
        errors.append(f"{label} : runs absents ou nombre différent de {args.runs}")
    if not isinstance(doc.get("warmup"), dict):
        errors.append(f"{label} : warmup absent")
    if doc.get("preconditions_compliant") is not True:
        errors.append(f"{label} : preconditions_compliant n'est pas true")
    source_sha = doc.get("source_tree_sha256")
    current_sha = meta.get("source_tree_sha256")
    if source_sha and current_sha and source_sha != current_sha:
        errors.append(f"{label} : source_tree_sha256 différent du code actuel")
    elif not source_sha:
        warnings.append(f"{label} : source_tree_sha256 absent (JSON legacy)")
    if getattr(args, "powermetrics", False):
        pm = doc.get("powermetrics")
        if not isinstance(pm, dict):
            warnings.append(f"{label} : capture powermetrics absente")
        elif pm.get("capture_valid") is False:
            warnings.append(
                f"{label} : capture powermetrics invalide ({pm.get('error') or 'raison legacy'})"
            )
        elif pm.get("capture_valid") is not True:
            raw_path = pm.get("log")
            raw = None
            if raw_path:
                try:
                    raw = Path(raw_path).expanduser().read_bytes()
                except OSError:
                    pass
            _valid, raw_error = inspect_powermetrics_raw(raw)
            if raw is not None and raw_error:
                warnings.append(f"{label} : capture powermetrics legacy invalide ({raw_error})")
            else:
                warnings.append(
                    f"{label} : capture powermetrics legacy sans capture_valid vérifiable"
                )
        elif not pm.get("raw_sha256"):
            warnings.append(f"{label} : capture powermetrics sans SHA256")
    return errors, warnings


def _terminate_child_process(proc) -> None:
    """Arrête un enfant et son groupe sans toucher au groupe du parent."""
    poll = getattr(proc, "poll", None)
    if callable(poll) and poll() is not None:
        return
    _signal_group(proc, signal.SIGINT)
    try:
        proc.wait(timeout=5)
        return
    except subprocess.TimeoutExpired:
        pass
    _signal_group(proc, signal.SIGKILL)
    try:
        proc.wait(timeout=5)
    except subprocess.TimeoutExpired:
        pass


def run_child_monitored(
    argv,
    log_path: Path,
    pm_context=None,
    pm_log_path: Path | None = None,
    popen=subprocess.Popen,
    clock=time.perf_counter,
    sleep=time.sleep,
    poll_interval=POWERMETRICS_POLL_SECONDS,
) -> dict:
    """Lance un enfant et interrompt celui-ci si powermetrics défaille."""
    started = clock()
    pm_error = None
    with open(log_path, "wb") as log_handle:
        child = popen(
            argv,
            stdout=log_handle,
            stderr=subprocess.STDOUT,
            process_group=0,
        )
        try:
            while True:
                if pm_context is not None:
                    pm_error = powermetrics_runtime_error(
                        pm_context[0], pm_context[1], pm_log_path
                    )
                returncode = child.poll()
                if pm_error and returncode is None:
                    _terminate_child_process(child)
                    returncode = child.poll()
                    if returncode is None:
                        returncode = 1
                    break
                if returncode is not None:
                    break
                sleep(poll_interval)
        except BaseException:
            _terminate_child_process(child)
            raise
    if pm_context is not None and pm_error is None:
        pm_error = powermetrics_runtime_error(
            pm_context[0], pm_context[1], pm_log_path
        )
    return {
        "returncode": returncode,
        "parent_wall_seconds": clock() - started,
        "powermetrics_error": pm_error,
    }


def run_campaign(
    args,
    meta=None,
    runner=None,
    clock=time.perf_counter,
    popen=subprocess.Popen,
    sudo_runner=subprocess.run,
    child_popen=subprocess.Popen,
    pm_startup_grace=POWERMETRICS_STARTUP_GRACE_SECONDS,
    poll_interval=POWERMETRICS_POLL_SECONDS,
    sleep_func=time.sleep,
    monotonic=time.monotonic,
) -> int:
    """Exécute les neuf enfants séquentiellement, avec reprise explicite.

    ``runner`` est conservé pour les tests factices. En production (``None``),
    l'enfant est surveillé avec ``run_child_monitored``. ``--resume`` réutilise
    uniquement des JSON compatibles ; le résumé obtenu est toujours marqué
    diagnostique/incomplet afin de ne jamais faire passer une campagne mixte
    pour la mesure de release complète.
    """
    manifest = load_manifest(args.manifest)
    plan = plan_children(args, manifest)
    if meta is None:
        meta = campaign_metadata(args)
    meta.setdefault("resumed_children", [])
    meta.setdefault("resume_warnings", [])
    meta["resume_requested"] = bool(getattr(args, "resume", False))
    log_dir = Path(args.log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    # Un ancien résumé ne doit jamais survivre à une campagne interrompue.
    for summary_name in ("summary.json", "summary.md"):
        try:
            (Path(args.output_dir) / summary_name).unlink(missing_ok=True)
        except OSError:
            pass
    results = {}
    for spec in plan:
        config_name = spec.config["name"]
        case_name = spec.case["name"]
        label = f"{config_name}/{case_name}"
        output_path = child_output_path(args, config_name, case_name)
        if getattr(args, "resume", False) and output_path.exists():
            try:
                doc = json.loads(output_path.read_text(encoding="utf-8"))
            except (OSError, ValueError) as error:
                print(f"ERREUR reprise {label} : {error}", file=sys.stderr)
                return 2
            errors, warnings = validate_resume_doc(doc, spec, args, meta)
            if errors:
                for error in errors:
                    print(f"ERREUR reprise {label} : {error}", file=sys.stderr)
                return 2
            results[(config_name, case_name)] = doc
            meta["resumed_children"].append(label)
            meta["resume_warnings"].extend(warnings)
            print(f"{label} : JSON existant réutilisé (--resume, diagnostic)", flush=True)
            continue
        hf_json_path = (
            None
            if spec.config["kind"] == "hf"
            else child_output_path(args, HF_CONFIG, case_name)
        )
        if spec.config["kind"] == "ane" and (HF_CONFIG, case_name) not in results:
            print(f"ERREUR : référence HF absente pour {label}", file=sys.stderr)
            return 2
        log_path = log_dir / f"{config_name}__{case_name}.log"
        pm_log_path = log_dir / f"{config_name}__{case_name}.powermetrics.raw"
        pm_context = None
        pm_info = None
        if getattr(args, "powermetrics", False):
            if not powermetrics_sudo_ready(runner=sudo_runner):
                print(
                    f"ERREUR : timestamp sudo expiré avant l'enfant {label}. "
                    "Relancez tools/run_release_benchmark.sh dans le même terminal ; "
                    "le wrapper renouvelle sudo -v et son keepalive sans prompt Python.",
                    file=sys.stderr,
                )
                return 2
            try:
                pm_context = start_powermetrics(pm_log_path, popen=popen)
                startup_error = wait_powermetrics_ready(
                    pm_context[0],
                    pm_context[1],
                    pm_log_path,
                    grace_seconds=pm_startup_grace,
                    clock=monotonic,
                    sleep=sleep_func,
                )
            except Exception as error:
                startup_error = f"démarrage impossible : {error}"
            if startup_error:
                if pm_context is not None:
                    stop_powermetrics(pm_context[0], pm_context[1], pm_log_path)
                    pm_context = None
                print(
                    f"ERREUR : powermetrics invalide avant {label} : {startup_error} ; "
                    "AUCUN enfant lancé. Brut : "
                    f"{display_path(pm_log_path)}. Relancez le wrapper dans le même "
                    "terminal après sudo -v.",
                    file=sys.stderr,
                )
                return 2
        parent_start = clock()
        argv = child_argv(spec, args, parent_start, output_path, hf_json_path)
        child_error = None
        monitor_error = None
        parent_wall = 0.0
        doc = None
        try:
            # Empêche qu'un ancien JSON survive à un enfant qui échoue.
            if output_path.exists():
                output_path.unlink()
            if runner is None:
                outcome = run_child_monitored(
                    argv,
                    log_path,
                    pm_context=pm_context,
                    pm_log_path=pm_log_path,
                    popen=child_popen,
                    clock=clock,
                    sleep=sleep_func,
                    poll_interval=poll_interval,
                )
                returncode = outcome["returncode"]
                parent_wall = outcome["parent_wall_seconds"]
                monitor_error = outcome["powermetrics_error"]
            else:
                started = clock()
                with open(log_path, "wb") as log_handle:
                    proc = runner(argv, stdout=log_handle, stderr=subprocess.STDOUT)
                parent_wall = clock() - started
                returncode = proc.returncode
            if returncode != 0:
                child_error = f"code enfant {returncode}"
            else:
                doc = json.loads(output_path.read_text(encoding="utf-8"))
        except Exception as error:
            child_error = str(error)
        finally:
            if pm_context is not None:
                pm_info = stop_powermetrics(pm_context[0], pm_context[1], pm_log_path)
        pm_error = None
        if pm_info is not None and not pm_info.get("capture_valid", False):
            pm_error = pm_info.get("error") or "capture powermetrics invalide"
        if child_error or monitor_error or pm_error:
            for error in (child_error, monitor_error, pm_error):
                if error:
                    print(f"ERREUR {label} : {error}", file=sys.stderr)
            print(f"Log brut : {display_path(log_path)}", file=sys.stderr)
            try:
                output_path.unlink(missing_ok=True)
            except OSError:
                pass
            return 2 if (monitor_error or pm_error) and not child_error else 1
        if pm_info is not None:
            try:
                from eval.powermetrics_release import validate_capture

                pm_info = validate_capture(
                    pm_log_path,
                    timing_path_for(pm_log_path),
                    doc,
                    pm_info,
                )
            except Exception as error:  # un validateur en échec ne doit jamais donner parsed=true
                pm_info.update({
                    "parsed": False,
                    "format_valid": False,
                    "alignment_valid": False,
                    "error": f"validateur release en échec : {type(error).__name__}: {error}",
                })
        doc["parent_wall_seconds"] = parent_wall
        doc["powermetrics"] = pm_info
        doc["preconditions_compliant"] = meta.get("preconditions_compliant")
        doc["derogations"] = meta.get("derogations", [])
        doc["campaign_generated_at_utc"] = meta.get("generated_at_utc")
        doc["source_tree_sha256"] = meta.get("source_tree_sha256")
        doc["source_tree_files"] = meta.get("source_tree_files")
        atomic_write_json(output_path, doc)
        results[(config_name, case_name)] = doc
        median = doc.get("wall_median_seconds")
        print(
            f"{label} : médiane "
            f"{median if median is None else format(median, '.3f')} s, "
            f"cold {doc.get('cold_wall_seconds')} s, parent wall {parent_wall:.3f} s",
            flush=True,
        )
    if getattr(args, "powermetrics", False):
        validated_labels = []
        for (config_name, case_name), doc in sorted(results.items()):
            pm = doc.get("powermetrics") or {}
            if pm.get("parsed") is True and pm.get("alignment_valid") is True:
                validated_labels.append(f"{config_name}/{case_name}")
        powermetrics_meta = meta.setdefault("powermetrics", {})
        powermetrics_meta["parsed"] = bool(results) and len(validated_labels) == len(results)
        powermetrics_meta["alignment_valid"] = powermetrics_meta["parsed"]
        powermetrics_meta["alignment_grade"] = "absolute_receipt_wall_clock/1"
        powermetrics_meta["validated_children"] = validated_labels
        powermetrics_meta["note"] = POWERMETRICS_NOTE
    summary = build_summary(results, meta)
    atomic_write_json(Path(args.output_dir) / "summary.json", summary)
    atomic_write_text(Path(args.output_dir) / "summary.md", render_summary_md(summary))
    print(f"Résumé : {display_path(Path(args.output_dir) / 'summary.md')}", flush=True)
    return 0


# ---------------------------------------------------------------------------
# Résumé
# ---------------------------------------------------------------------------

REQUIRED_ROW_FIELDS = (
    "cold_wall_seconds",
    "wall_median_seconds",
    "wall_min_seconds",
    "wall_max_seconds",
    "rtf_median",
    "decode_tokens_per_second_median",
    "max_rss_bytes",
)


def _fusion_status(doc) -> bool | None:
    """True si tous les runs VAD ont une fusion fiable, False si au moins un
    run non fiable, None si le cas n'est pas VAD."""
    statuses = []
    warmup = doc.get("warmup")
    candidates = ([warmup] if isinstance(warmup, dict) else []) + (doc.get("runs") or [])
    for run in candidates:
        if isinstance(run, dict) and run.get("fusion_reliable") is not None:
            statuses.append(bool(run["fusion_reliable"]))
    if not statuses:
        return None
    return all(statuses)


def build_summary(results: dict, meta: dict) -> dict:
    """Agrège les JSON enfants + avertissements visibles + compliance.

    release_metrics_complete=false tant que : preconditions non conformes,
    powermetrics non demandé ou parsed=false, métriques requises absentes, runs non
    identiques, fusion non fiable ou référence HF instable.
    """
    table = {}
    warnings = []
    reasons = []
    for (config_name, case_name), doc in sorted(results.items()):
        label = f"{config_name}/{case_name}"
        memory = doc.get("memory") or {}
        quality = doc.get("quality_median") or {}
        hf_reference = doc.get("hf_reference") or None
        fusion_status = _fusion_status(doc)
        excluded = doc.get("quality_runs_excluded")
        if excluded is None:
            excluded = quality.get("n_runs_excluded")
        identical = doc.get("texts_ids_identical_across_runs")
        hf_stable = (hf_reference or {}).get("stable") if hf_reference else None
        row = {
            "kind": doc.get("kind"),
            "cold_wall_seconds": doc.get("cold_wall_seconds"),
            "parent_wall_seconds": doc.get("parent_wall_seconds"),
            "wall_median_seconds": doc.get("wall_median_seconds"),
            "wall_min_seconds": doc.get("wall_min_seconds"),
            "wall_max_seconds": doc.get("wall_max_seconds"),
            "rtf_median": doc.get("rtf_median"),
            "rtf_min": doc.get("rtf_min"),
            "rtf_max": doc.get("rtf_max"),
            "decode_tokens_per_second_median": doc.get("decode_tokens_per_second_median"),
            "generated_tokens_median": doc.get("generated_tokens_median"),
            "quality_median": doc.get("quality_median"),
            "texts_ids_identical_across_runs": identical,
            "planning_seconds": doc.get("planning_seconds"),
            "validation_seconds": doc.get("validation_seconds"),
            "load_seconds": doc.get("load_seconds"),
            "max_rss_bytes": memory.get("max_rss_bytes"),
            "powermetrics": doc.get("powermetrics"),
            "hf_reference": hf_reference,
            "hf_reference_stable": hf_stable,
            "fusion_reliable": fusion_status,
            "quality_runs_excluded": excluded,
            "ids_comparison_note": doc.get("ids_comparison_note"),
        }
        table.setdefault(config_name, {})[case_name] = row
        # Avertissements VISIBLES (repris dans summary.md, pas seulement JSON).
        if identical is False:
            warnings.append(
                f"{label} : texts_ids_identical_across_runs=false — runs non "
                "identiques, médiane à interpréter avec prudence (voir min/max)"
            )
        if fusion_status is False:
            warnings.append(
                f"{label} : fusion VAD non fiable sur au moins un run — "
                "WER/CER/exact de ce run mis à None et exclus des agrégats "
                "(quality_interpretable=false)"
            )
        if hf_reference and hf_stable is False:
            warnings.append(
                f"{label} : référence HF instable (texts_ids_identical_across_runs="
                "false côté HF) — la comparaison vs HF n'est PAS stable"
            )
        # Métriques requises pour la release.
        for field in REQUIRED_ROW_FIELDS:
            if row.get(field) is None:
                reasons.append(f"{label} : métrique requise absente : {field}")
        if quality.get("wer_truth") is None:
            reasons.append(
                f"{label} : WER vérité absent (transcript manquant ou runs "
                "exclus pour fusion non fiable)"
            )
        if str(doc.get("kind") or "").startswith("ane"):
            if not hf_reference:
                reasons.append(
                    f"{label} : référence HF de la campagne absente "
                    "(WER/CER vs HF impossibles)"
                )
            elif quality.get("wer_vs_hf") is None:
                reasons.append(
                    f"{label} : WER vs HF absent (runs exclus ou référence inutilisable)"
                )
    if not meta.get("preconditions_compliant", False):
        derogations = meta.get("derogations") or []
        detail = " ; ".join(derogations) if derogations else "aucune détaillée"
        reasons.insert(
            0, f"preconditions_compliant=false (dérogations swap/CPU/ANE/runs : {detail})"
        )
    powermetrics_meta = meta.get("powermetrics") or {}
    if powermetrics_meta.get("parsed") is not True:
        reasons.append(
            "powermetrics parsed=false : format de puissance non validé, aucune "
            "métrique de puissance exploitable pour la release"
        )
    elif powermetrics_meta.get("requested") is not True:
        reasons.append(
            "powermetrics non demandé : la métrique de puissance requise pour "
            "la release est absente, même si parsed=true"
        )
    elif powermetrics_meta.get("alignment_valid") is not True:
        reasons.append(
            "powermetrics alignment_valid=false : les fenêtres chaudes absolues "
            "ne sont pas validées pour la release"
        )
    if powermetrics_meta.get("requested"):
        for (config_name, case_name), doc in sorted(results.items()):
            label = f"{config_name}/{case_name}"
            pm = doc.get("powermetrics")
            if not isinstance(pm, dict):
                reasons.append(f"{label} : capture powermetrics brute absente")
            elif pm.get("capture_valid") is False:
                reasons.append(
                    f"{label} : capture powermetrics invalide "
                    f"({pm.get('error') or 'raison non documentée'})"
                )
            elif pm.get("capture_valid") is not True:
                reasons.append(
                    f"{label} : capture powermetrics legacy non vérifiable "
                    "(champ capture_valid absent)"
                )
            elif not pm.get("raw_sha256"):
                reasons.append(f"{label} : SHA256 de la capture powermetrics absent")
            elif pm.get("parsed") is not True:
                reasons.append(
                    f"{label} : powermetrics parsed=false ({pm.get('error') or 'format non validé'})"
                )
            elif pm.get("alignment_valid") is not True:
                reasons.append(f"{label} : alignement powermetrics absolu non validé")
            elif not pm.get("timing_sha256"):
                reasons.append(f"{label} : SHA256 du sidecar de réception absent")
            elif not pm.get("hot_all"):
                reasons.append(f"{label} : fenêtre chaude powermetrics absente")
    resumed = meta.get("resumed_children") or []
    if meta.get("resume_requested") or resumed:
        reasons.append(
            f"mode --resume demandé ({len(resumed)} enfant(s) réutilisé(s)) : "
            "résumé diagnostique uniquement ; relancer avec --full pour la release"
        )
        for warning in meta.get("resume_warnings") or []:
            reasons.append(f"reprise : {warning}")
    if warnings:
        reasons.append(
            f"{len(warnings)} avertissement(s) de stabilité/qualité — voir le champ warnings"
        )
    summary = {"schema": SCHEMA, "campaign": "gpu-vs-ane"}
    summary.update(meta)
    summary["configs"] = [config["name"] for config in CONFIGS]
    summary["cases"] = [case["name"] for case in CASES]
    summary["results"] = table
    summary["warnings"] = warnings
    summary["release_metrics_reasons"] = reasons
    summary["release_metrics_complete"] = not reasons
    summary["notes"] = list(NOTES)
    return summary


def _fmt(value, nd=3, pct=False):
    if value is None:
        return "—"
    if pct:
        return f"{float(value) * 100:.1f} %"
    return f"{float(value):.{nd}f}"


def _fmt_gio(bytes_value) -> str:
    if not isinstance(bytes_value, (int, float)) or isinstance(bytes_value, bool):
        return "—"
    return f"{bytes_value / 1024 ** 3:.2f}"


def render_summary_md(summary: dict) -> str:
    lines = []
    add = lines.append
    add("# Benchmark de release — GPU (HF MPS FP16) vs ANE")
    add("")
    add(f"Campagne générée le {summary.get('generated_at_utc')} (UTC).")
    add("")
    machine = summary.get("machine") or {}
    add(f"- Machine : {machine.get('system')} {machine.get('machine')} "
        f"(release {machine.get('release')}), Python {summary.get('python_version')}")
    if machine.get("cpu_brand"):
        add(f"- CPU : {machine.get('cpu_brand')} ; mémoire : {_fmt_gio(machine.get('memsize_bytes'))} Gio")
    add(f"- Révision source : `{summary.get('source_revision')}` ; "
        f"coreai-models : `{summary.get('coreai_models_commit')}`")
    add(f"- source_tree_sha256 : `{summary.get('source_tree_sha256')}` "
        f"({summary.get('source_tree_files')} fichiers)")
    add(f"- Algorithme source_tree : {summary.get('source_tree_algorithm')}")
    add(f"- dtype figé : {summary.get('dtype')} ; runs à chaud : {summary.get('runs')}")
    swap = summary.get("swap") or {}
    cpu_idle = summary.get("cpu_idle") or {}
    active_processes = summary.get("active_processes") or {}
    add(f"- Swap used : {swap.get('used_bytes')} octets")
    add(f"- Loadavg (informatif, non bloquant) : {summary.get('loadavg')}")
    add(
        f"- CPU idle : médiane {cpu_idle.get('median_idle_percent')} % "
        f"(seuil {cpu_idle.get('threshold_percent')} %), échantillons "
        f"{cpu_idle.get('samples_percent')}, minimum {cpu_idle.get('min_idle_percent')} %"
    )
    add(f"- Méthode CPU : {cpu_idle.get('method')} ; erreur : {cpu_idle.get('error')}")
    add(f"- Processus ANE/benchmark au pré-vol : {active_processes.get('processes')} "
        f"; erreur : {active_processes.get('error')}")
    add(f"- **preconditions_compliant : {summary.get('preconditions_compliant')}** "
        "(swap/CPU idle/processus ANE/runs)")
    for derogation in summary.get("derogations") or []:
        add(f"  - Dérogation : {derogation}")
    add(f"- **release_metrics_complete : {summary.get('release_metrics_complete')}**")
    resumed = summary.get("resumed_children") or []
    if resumed:
        add(f"- Enfants réutilisés via `--resume` (diagnostic uniquement) : {resumed}")
    for reason in summary.get("release_metrics_reasons") or []:
        add(f"  - Raison de non-complétude : {reason}")
    add("")
    add("## Avertissements")
    add("")
    warnings = summary.get("warnings") or []
    if warnings:
        for warning in warnings:
            add(f"- ⚠ {warning}")
    else:
        add("- Aucun.")
    add("")
    add("## Résultats (runs chauds, même process, warmup ignoré)")
    add("")
    add("| Config | Cas | Cold (s) | Médiane (s) | RTF | Min (s) | Max (s) | tok/s | WER vérité | WER vs HF | Alertes |")
    add("|---|---|---|---|---|---|---|---|---|---|---|")
    for config_name in summary.get("configs") or []:
        for case_name in summary.get("cases") or []:
            row = (summary.get("results") or {}).get(config_name, {}).get(case_name)
            if not row:
                continue
            quality = row.get("quality_median") or {}
            alerts = []
            if row.get("texts_ids_identical_across_runs") is False:
                alerts.append("runs non identiques")
            if row.get("fusion_reliable") is False or row.get("quality_runs_excluded"):
                alerts.append("fusion non fiable, WER exclus")
            if row.get("hf_reference_stable") is False:
                alerts.append("réf. HF instable")
            add(
                f"| {config_name} | {case_name} "
                f"| {_fmt(row.get('cold_wall_seconds'), 2)} "
                f"| {_fmt(row.get('wall_median_seconds'))} "
                f"| {_fmt(row.get('rtf_median'))} "
                f"| {_fmt(row.get('wall_min_seconds'))} "
                f"| {_fmt(row.get('wall_max_seconds'))} "
                f"| {_fmt(row.get('decode_tokens_per_second_median'), 1)} "
                f"| {_fmt(quality.get('wer_truth'), pct=True)} "
                f"| {_fmt(quality.get('wer_vs_hf'), pct=True)} "
                f"| {' ; '.join(alerts) if alerts else '—'} |"
            )
    add("")
    add("## Mémoire / Puissance (par config et par cas)")
    add("")
    add("| Config | Cas | Max RSS (Gio) | Powermetrics | SHA256 brut |")
    add("|---|---|---|---|---|")
    for config_name in summary.get("configs") or []:
        for case_name in summary.get("cases") or []:
            row = (summary.get("results") or {}).get(config_name, {}).get(case_name)
            if not row:
                continue
            pm = row.get("powermetrics")
            if pm:
                capture_valid = pm.get("capture_valid")
                if capture_valid is False:
                    status = f"INVALIDE ({pm.get('raw_bytes')} octets) : {pm.get('error')}"
                elif capture_valid is None:
                    status = (
                        f"brut legacy non vérifié ({pm.get('raw_bytes')} octets), "
                        f"parsed={pm.get('parsed')}"
                    )
                else:
                    status = (
                        f"brut capturé ({pm.get('raw_bytes')} octets), "
                        f"parsed={pm.get('parsed')}, capture_valid=True"
                    )
                sha = pm.get("raw_sha256")
                sha_cell = f"`{sha[:16]}…`" if sha else "—"
            else:
                status = "non capturé"
                sha_cell = "—"
            add(
                f"| {config_name} | {case_name} "
                f"| {_fmt_gio(row.get('max_rss_bytes'))} "
                f"| {status} | {sha_cell} |"
            )
    add("")
    add("SHA256 tronqué à 16 caractères dans ce tableau ; valeur complète dans "
        "`summary.json`. Max RSS = RSS du processus enfant, PAS la mémoire "
        "unifiée ANE exhaustive. parsed=true exige la validation du format, du "
        "sidecar de réception et de l'alignement absolu des runs chauds.")
    add("")
    validated_power = []
    for config_name in summary.get("configs") or []:
        for case_name in summary.get("cases") or []:
            row = (summary.get("results") or {}).get(config_name, {}).get(case_name) or {}
            pm = row.get("powermetrics") or {}
            if pm.get("parsed") is True and pm.get("hot_all"):
                validated_power.append((config_name, case_name, pm))
    if validated_power:
        add("## Puissance validée sur les fenêtres chaudes absolues")
        add("")
        add("| Config | Cas | Combiné W | CPU W | ANE W | GPU usage W | GPU actif % | J/run | Couverture | Gigue max (s) |")
        add("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|")
        for config_name, case_name, pm in validated_power:
            energy = pm.get("energy") or {}
            hot = pm["hot_all"]
            add(
                f"| {config_name} | {case_name} "
                f"| {_fmt(energy.get('combined_power_mean_w'))} "
                f"| {_fmt(energy.get('cpu_power_mean_w'))} "
                f"| {_fmt(energy.get('ane_power_mean_w'))} "
                f"| {_fmt(energy.get('gpu_usage_power_mean_w'))} "
                f"| {_fmt(energy.get('gpu_active_residency_mean_percent'), 2)} "
                f"| {_fmt(energy.get('energy_per_hot_run_j'), 2)} "
                f"| {_fmt(float(hot.get('coverage_ratio') or 0.0) * 100.0, 2)} % "
                f"| {_fmt(pm.get('receipt_jitter_max_seconds'))} |"
            )
        add("")
        add("Puissances estimées par powermetrics ; énergie système pendant les runs, "
            "CPU et arrière-plan inclus, pas énergie du modèle seul ni preuve d'exclusivité ANE.")
        add("")
    add("## Notes de protocole")
    add("")
    for note in summary.get("notes") or []:
        add(f"- {note}")
    add("")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Dry-run
# ---------------------------------------------------------------------------

def dry_run(args) -> int:
    """Affiche le plan SANS imports lourds ni mesures swap/CPU/processus."""
    try:
        manifest = load_manifest(args.manifest)
        plan = plan_children(args, manifest)
    except (OSError, ValueError) as error:
        print(f"ERREUR dry-run : {error}", file=sys.stderr)
        return 2
    missing_assets = find_missing_assets(args)
    print("PLAN DRY-RUN (aucun module lourd chargé, swap/CPU/processus non mesurés)")
    print(f"  manifeste   : {display_path(args.manifest)}")
    print(f"  output-dir  : {display_path(args.output_dir)}")
    print(f"  log-dir     : {display_path(args.log_dir)} (hors dépôt)")
    print(f"  model-dir   : {display_path(args.model_dir)}")
    print(f"  assets-dir  : {display_path(args.assets_dir)}")
    print(f"  runs chauds : {args.runs} (warmup froid ignoré pour la médiane)")
    if getattr(args, "resume", False):
        print("  reprise --resume : JSON compatibles réutilisés ; résumé DIAGNOSTIC incomplet")
    print(f"  max_new={args.max_new} ctx={args.ctx} prefill_qlen={args.prefill_qlen}")
    print("  exécution strictement séquentielle, un sous-processus par config ET par cas :")
    for spec in plan:
        mode = spec.case["mode"]
        if spec.config["kind"] == "hf":
            detail = "HF direct complet (mps, fp16)"
        elif mode == "vad":
            detail = f"ANE VAD {spec.case['encoder']}/t_mel{spec.case['t_mel']} spec_draft={spec.config['spec_draft']} fallback=none"
        else:
            detail = f"ANE direct {spec.case['encoder']}/t_mel{spec.case['t_mel']} spec_draft={spec.config['spec_draft']} fallback=none"
        hf_hint = "" if spec.config["kind"] == "hf" else f" --hf-json <json HF du cas {spec.case['name']}>"
        print(f"    {spec.config['name']} / {spec.case['name']} : {detail}{hf_hint}")
    if missing_assets:
        print("  Assets manquants (le run réel refusera AVANT tout enfant) :", file=sys.stderr)
        for item in missing_assets:
            print(f"    - {item}", file=sys.stderr)
        return 2
    print("  Tous les assets requis sont présents.")
    return 0


# ---------------------------------------------------------------------------
# Enfant : exécution d'une config sur un cas
# ---------------------------------------------------------------------------

def extract_hf_reference(hf_doc: dict, hf_json_path) -> dict:
    """Référence HF du JSON parent, nouveau ou reprise validée (run chaud n°0).

    Expose la STABILITÉ des runs HF et le SHA256 du JSON source. Une reprise
    reste explicitement identifiable et ne peut pas être confondue avec les
    anciennes références ``hf-mps``.
    """
    runs = hf_doc.get("runs") or []
    if runs:
        run, index = runs[0], 0
    else:
        run, index = hf_doc.get("warmup") or {}, -1
    identical = hf_doc.get("texts_ids_identical_across_runs")
    try:
        source_sha256 = hashlib.sha256(Path(hf_json_path).read_bytes()).hexdigest()
    except OSError:
        source_sha256 = None
    return {
        "text": run.get("text"),
        "generated_ids": run.get("generated_ids"),
        "prompt_tokens": run.get("prompt_tokens"),
        "source": (
            "campagne courante ou reprise --resume hf-mps-fp16 "
            "(jamais les anciennes références hf-mps)"
        ),
        "source_json": display_path(hf_json_path),
        "source_sha256": source_sha256,
        "run_index": index,
        "n_runs": len(runs),
        "texts_ids_identical_across_runs": identical,
        "stable": (bool(identical) if identical is not None else None),
    }


def memory_snapshot(vm_before, torch_module=None) -> dict:
    snapshot = {
        "max_rss_bytes": max_rss_bytes(),
        "vm_stat_before": vm_before,
        "vm_stat_after": vm_stat_snapshot(),
        "memory_method": MEMORY_METHOD,
        "mps_current_allocated_bytes": None,
        "mps_driver_allocated_bytes": None,
        "mps_note": "instantané courant en fin d'enfant, pas un pic",
    }
    mps = getattr(torch_module, "mps", None) if torch_module is not None else None
    if mps is not None:
        for field, getter in (
            ("mps_current_allocated_bytes", "current_allocated_memory"),
            ("mps_driver_allocated_bytes", "driver_allocated_memory"),
        ):
            fn = getattr(mps, getter, None)
            if fn is None:
                continue
            try:
                snapshot[field] = int(fn())
            except Exception:
                snapshot[field] = None
    return snapshot


def _base_result(args, spec_config, spec_case, audio_seconds) -> dict:
    return {
        "schema": SCHEMA,
        "config": spec_config["name"],
        "case": spec_case["name"],
        "mode": spec_case["mode"] if spec_config["kind"] == "ane" else "hf",
        "audio_seconds": float(audio_seconds),
        "runs_requested": args.runs,
        "max_new": args.max_new,
        "ctx": args.ctx,
        "prefill_qlen": args.prefill_qlen,
        "source_revision": SOURCE_REVISION,
        "coreai_models_commit": COREAI_MODELS_COMMIT,
        "dtype": "float16",
        "versions": package_versions(),
    }


def run_hf_child(args, clip, case, config, parent_start, vm_before) -> dict:
    """Enfant HF : modèle chargé une fois, WAV lu une fois hors timing ; à
    chaque appel, inputs recréés avec le même processor (preprocessing inclus,
    comme ANE), floats castés au device/dtype modèle, generate sous no_grad,
    batch_decode DANS le timing. Pas de empty_cache entre les runs."""
    import soundfile as sf
    import torch
    from transformers import AutoProcessor, VoxtralRealtimeForConditionalGeneration

    wav_path = Path(args.manifest).parent / clip["wav"]
    wav, sr = sf.read(str(wav_path), dtype="float32")
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    if sr != 16000:
        raise ValueError(f"{case['name']}: échantillonnage {sr} Hz au lieu de 16000")
    audio_seconds = len(wav) / sr

    load_started = time.perf_counter()
    model = VoxtralRealtimeForConditionalGeneration.from_pretrained(
        str(args.model_dir), dtype=torch.float16, device_map="mps"
    )
    model.eval()
    proc = AutoProcessor.from_pretrained(str(args.model_dir))
    device = next(model.parameters()).device
    load_seconds = time.perf_counter() - load_started

    def invoke():
        inputs = proc(wav, return_tensors="pt")
        inputs = {
            key: (
                value.to(device=device, dtype=model.dtype)
                if torch.is_tensor(value) and value.is_floating_point()
                else value.to(device)
                if torch.is_tensor(value)
                else value
            )
            for key, value in inputs.items()
        }
        generate_started = time.perf_counter()
        with torch.no_grad():
            generated = model.generate(
                **inputs,
                max_new_tokens=args.max_new,
                do_sample=False,
                num_beams=1,
            )
        generate_seconds = time.perf_counter() - generate_started
        generated_cpu = generated.detach().cpu()
        # batch_decode dans le timing (le wall entoure tout invoke()).
        text = proc.batch_decode(generated_cpu, skip_special_tokens=True)[0]
        ids = generated_cpu[0].tolist()
        # HF : IDs = prompt + tokens générés ; prompt_tokens enregistré.
        prompt_tokens = int(inputs["input_ids"].shape[1])
        generated_tokens = max(len(ids) - prompt_tokens, 0)
        return {
            "text": text,
            "generated_ids": ids,
            "prompt_tokens": prompt_tokens,
            "generated_tokens": generated_tokens,
            "generate_seconds": generate_seconds,
            "decode_seconds": None,
            "decode_tokens_per_second": (
                generated_tokens / generate_seconds if generate_seconds > 0 else None
            ),
            "mel_frames": int(inputs["input_features"].shape[-1]),
        }

    hot = measure_hot(invoke, args.runs, parent_start, audio_seconds=audio_seconds)
    attach_quality(hot, clip.get("transcript") or "")
    result = _base_result(args, config, case, audio_seconds)
    result.update({
        "kind": "hf",
        "device": "mps",
        "load_seconds": load_seconds,
        "planning_seconds": None,
        "validation_seconds": None,
        "hf_reference": None,
        "ids_comparison_note": None,
        "memory": memory_snapshot(vm_before, torch),
    })
    result.update(hot)
    return result


async def run_ane_child(args, clip, case, config, parent_start, hf_reference, vm_before) -> dict:
    """Enfant ANE : pipeline chargé une fois ; direct ou VAD selon le cas."""
    from runtime.ane_asset_identity import assets_fingerprint, runtime_fingerprint
    from runtime.ane_pipeline import AnePipeline, PipelineConfig
    from runtime.vad_chunking import read_pcm16_wav
    import torch

    wav_path = Path(args.manifest).parent / clip["wav"]
    wav, sr, _raw = read_pcm16_wav(wav_path, expected_sr=16000)
    audio_seconds = len(wav) / sr

    paths = asset_paths(args.assets_dir, case)
    assets_before = assets_fingerprint(args.model_dir, paths["encoder"], paths["chunks"], paths["lm_head"])
    runtime_before = runtime_fingerprint()

    pipe_config = PipelineConfig(
        model_dir=Path(args.model_dir),
        chunks=list(paths["chunks"]),
        encoder=paths["encoder"],
        lm_head=paths["lm_head"],
        t_mel=case["t_mel"],
        ctx=args.ctx,
        prefill_qlen=args.prefill_qlen,
        max_new=args.max_new,
    )
    pipeline = AnePipeline(pipe_config)

    planning_seconds = None
    validation_seconds = None
    segments = None
    plan_metrics = None
    if case["mode"] == "vad":
        # Planification UNE fois avant le warmup, avec les défauts du CLI ;
        # hors chaud mais incluse dans cold_wall_seconds. Jamais répétée.
        from eval.vad_chunk_validate import ProcessorValidator
        from runtime.vad_chunking import merge_vad_texts, plan_vad_segments

        planning_started = time.perf_counter()
        segments, plan_metrics = plan_vad_segments(wav, sr, **VAD_DEFAULTS)
        planning_seconds = time.perf_counter() - planning_started
        validator = ProcessorValidator(Path(args.model_dir))
        validation_started = time.perf_counter()
        validator.validate(wav, segments, case["t_mel"], args.ctx, args.max_new, 0)
        validation_seconds = time.perf_counter() - validation_started

    await pipeline.load(load_encoder=True)
    assets_after = assets_fingerprint(args.model_dir, paths["encoder"], paths["chunks"], paths["lm_head"])
    runtime_after = runtime_fingerprint()
    if assets_before != assets_after or runtime_before != runtime_after:
        raise RuntimeError("assets ou sources modifiés pendant le chargement ANE")

    if case["mode"] == "vad":
        async def invoke():
            # Tranches séquentielles via slices start_sample:end_sample avec le
            # même pipeline, puis fusion DANS le timing chaud. States/wrappers
            # recréés par le pipeline à chaque transcribe, jamais réutilisés.
            texts, ids_all, segment_rows = [], [], []
            generated_tokens = 0
            decode_seconds = 0.0
            prompt_tokens_sum = 0
            for meta in segments:
                sample = wav[meta["start_sample"]:meta["end_sample"]]
                result = await pipeline.transcribe(
                    sample,
                    sr,
                    spec_draft=config["spec_draft"],
                    max_new=args.max_new,
                    fallback="none",
                    seed=0,
                )
                timing = result["timing"]
                texts.append(result["text"])
                ids_all.extend(result["generated_ids"])
                generated_tokens += int(timing.get("generated_tokens") or 0)
                decode_seconds += float(timing.get("decode_seconds") or 0.0)
                prompt_tokens_sum += int(timing.get("prompt_tokens") or 0)
                segment_rows.append({
                    "index": meta["index"],
                    "start_sample": meta["start_sample"],
                    "end_sample": meta["end_sample"],
                    "text": result["text"],
                    "generated_ids": result["generated_ids"],
                    "generated_tokens": timing.get("generated_tokens"),
                    "decode_seconds": timing.get("decode_seconds"),
                    "total_seconds": timing.get("total_seconds"),
                })
            merged, seams, warnings = merge_vad_texts(texts, segments)
            # Même règle que eval/vad_chunk_validate.py : une fusion non fiable
            # invalide les métriques qualité de CE run (voir attach_quality).
            fusion_reliable = (not warnings) and all(
                seam.get("reliable", False) for seam in seams
            )
            return {
                "text": merged,
                # IDs bruts concaténés : TRACE SEULE, jamais comparés au HF
                # mono-passe (voir ids_comparison_note).
                "generated_ids": ids_all,
                # Somme des prompts des tranches : PAS un prompt mono-passe.
                "prompt_tokens_sum_segments": prompt_tokens_sum,
                "generated_tokens": generated_tokens,
                "decode_seconds": decode_seconds,
                "decode_tokens_per_second": (
                    generated_tokens / decode_seconds if decode_seconds > 0 else None
                ),
                "n_segments": len(segments),
                "segments": segment_rows,
                "fusion_seams": seams,
                "fusion_warnings": warnings,
                "fusion_reliable": bool(fusion_reliable),
            }
    else:
        async def invoke():
            result = await pipeline.transcribe(
                wav,
                sr,
                spec_draft=config["spec_draft"],
                max_new=args.max_new,
                fallback="none",
                seed=0,
            )
            timing = result["timing"]
            return {
                "text": result["text"],
                "generated_ids": result["generated_ids"],
                "prompt_tokens": timing.get("prompt_tokens"),
                "generated_tokens": timing.get("generated_tokens"),
                "decode_seconds": timing.get("decode_seconds"),
                "decode_tokens_per_second": timing.get("decode_tokens_per_second"),
                "ane_timing": {
                    key: timing.get(key)
                    for key in (
                        "processor_seconds",
                        "encoder_seconds",
                        "prefill_seconds",
                        "decode_seconds",
                        "chain_seconds",
                        "lm_head_seconds",
                        "total_seconds",
                        "passes",
                        "mel_frames",
                        "generation_bound",
                        "fallback_gate",
                    )
                },
            }

    hot = await measure_hot_async(invoke, args.runs, parent_start, audio_seconds=audio_seconds)
    # Qualité APRÈS le timing, contre la vérité du clip et le JSON HF de cette
    # campagne (passé par le parent via --hf-json). Pour le VAD, la comparaison
    # d'IDs est DÉSACTIVÉE (tranches != mono-passe).
    compare_ids_enabled = case["mode"] != "vad"
    attach_quality(
        hot,
        clip.get("transcript") or "",
        hf_reference,
        compare_ids_enabled=compare_ids_enabled,
        ids_comparison_note=None if compare_ids_enabled else VAD_IDS_NOTE,
    )
    result = _base_result(args, config, case, audio_seconds)
    result.update({
        "kind": f"ane-{case['mode']}",
        "encoder": case["encoder"],
        "t_mel": case["t_mel"],
        "spec_draft": config["spec_draft"],
        "fallback": "none",
        "load_seconds": pipeline.load_seconds,
        "planning_seconds": planning_seconds,
        "validation_seconds": validation_seconds,
        "n_segments": len(segments) if segments else None,
        "vad_plan_metrics": plan_metrics,
        "vad_defaults": dict(VAD_DEFAULTS),
        "planning_note": (
            "planification VAD calculée une seule fois avant le warmup, non "
            "répétée dans les runs chauds ; fusion dans le timing chaud"
            if case["mode"] == "vad" else None
        ),
        "compare_ids_enabled": compare_ids_enabled,
        "ids_comparison_note": DIRECT_IDS_NOTE if compare_ids_enabled else VAD_IDS_NOTE,
        "runtime_fingerprint": runtime_after,
        "assets_fingerprint": assets_after,
        "hf_reference": hf_reference,
        "memory": memory_snapshot(vm_before, torch),
    })
    result.update(hot)
    return result


def child_main(args) -> int:
    parent_start = float(args.parent_start)
    runs = args.runs if args.runs is not None else EXPECTED_RUNS
    args.runs = runs
    vm_before = vm_stat_snapshot()
    manifest = load_manifest(args.manifest)
    if args.case not in manifest:
        print(f"ERREUR enfant : cas {args.case} absent du manifeste", file=sys.stderr)
        return 2
    clip = manifest[args.case]
    case = next(c for c in CASES if c["name"] == args.case)
    config = next(c for c in CONFIGS if c["name"] == args.config)
    if config["kind"] == "hf":
        result = run_hf_child(args, clip, case, config, parent_start, vm_before)
    else:
        hf_reference = None
        if args.hf_json is not None:
            hf_doc = json.loads(Path(args.hf_json).read_text(encoding="utf-8"))
            hf_reference = extract_hf_reference(hf_doc, args.hf_json)
        result = asyncio.run(
            run_ane_child(args, clip, case, config, parent_start, hf_reference, vm_before)
        )
    atomic_write_json(Path(args.output), result)
    print(f"enfant {config['name']}/{case['name']} terminé -> {display_path(args.output)}", flush=True)
    return 0


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Benchmark de release GPU (HF MPS FP16) vs ANE, strictement séquentiel.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--manifest", type=Path, default=validation_dir() / "manifest.json")
    parser.add_argument(
        "--output-dir", type=Path,
        default=PROJECT_ROOT / "benchmarks" / "release" / "gpu-vs-ane-v5",
    )
    parser.add_argument("--log-dir", type=Path, default=work_dir() / "voxtral-ane-bench-logs-v5")
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--assets-dir", type=Path, default=DEFAULT_ANE_ASSETS_DIR)
    parser.add_argument(
        "--runs", type=int, default=None,
        help="runs chauds par cas (défaut 3 = release) ; toute valeur explicite "
             "différente de 3 est une dérogation : preconditions_compliant=false ; "
             "runs<1 est refusé même avec dérogation",
    )
    parser.add_argument("--max-new", type=int, default=DEFAULT_MAX_NEW)
    parser.add_argument("--ctx", type=int, default=DEFAULT_CTX)
    parser.add_argument("--prefill-qlen", type=int, default=DEFAULT_PREFILL_QLEN)
    parser.add_argument(
        "--dry-run", action="store_true",
        help="affiche le plan sans imports lourds ni mesures swap/CPU/processus",
    )
    parser.add_argument(
        "--preflight-only", action="store_true",
        help="mesure swap/CPU/processus et s'arrête sans charger de modèle",
    )
    parser.add_argument("--allow-nonzero-swap", action="store_true",
                        help="dérogation : autorise swap used > 0 (preconditions_compliant=false)")
    parser.add_argument("--powermetrics", action="store_true",
                        help="capture powermetrics horodatée par enfant et validation release du format/alignement")
    parser.add_argument(
        "--powermetrics-probe", action="store_true",
        help="valide un échantillon sudo -n dans le TTY courant, sans charger de modèle",
    )
    parser.add_argument(
        "--resume", action="store_true",
        help="réutilise les JSON compatibles ; résumé diagnostique toujours incomplet",
    )
    # Options internes de l'enfant (lancé par le parent).
    parser.add_argument("--child", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--config", choices=[c["name"] for c in CONFIGS], default=None, help=argparse.SUPPRESS)
    parser.add_argument("--case", choices=[c["name"] for c in CASES], default=None, help=argparse.SUPPRESS)
    parser.add_argument("--parent-start", type=float, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--output", type=Path, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--hf-json", type=Path, default=None, help=argparse.SUPPRESS)
    return parser


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    if args.child:
        missing = [
            name for name in ("config", "case", "parent_start", "output")
            if getattr(args, name) is None
        ]
        if missing:
            print(f"ERREUR enfant : options manquantes : {', '.join(missing)}", file=sys.stderr)
            return 2
        return child_main(args)
    if args.powermetrics_probe:
        if args.powermetrics or args.dry_run or args.preflight_only or args.resume:
            print(
                "ERREUR : --powermetrics-probe s'utilise seul, sans autre mode.",
                file=sys.stderr,
            )
            return 2
        probe_log = Path(args.log_dir) / "powermetrics-probe.raw"
        info = probe_powermetrics(probe_log)
        atomic_write_json(Path(args.log_dir) / "powermetrics-probe.json", info)
        if info.get("capture_valid") and info.get("parsed") and info.get("alignment_valid"):
            print(
                "POWERMETRICS PROBE OK : format et réception horodatée validés "
                f"({info['raw_bytes']} octets), SHA256={info['raw_sha256']} ; parsed=true."
            )
            print(f"Brut : {display_path(probe_log)}")
            print(f"Sidecar : {info.get('timing_log')}")
            return 0
        print(
            f"ERREUR POWERMETRICS PROBE : {info['error']} ; "
            f"brut : {display_path(probe_log)}",
            file=sys.stderr,
        )
        return 2
    args.runs_explicit = args.runs is not None
    args.runs = args.runs if args.runs is not None else EXPECTED_RUNS
    if args.dry_run:
        return dry_run(args)
    swap = read_swap_usage()
    load = read_loadavg()  # Métadonnée informative, jamais un seuil de blocage.
    cpu_idle = measure_cpu_idle()
    active_processes = find_active_ane_processes()
    violations, derogations = evaluate_preconditions(
        swap.get("used_bytes"),
        cpu_idle,
        args.runs,
        args.runs_explicit,
        active_processes=active_processes,
        allow_nonzero_swap=args.allow_nonzero_swap,
    )
    if violations:
        for violation in violations:
            print(f"PRECONDITION REFUSÉE : {violation}", file=sys.stderr)
        return 2
    if args.preflight_only:
        print(
            "PRÉ-VOL OK : swap, CPU idle et processus ANE conformes ; "
            "aucun modèle chargé (--preflight-only)."
        )
        print(
            f"CPU idle médian={cpu_idle.get('median_idle_percent')} % ; "
            f"échantillons={cpu_idle.get('samples_percent')} ; "
            f"loadavg informatif={load}"
        )
        return 0
    if args.powermetrics and not powermetrics_sudo_ready():
        print(
            "powermetrics demandé mais sudo n'est pas disponible sans prompt ; "
            "utilisez tools/run_release_benchmark.sh dans le terminal interactif "
            "(le wrapper gère sudo -v et le keepalive, sans prompt Python).",
            file=sys.stderr,
        )
        return 2
    # Validation des assets AVANT la campagne : ne jamais lancer les longs
    # runs HF si un asset ANE manque (même contrôle que --dry-run).
    missing_assets = find_missing_assets(args)
    if missing_assets:
        print("ERREUR : assets requis manquants, aucun enfant ne sera lancé :", file=sys.stderr)
        for item in missing_assets:
            print(f"  - {item}", file=sys.stderr)
        return 2
    meta = campaign_metadata(
        args,
        swap=swap,
        load=load,
        cpu_idle=cpu_idle,
        active_processes=active_processes,
        derogations=derogations,
    )
    try:
        return run_campaign(args, meta=meta)
    except (OSError, ValueError) as error:
        print(f"ERREUR campagne : {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
