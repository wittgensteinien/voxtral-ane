#!/usr/bin/env python3
"""Validation release des captures powermetrics horodatées absolument.

Ce module réutilise le parseur métier éprouvé de ``analyze_powermetrics.py``,
puis croise trois sources sans modifier aucune archive :

- le brut powermetrics et ses métriques ;
- le sidecar ``powermetrics-receipt/1`` produit à la réception des en-têtes ;
- les ``start_unix`` / ``end_unix`` de chaque run chaud du JSON benchmark.

``parsed=true`` est retourné uniquement si le format, les empreintes, les
horloges, les résidus et la couverture des fenêtres chaudes sont validés. Les
puissances restent des estimations rapportées par powermetrics, pas une mesure
d'énergie certifiée ni une preuve d'exécution exclusive ANE.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from eval import analyze_powermetrics as legacy  # noqa: E402
from eval.powermetrics_capture import SCHEMA as RECEIPT_SCHEMA  # noqa: E402
from eval.powermetrics_capture import timing_path_for  # noqa: E402

SCHEMA = "powermetrics-release/1"
BENCHMARK_SCHEMA = "bench-gpu-vs-ane/5"
ALIGNMENT_GRADE = "absolute_receipt_wall_clock/1"
HEADER_RESIDUAL_TOLERANCE_SECONDS = 1.5
RECEIPT_JITTER_TOLERANCE_SECONDS = 0.5
RUN_CLOCK_SKEW_TOLERANCE_SECONDS = 0.05
MIN_HOT_COVERAGE = 0.95
COMBINED_RESIDUAL_TOLERANCE_MW = 5.0
CONFIGS = ("hf-mps-fp16", "ane-pal4-greedy", "ane-pal4-spec32")
CASES = ("fr_10", "fr_long_24", "en_long_58")


@dataclass
class AbsoluteSample:
    index: int
    start_unix: float
    end_unix: float
    metrics: dict[str, float]


def _finite(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value))


def _load_receipt(path: Path) -> list[dict]:
    events = []
    with Path(path).open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            event = json.loads(line)
            if event.get("schema") != RECEIPT_SCHEMA:
                raise ValueError(f"{path}:{line_number}: schéma receipt incompatible")
            events.append(event)
    if not events:
        raise ValueError(f"sidecar receipt vide : {legacy.display_path(path)}")
    return events


def absolute_metric_summary(samples: list[AbsoluteSample], key: str, start: float, end: float) -> dict:
    weighted = 0.0
    coverage = 0.0
    count = 0
    values = []
    for sample in samples:
        if key not in sample.metrics:
            continue
        overlap = max(0.0, min(sample.end_unix, end) - max(sample.start_unix, start))
        if overlap <= 0:
            continue
        value = sample.metrics[key]
        weighted += value * overlap
        coverage += overlap
        count += 1
        values.append(value)
    return {
        "mean": weighted / coverage if coverage else None,
        "min": min(values) if values else None,
        "max": max(values) if values else None,
        "sample_count": count,
        "coverage_seconds": coverage,
    }


def absolute_window(samples: list[AbsoluteSample], start: float, end: float, index: int | None = None) -> dict:
    duration = end - start
    metrics = {key: absolute_metric_summary(samples, key, start, end) for key in legacy.ALL_METRICS}
    coverages = [metrics[key]["coverage_seconds"] for key in legacy.POWER_METRICS]
    coverage_ratio = min(coverages) / duration if duration > 0 and coverages else 0.0
    window = {
        "start_unix": start,
        "end_unix": end,
        "duration_seconds": duration,
        "estimated_alignment": False,
        "alignment_grade": ALIGNMENT_GRADE,
        "coverage_ratio": coverage_ratio,
        "metrics": metrics,
    }
    if index is not None:
        window["index"] = index
    return window


def _base_invalid(base: dict, error: str) -> dict:
    result = dict(base)
    result.update({
        "parsed": False,
        "format_valid": False,
        "alignment_valid": False,
        "alignment_grade": ALIGNMENT_GRADE,
        "error": error,
    })
    return result


def validate_capture(
    raw_path: Path,
    timing_path: Path,
    result_doc: dict,
    base_info: dict | None = None,
    allow_single_sample: bool = False,
) -> dict:
    """Valide une capture sans lever sur un format invalide.

    Les erreurs sont retournées dans ``error`` et ``parsed=false``. Une exception
    est réservée aux arguments invalides ; un brut corrompu ne doit jamais
    interrompre la génération d'un diagnostic exploitable.
    """
    raw_path = Path(raw_path)
    timing_path = Path(timing_path)
    base = dict(base_info or {})
    base.setdefault("log", legacy.display_path(raw_path))
    base.setdefault("capture_valid", False)
    base.setdefault("note", "Puissances estimées par powermetrics ; alignement absolu validé séparément.")
    if result_doc.get("schema") != BENCHMARK_SCHEMA:
        return _base_invalid(base, f"JSON enfant de schéma incompatible : {result_doc.get('schema')!r}")
    if base_info is not None and not base_info.get("raw_sha256"):
        return _base_invalid(base, "SHA256 attendu du brut absent des métadonnées de capture")
    try:
        raw_sha = legacy.sha256_file(raw_path)
    except OSError as error:
        return _base_invalid(base, f"brut illisible : {error}")
    base["raw_sha256"] = raw_sha
    # base_info est copié avant remplacement : comparer à l'empreinte attendue.
    if base_info and base_info.get("raw_sha256") and base_info["raw_sha256"] != raw_sha:
        return _base_invalid(base, "SHA256 du brut différent de celui enregistré à la capture")
    base["timing_log"] = legacy.display_path(timing_path)
    try:
        timing_sha = legacy.sha256_file(timing_path)
    except OSError as error:
        return _base_invalid(base, f"sidecar receipt illisible : {error}")
    if base_info is not None and not base_info.get("timing_sha256"):
        return _base_invalid(base, "SHA256 attendu du sidecar absent des métadonnées de capture")
    if base_info and base_info.get("timing_sha256") != timing_sha:
        return _base_invalid(base, "SHA256 du sidecar différent de celui enregistré à la capture")
    try:
        samples, diagnostics = legacy.parse_powermetrics(raw_path)
        events = _load_receipt(timing_path)
    except (OSError, ValueError, json.JSONDecodeError) as error:
        return _base_invalid(base, f"format powermetrics/receipt invalide : {error}")
    base["timing_sha256"] = timing_sha
    base["raw_bytes"] = raw_path.stat().st_size
    base["sample_count"] = len(samples)
    base["format"] = diagnostics

    errors = []
    alignment_errors = []
    missing = diagnostics.get("missing_power_metrics") or {}
    if any(missing.get(key, 0) for key in legacy.POWER_METRICS):
        errors.append(f"métriques de puissance manquantes : {missing}")
    if diagnostics.get("unparsed_power_lines"):
        errors.append("lignes de puissance non parsées")
    missing_residency = {
        key: sum(1 for sample in samples if key not in sample.metrics)
        for key in legacy.RESIDENCY_METRICS
    }
    if any(missing_residency.values()):
        errors.append(f"résidences GPU manquantes : {missing_residency}")
    residual_values = [
        abs(sample.metrics[legacy.COMBINED_RESIDUAL])
        for sample in samples
        if legacy.COMBINED_RESIDUAL in sample.metrics
    ]
    residual_max = max(residual_values, default=None)
    if residual_max is None or residual_max > COMBINED_RESIDUAL_TOLERANCE_MW:
        errors.append(f"résidu Combined maximal invalide : {residual_max} mW")

    headers = [event for event in events if event.get("event") == "sample_header"]
    errors_events = [event for event in events if event.get("event") == "capture_error"]
    ends = [event for event in events if event.get("event") == "capture_end"]
    starts = [event for event in events if event.get("event") == "capture_start"]
    if errors_events:
        alignment_errors.append(f"capture_error dans le sidecar : {errors_events[-1].get('error')}")
    if len(starts) != 1 or len(ends) != 1:
        alignment_errors.append("sidecar sans capture_start/capture_end unique")
    if len(headers) != len(samples):
        alignment_errors.append(f"nombre d'en-têtes receipt ({len(headers)}) != samples brut ({len(samples)})")
    if ends and ends[0].get("sample_count") != len(samples):
        alignment_errors.append("sample_count de capture_end différent du brut")

    absolute = []
    header_residuals = []
    jitters = []
    previous_wall = None
    previous_monotonic = None
    for index, sample in enumerate(samples):
        if index >= len(headers):
            break
        event = headers[index]
        if event.get("index") != index:
            alignment_errors.append(f"index receipt {event.get('index')} != {index}")
            continue
        if event.get("header_timestamp_raw") != sample.header_timestamp_raw:
            alignment_errors.append(f"timestamp brut/receipt différent à l'échantillon {index}")
        if not _finite(event.get("elapsed_ms")) or abs(float(event["elapsed_ms"]) / 1000.0 - sample.elapsed_seconds) > 1e-9:
            alignment_errors.append(f"elapsed brut/receipt différent à l'échantillon {index}")
        wall = event.get("wall_unix")
        monotonic = event.get("monotonic")
        if not _finite(wall) or not _finite(monotonic):
            alignment_errors.append(f"horloge receipt absente à l'échantillon {index}")
            continue
        wall = float(wall)
        monotonic = float(monotonic)
        end = wall
        start = end - sample.elapsed_seconds if index == 0 else previous_wall
        if not _finite(start) or end <= start:
            alignment_errors.append(f"intervalle absolu invalide à l'échantillon {index}")
            continue
        if previous_wall is not None:
            jitter = (end - previous_wall) - sample.elapsed_seconds
            jitters.append(abs(jitter))
            wall_delta = end - previous_wall
            monotonic_delta = monotonic - previous_monotonic
            if monotonic_delta <= 0 or abs(wall_delta - monotonic_delta) > RUN_CLOCK_SKEW_TOLERANCE_SECONDS:
                alignment_errors.append(f"dérive wall/monotonic à l'échantillon {index}")
        header_residuals.append(abs(end - sample.header_timestamp_unix))
        absolute.append(AbsoluteSample(index, start, end, sample.metrics))
        previous_wall = end
        previous_monotonic = monotonic

    jitter_max = max(jitters, default=None)
    header_residual_max = max(header_residuals, default=None)
    if len(absolute) != len(samples):
        alignment_errors.append("tous les échantillons n'ont pas pu être horodatés")
    if jitter_max is None:
        if not (allow_single_sample and len(samples) == 1):
            alignment_errors.append("gigue de réception indisponible : au moins deux échantillons requis")
    elif jitter_max > RECEIPT_JITTER_TOLERANCE_SECONDS:
        alignment_errors.append(
            f"gigue de réception maximale {jitter_max} s > {RECEIPT_JITTER_TOLERANCE_SECONDS} s"
        )
    if header_residual_max is None or header_residual_max > HEADER_RESIDUAL_TOLERANCE_SECONDS:
        alignment_errors.append(
            f"résidu d'en-tête maximal {header_residual_max} s > {HEADER_RESIDUAL_TOLERANCE_SECONDS} s"
        )

    runs = result_doc.get("runs")
    expected_runs = result_doc.get("runs_requested")
    run_windows = []
    if result_doc.get("absolute_timing_grade") != "run-wall-clock/1":
        alignment_errors.append("absolute_timing_grade absent ou incompatible")
    if (
        not isinstance(runs, list)
        or not runs
        or type(expected_runs) is not int
        or expected_runs < 1
        or len(runs) != expected_runs
    ):
        alignment_errors.append("runs chauds absents ou nombre différent de runs_requested")
    else:
        previous_end = None
        for index, run in enumerate(runs, 1):
            start = run.get("start_unix") if isinstance(run, dict) else None
            end = run.get("end_unix") if isinstance(run, dict) else None
            wall = run.get("wall_seconds") if isinstance(run, dict) else None
            if not _finite(start) or not _finite(end) or not _finite(wall):
                alignment_errors.append(f"run {index} sans start_unix/end_unix/wall_seconds absolus")
                continue
            start, end, wall = float(start), float(end), float(wall)
            if end <= start:
                alignment_errors.append(f"run {index} avec end_unix <= start_unix")
                continue
            skew = abs((end - start) - wall)
            if skew > RUN_CLOCK_SKEW_TOLERANCE_SECONDS:
                alignment_errors.append(f"run {index} : skew wall/horloge absolue {skew} s")
            if previous_end is not None and start < previous_end - RUN_CLOCK_SKEW_TOLERANCE_SECONDS:
                alignment_errors.append(f"run {index} chevauche le run précédent")
            run_windows.append((index, start, end))
            previous_end = end

    windows = {}
    hot_runs = []
    if len(absolute) == len(samples) and run_windows and len(run_windows) == len(runs):
        for index, start, end in run_windows:
            window = absolute_window(absolute, start, end, index=index)
            hot_runs.append(window)
            windows[f"hot_run_{index}"] = window
            if window["coverage_ratio"] < MIN_HOT_COVERAGE:
                alignment_errors.append(
                    f"run {index} : couverture {window['coverage_ratio']:.3f} < {MIN_HOT_COVERAGE}"
                )
        hot_start = run_windows[0][1]
        hot_end = run_windows[-1][2]
        hot_all = absolute_window(absolute, hot_start, hot_end)
        windows["hot_all"] = hot_all
        if hot_all["coverage_ratio"] < MIN_HOT_COVERAGE:
            alignment_errors.append(
                f"hot_all : couverture {hot_all['coverage_ratio']:.3f} < {MIN_HOT_COVERAGE}"
            )
    else:
        hot_all = None

    format_valid = not errors
    alignment_valid = format_valid and not alignment_errors
    parsed = format_valid and alignment_valid and base.get("capture_valid") is True
    all_errors = errors + alignment_errors
    if base.get("capture_valid") is False:
        all_errors.insert(0, base.get("error") or "capture technique invalide")
    base.update({
        "parsed": parsed,
        "format_valid": format_valid,
        "alignment_valid": alignment_valid,
        "alignment_grade": ALIGNMENT_GRADE,
        "receipt_jitter_max_seconds": jitter_max,
        "receipt_jitter_tolerance_seconds": RECEIPT_JITTER_TOLERANCE_SECONDS,
        "header_residual_max_seconds": header_residual_max,
        "header_residual_tolerance_seconds": HEADER_RESIDUAL_TOLERANCE_SECONDS,
        "combined_residual_max_mw": residual_max,
        "missing_residency_metrics": missing_residency,
        "hot_all": hot_all,
        "hot_runs": hot_runs,
        "windows": windows,
        "error": " ; ".join(all_errors) if all_errors else None,
    })
    if hot_all is not None:
        combined = hot_all["metrics"][legacy.COMBINED_POWER]["mean"]
        duration = hot_all["duration_seconds"]
        run_count = len(hot_runs)
        energy_j = combined * duration / 1000.0 if combined is not None else None
        per_run = energy_j / run_count if energy_j is not None and run_count else None
        audio_seconds = result_doc.get("audio_seconds")
        tokens = result_doc.get("generated_tokens_median")
        base["energy"] = {
            "scope": "system_combined_power_during_absolute_hot_all_not_model_only",
            "estimated_alignment": False,
            "alignment_grade": ALIGNMENT_GRADE,
            "hot_run_count": run_count,
            "hot_all_energy_j": energy_j,
            "energy_per_hot_run_j": per_run,
            "combined_power_mean_w": combined / 1000.0 if combined is not None else None,
            "ane_power_mean_w": _mean_w(hot_all, legacy.ANE_POWER),
            "cpu_power_mean_w": _mean_w(hot_all, legacy.CPU_POWER),
            "processor_gpu_power_mean_w": _mean_w(hot_all, legacy.PROCESSOR_GPU_POWER),
            "gpu_usage_power_mean_w": _mean_w(hot_all, legacy.GPU_USAGE_POWER),
            "gpu_active_residency_mean_percent": hot_all["metrics"][legacy.GPU_ACTIVE_RESIDENCY]["mean"],
            "energy_per_hot_run_per_audio_second_j": (
                per_run / float(audio_seconds)
                if per_run is not None and _finite(audio_seconds) and float(audio_seconds) > 0
                else None
            ),
            "energy_per_hot_run_per_1k_tokens_j": (
                per_run * 1000.0 / float(tokens)
                if per_run is not None and _finite(tokens) and float(tokens) > 0
                else None
            ),
            "per_run_energy_j": [
                (
                    run["metrics"][legacy.COMBINED_POWER]["mean"] * run["duration_seconds"] / 1000.0
                    if run["metrics"][legacy.COMBINED_POWER]["mean"] is not None else None
                )
                for run in hot_runs
            ],
        }
    return base


def validate_probe_capture(raw_path: Path, timing_path: Path, base_info: dict) -> dict:
    """Valide le nouveau chemin de capture sur un échantillon, sans modèle."""
    try:
        events = _load_receipt(Path(timing_path))
        headers = [event for event in events if event.get("event") == "sample_header"]
        if len(headers) != 1:
            return _base_invalid(base_info, f"sonde : {len(headers)} en-têtes receipt au lieu de 1")
        header = headers[0]
        wall = float(header["wall_unix"])
        elapsed = float(header["elapsed_ms"]) / 1000.0
        synthetic = {
            "schema": BENCHMARK_SCHEMA,
            "absolute_timing_grade": "run-wall-clock/1",
            "runs_requested": 1,
            "runs": [{
                "start_unix": wall - elapsed,
                "end_unix": wall,
                "wall_seconds": elapsed,
            }],
        }
        return validate_capture(
            raw_path,
            timing_path,
            synthetic,
            base_info,
            allow_single_sample=True,
        )
    except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError) as error:
        return _base_invalid(base_info, f"sonde receipt invalide : {error}")


def _mean_w(window: dict, key: str) -> float | None:
    value = window["metrics"][key]["mean"]
    return float(value) / 1000.0 if value is not None else None


def _ratio(numerator, denominator):
    if numerator is None or denominator in (None, 0):
        return None
    return float(numerator) / float(denominator)


def _reduction(new, reference):
    ratio = _ratio(new, reference)
    return (1.0 - ratio) * 100.0 if ratio is not None else None


def build_comparisons(children: list[dict]) -> list[dict]:
    grouped = {}
    for child in children:
        grouped.setdefault(child["case"], {})[child["config"]] = child
    comparisons = []
    for case in CASES:
        configs = grouped.get(case) or {}
        if any(name not in configs for name in CONFIGS):
            continue
        selected = [configs[name] for name in CONFIGS]
        if any(not (child.get("powermetrics") or {}).get("parsed") for child in selected):
            continue
        energies = [child["powermetrics"].get("energy") or {} for child in selected]
        if any(not energy for energy in energies):
            continue
        hf, greedy, spec = selected
        hf_e, greedy_e, spec_e = energies
        comparisons.append({
            "case": case,
            "wall_speedup_greedy_vs_hf": _ratio(hf.get("wall_median_seconds"), greedy.get("wall_median_seconds")),
            "wall_speedup_spec32_vs_hf": _ratio(hf.get("wall_median_seconds"), spec.get("wall_median_seconds")),
            "wall_speedup_spec32_vs_greedy": _ratio(greedy.get("wall_median_seconds"), spec.get("wall_median_seconds")),
            "combined_power_mean_w": {
                "hf": hf_e.get("combined_power_mean_w"),
                "greedy": greedy_e.get("combined_power_mean_w"),
                "spec32": spec_e.get("combined_power_mean_w"),
            },
            "ane_power_mean_w": {
                "hf": hf_e.get("ane_power_mean_w"),
                "greedy": greedy_e.get("ane_power_mean_w"),
                "spec32": spec_e.get("ane_power_mean_w"),
            },
            "energy_per_hot_run_j": {
                "hf": hf_e.get("energy_per_hot_run_j"),
                "greedy": greedy_e.get("energy_per_hot_run_j"),
                "spec32": spec_e.get("energy_per_hot_run_j"),
            },
            "combined_power_reduction_spec32_vs_hf_percent": _reduction(
                spec_e.get("combined_power_mean_w"), hf_e.get("combined_power_mean_w")
            ),
            "combined_power_reduction_spec32_vs_greedy_percent": _reduction(
                spec_e.get("combined_power_mean_w"), greedy_e.get("combined_power_mean_w")
            ),
            "energy_reduction_spec32_vs_hf_percent": _reduction(
                spec_e.get("energy_per_hot_run_j"), hf_e.get("energy_per_hot_run_j")
            ),
            "energy_reduction_spec32_vs_greedy_percent": _reduction(
                spec_e.get("energy_per_hot_run_j"), greedy_e.get("energy_per_hot_run_j")
            ),
            "scope": "absolute_hot_all_system_power_not_model_only",
        })
    return comparisons


def build_release_report(results_dir: Path, logs_dir: Path) -> dict:
    """Revalide indépendamment tous les enfants depuis brut + receipt + JSON."""
    results_dir = Path(results_dir)
    logs_dir = Path(logs_dir)
    summary_path = results_dir / "summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    if summary.get("schema") != BENCHMARK_SCHEMA:
        raise ValueError(f"summary de schéma incompatible : {summary.get('schema')!r}")
    children = []
    for config in CONFIGS:
        for case in CASES:
            result_path = results_dir / config / f"{case}.json"
            raw_path = logs_dir / f"{config}__{case}.powermetrics.raw"
            result_doc = json.loads(result_path.read_text(encoding="utf-8"))
            base = result_doc.get("powermetrics") or {}
            validated = validate_capture(raw_path, timing_path_for(raw_path), result_doc, base)
            consistency_errors = []
            if result_doc.get("config") != config or result_doc.get("case") != case:
                consistency_errors.append("config/cas du JSON différent du chemin attendu")
            if not summary.get("source_tree_sha256") or result_doc.get("source_tree_sha256") != summary.get("source_tree_sha256"):
                consistency_errors.append("source_tree_sha256 différent du résumé")
            if result_doc.get("campaign_generated_at_utc") != summary.get("generated_at_utc"):
                consistency_errors.append("campaign_generated_at_utc différent du résumé")
            if result_doc.get("runs_requested") != summary.get("runs"):
                consistency_errors.append("nombre de runs différent du résumé")
            if consistency_errors:
                validated["parsed"] = False
                validated["alignment_valid"] = False
                validated["error"] = " ; ".join(
                    consistency_errors + ([validated["error"]] if validated.get("error") else [])
                )
            children.append({
                "config": config,
                "case": case,
                "result_file": f"{config}/{case}.json",
                "raw_file": raw_path.name,
                "result_sha256": legacy.sha256_file(result_path),
                "wall_median_seconds": result_doc.get("wall_median_seconds"),
                "rtf_median": result_doc.get("rtf_median"),
                "generated_tokens_median": result_doc.get("generated_tokens_median"),
                "quality_median": result_doc.get("quality_median"),
                "powermetrics": validated,
            })
    validated = len(children) == len(CONFIGS) * len(CASES) and all(
        child["powermetrics"].get("parsed") is True
        and child["powermetrics"].get("alignment_valid") is True
        for child in children
    )
    return {
        "schema": SCHEMA,
        "status": "absolute_receipt_wall_clock_validated" if validated else "release_power_metrics_invalid_or_incomplete",
        "release_power_metrics_validated": validated,
        "alignment_grade": ALIGNMENT_GRADE,
        "summary_schema": summary.get("schema"),
        "summary_release_metrics_complete": summary.get("release_metrics_complete"),
        "summary_powermetrics": summary.get("powermetrics"),
        "summary_sha256": legacy.sha256_file(summary_path),
        "source_tree_sha256": summary.get("source_tree_sha256"),
        "campaign_generated_at_utc": summary.get("generated_at_utc"),
        "tolerances": {
            "header_residual_seconds": HEADER_RESIDUAL_TOLERANCE_SECONDS,
            "receipt_jitter_seconds": RECEIPT_JITTER_TOLERANCE_SECONDS,
            "run_clock_skew_seconds": RUN_CLOCK_SKEW_TOLERANCE_SECONDS,
            "min_hot_coverage": MIN_HOT_COVERAGE,
            "combined_residual_mw": COMBINED_RESIDUAL_TOLERANCE_MW,
        },
        "children": children,
        "comparisons": build_comparisons(children),
        "warning": (
            "Les puissances sont des estimations powermetrics sur des fenêtres absolues validées. "
            "Énergie système pendant hot_all, CPU et arrière-plan inclus ; pas énergie du modèle seul, "
            "pas consommation batterie, pas preuve d'exclusivité ANE."
        ),
    }


def _fmt(value, digits=3):
    return "—" if value is None else f"{float(value):.{digits}f}"


def render_release_markdown(report: dict) -> str:
    lines = []
    add = lines.append
    add("# Powermetrics release — alignement absolu validé")
    add("")
    add(f"- Statut : **{report['status']}**")
    add(f"- `release_power_metrics_validated` : **{report['release_power_metrics_validated']}**")
    add(f"- `summary.release_metrics_complete` : **{report.get('summary_release_metrics_complete')}**")
    add(f"- Grade : `{report['alignment_grade']}`")
    add(f"- Campagne : `{report.get('campaign_generated_at_utc')}`")
    add(f"- SHA256 source : `{report.get('source_tree_sha256')}`")
    add(f"- SHA256 summary : `{report.get('summary_sha256')}`")
    add("")
    add("Méthode : début/fin `time.time()` de chaque run chaud dans le JSON, réception de chaque en-tête powermetrics horodatée en sous-seconde dans le sidecar JSONL, puis recouvrement pondéré des intervalles. Le brut et le sidecar sont appariés par index, timestamp brut et `elapsed`.")
    add("")
    add("## Fenêtres chaudes validées")
    add("")
    add("| Config | Cas | Wall médian s | Combiné W | CPU W | ANE W | GPU usage W | GPU actif % | J/run | Couverture | Gigue max s | Résidu en-tête max s | parsed |")
    add("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|")
    for child in report["children"]:
        pm = child["powermetrics"]
        hot = pm.get("hot_all") or {}
        energy = pm.get("energy") or {}
        add(
            f"| {child['config']} | {child['case']} "
            f"| {_fmt(child.get('wall_median_seconds'))} "
            f"| {_fmt(energy.get('combined_power_mean_w'))} "
            f"| {_fmt(energy.get('cpu_power_mean_w'))} "
            f"| {_fmt(energy.get('ane_power_mean_w'))} "
            f"| {_fmt(energy.get('gpu_usage_power_mean_w'))} "
            f"| {_fmt(energy.get('gpu_active_residency_mean_percent'), 2)} "
            f"| {_fmt(energy.get('energy_per_hot_run_j'), 2)} "
            f"| {_fmt((hot.get('coverage_ratio') or 0.0) * 100.0, 2)} % "
            f"| {_fmt(pm.get('receipt_jitter_max_seconds'))} "
            f"| {_fmt(pm.get('header_residual_max_seconds'))} "
            f"| {pm.get('parsed')} |"
        )
    add("")
    add("## Comparaisons directes")
    add("")
    add("| Cas | Speedup spec32 vs HF | Puissance spec32 vs HF | Énergie/run spec32 vs HF | Énergie/run spec32 vs greedy |")
    add("|---|---:|---:|---:|---:|")
    for comparison in report["comparisons"]:
        add(
            f"| {comparison['case']} "
            f"| {_fmt(comparison['wall_speedup_spec32_vs_hf'], 2)}× "
            f"| {_fmt(comparison['combined_power_reduction_spec32_vs_hf_percent'], 2)} % "
            f"| {_fmt(comparison['energy_reduction_spec32_vs_hf_percent'], 2)} % "
            f"| {_fmt(comparison['energy_reduction_spec32_vs_greedy_percent'], 2)} % |"
        )
    add("")
    add("## Tolérances et limites")
    add("")
    for key, value in (report.get("tolerances") or {}).items():
        add(f"- `{key}` : **{value}**")
    add("- Les valeurs de puissance sont estimées par powermetrics ; la validation concerne le format et l'alignement, pas la certification métrologique des capteurs.")
    add("- L'énergie est système combiné pendant `hot_all`, CPU et arrière-plan inclus ; ce n'est ni l'énergie du modèle seul ni une consommation batterie.")
    add("- Les signaux ANE/GPU ne prouvent pas une exécution exclusive ANE. Les speedups comparent des pipelines complets ; `en_long_58` ajoute VAD contre mono-passe HF.")
    add("")
    for child in report["children"]:
        if child["powermetrics"].get("error"):
            add(f"- **{child['config']}/{child['case']}** : {child['powermetrics']['error']}")
    return "\n".join(lines).rstrip() + "\n"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    validate = subparsers.add_parser("validate", help="valide un couple brut/receipt contre un JSON enfant")
    validate.add_argument("--raw", type=Path, required=True)
    validate.add_argument("--timing", type=Path, required=True)
    validate.add_argument("--result", type=Path, required=True)
    validate.add_argument("--output", type=Path, required=True)
    report = subparsers.add_parser("report", help="revalide les neuf enfants et écrit JSON + Markdown")
    report.add_argument("--results-dir", type=Path, required=True)
    report.add_argument("--logs-dir", type=Path, required=True)
    report.add_argument("--output-dir", type=Path, required=True)
    report.add_argument("--require-valid", action="store_true")
    return parser


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "validate":
        result_doc = json.loads(args.result.read_text(encoding="utf-8"))
        validated = validate_capture(args.raw, args.timing, result_doc, result_doc.get("powermetrics") or {})
        legacy.atomic_write_json(args.output, validated)
        print(f"parsed={validated.get('parsed')} alignment_valid={validated.get('alignment_valid')} ; {legacy.display_path(args.output)}")
        return 0 if validated.get("parsed") else 2
    report = build_release_report(args.results_dir, args.logs_dir)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    json_path = args.output_dir / "powermetrics-release.json"
    markdown_path = args.output_dir / "powermetrics-release.md"
    legacy.atomic_write_json(json_path, report)
    legacy.atomic_write_text(markdown_path, render_release_markdown(report))
    print(f"Release powermetrics validée : {report['release_power_metrics_validated']}")
    print(f"JSON : {legacy.display_path(json_path)}")
    print(f"Markdown : {legacy.display_path(markdown_path)}")
    return 2 if args.require_valid and not report["release_power_metrics_validated"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
