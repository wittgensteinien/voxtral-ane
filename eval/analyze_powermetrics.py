#!/usr/bin/env python3
"""Analyse hors ligne des bruts powermetrics, sans charger de modèle.

Deux niveaux sont volontairement séparés :
- ``full_capture`` : moyenne pondérée par les ``elapsed`` du brut, sans alignement
  absolu ; elle mélange chargement, warmup et runs chauds.
- ``windows`` : alignement ESTIMÉ depuis le birthtime du JSON atomique et les
  durées du benchmark. Ce niveau est exploratoire, jamais présenté comme une
  mesure de release exacte.

Usage :
  python eval/analyze_powermetrics.py snapshot --logs-dir /tmp/logs \
      --results-dir benchmarks/release/gpu-vs-ane --output /tmp/timing.json
  python eval/analyze_powermetrics.py analyze --archive /chemin/archive \
      --output-dir /chemin/archive/analysis
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import statistics
import tempfile
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path

SCHEMA = "powermetrics-analysis/1"
TIMING_SCHEMA = "powermetrics-timing/1"
STARTUP_GRACE_SECONDS = 1.5  # Doit rester égal à eval/bench_gpu_vs_ane.py.
HEADER_RESIDUAL_TOLERANCE_SECONDS = 1.0
RAW_BIRTH_CROSSCHECK_TOLERANCE_SECONDS = 1.0

CPU_POWER = "cpu_power_mw"
PROCESSOR_GPU_POWER = "processor_gpu_power_mw"
ANE_POWER = "ane_power_mw"
COMBINED_POWER = "combined_power_mw"
GPU_USAGE_POWER = "gpu_usage_power_mw"
GPU_ACTIVE_RESIDENCY = "gpu_hw_active_residency_percent"
GPU_IDLE_RESIDENCY = "gpu_idle_residency_percent"
COMBINED_RESIDUAL = "combined_residual_mw"
POWER_METRICS = (CPU_POWER, PROCESSOR_GPU_POWER, ANE_POWER, COMBINED_POWER, GPU_USAGE_POWER)
RESIDENCY_METRICS = (GPU_ACTIVE_RESIDENCY, GPU_IDLE_RESIDENCY)
ALL_METRICS = POWER_METRICS + RESIDENCY_METRICS + (COMBINED_RESIDUAL,)

SAMPLE_RE = re.compile(
    r"^\*\*\* Sampled system activity \((?P<stamp>.*)\) "
    r"\((?P<elapsed>[0-9]+(?:\.[0-9]+)?)ms elapsed\) \*\*\*$"
)
SECTION_RE = re.compile(r"^\*{4}\s*(?P<section>.*?)\s*\*{4}$")
POWER_RE = re.compile(
    r"^\s*(?P<label>CPU Power|GPU Power|ANE Power|Combined Power \(CPU \+ GPU \+ ANE\))"
    r":\s*(?P<value>[0-9]+(?:\.[0-9]+)?)\s*(?P<unit>mW|W)\s*$"
)
RESIDENCY_RE = re.compile(
    r"^\s*(?P<label>GPU HW active residency|GPU idle residency)"
    r":\s*(?P<value>[0-9]+(?:\.[0-9]+)?)%"
)
TIMESTAMP_RE = re.compile(
    r"^(?P<weekday>[A-Za-z]{3}) (?P<month>[A-Za-z]{3}) (?P<day>[0-9]{1,2}) "
    r"(?P<clock>[0-9]{2}:[0-9]{2}:[0-9]{2}) (?P<year>[0-9]{4}) "
    r"(?P<tz>[+-][0-9]{4})$"
)
MONTHS = {
    "Jan": 1, "Feb": 2, "Mar": 3, "Apr": 4, "May": 5, "Jun": 6,
    "Jul": 7, "Aug": 8, "Sep": 9, "Oct": 10, "Nov": 11, "Dec": 12,
}
POWER_LABELS = {
    ("Processor usage", "CPU Power"): CPU_POWER,
    ("Processor usage", "GPU Power"): PROCESSOR_GPU_POWER,
    ("Processor usage", "ANE Power"): ANE_POWER,
    ("Processor usage", "Combined Power (CPU + GPU + ANE)"): COMBINED_POWER,
    ("GPU usage", "GPU Power"): GPU_USAGE_POWER,
}
RESIDENCY_LABELS = {
    "GPU HW active residency": GPU_ACTIVE_RESIDENCY,
    "GPU idle residency": GPU_IDLE_RESIDENCY,
}


def display_path(value) -> str:
    text = str(value)
    home = str(Path.home())
    return text.replace(home, "~") if home and home in text else text


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def atomic_write_text(path: Path, text: str) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(dir=path.parent, prefix=path.name + ".", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(text)
        os.replace(temporary, path)
    except BaseException:
        try:
            os.unlink(temporary)
        except OSError:
            pass
        raise


def atomic_write_json(path: Path, payload) -> None:
    atomic_write_text(path, json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def parse_timestamp(value: str) -> float:
    """Parse le timestamp anglais de powermetrics sans dépendre de la locale."""
    match = TIMESTAMP_RE.match(value.strip())
    if not match:
        raise ValueError(f"timestamp powermetrics illisible : {value!r}")
    month = MONTHS.get(match.group("month"))
    if month is None:
        raise ValueError(f"mois powermetrics inconnu : {value!r}")
    hour, minute, second = (int(part) for part in match.group("clock").split(":"))
    raw_tz = match.group("tz")
    sign = 1 if raw_tz[0] == "+" else -1
    tz_delta = sign * timedelta(hours=int(raw_tz[1:3]), minutes=int(raw_tz[3:5]))
    parsed = datetime(
        int(match.group("year")), month, int(match.group("day")),
        hour, minute, second, tzinfo=timezone(tz_delta),
    )
    return parsed.timestamp()


@dataclass
class Sample:
    index: int
    header_timestamp_unix: float
    header_timestamp_raw: str
    elapsed_seconds: float
    metrics: dict[str, float] = field(default_factory=dict)
    relative_start: float = 0.0
    relative_end: float = 0.0
    estimated_start: float | None = None
    estimated_end: float | None = None


def parse_powermetrics(path: Path) -> tuple[list[Sample], dict]:
    """Parse les Samples en conservant les sections et les deux GPU Power."""
    path = Path(path)
    samples: list[Sample] = []
    section = None
    section_counts: dict[str, int] = {}
    unparsed_power_lines: list[str] = []
    current: Sample | None = None
    with path.open(encoding="utf-8") as handle:
        for line_number, raw_line in enumerate(handle, 1):
            line = raw_line.rstrip("\n")
            sample_match = SAMPLE_RE.match(line)
            if sample_match:
                elapsed = float(sample_match.group("elapsed")) / 1000.0
                if elapsed <= 0:
                    raise ValueError(f"{path}:{line_number}: elapsed <= 0")
                stamp = sample_match.group("stamp")
                current = Sample(
                    index=len(samples),
                    header_timestamp_unix=parse_timestamp(stamp),
                    header_timestamp_raw=stamp,
                    elapsed_seconds=elapsed,
                )
                samples.append(current)
                section = None
                continue
            section_match = SECTION_RE.match(line)
            if section_match:
                section = section_match.group("section")
                section_counts[section] = section_counts.get(section, 0) + 1
                continue
            power_match = POWER_RE.match(line)
            if power_match and current is not None:
                key = POWER_LABELS.get((section, power_match.group("label")))
                if key is None:
                    if len(unparsed_power_lines) < 20:
                        unparsed_power_lines.append(f"ligne {line_number}: section={section!r}")
                    continue
                value = float(power_match.group("value"))
                if power_match.group("unit") == "W":
                    value *= 1000.0
                current.metrics[key] = value
                continue
            residency_match = RESIDENCY_RE.match(line)
            if residency_match and current is not None and section == "GPU usage":
                key = RESIDENCY_LABELS[residency_match.group("label")]
                current.metrics[key] = float(residency_match.group("value"))
                continue
            if "Power:" in line and current is not None and len(unparsed_power_lines) < 20:
                unparsed_power_lines.append(f"ligne {line_number}: format non reconnu")
    if not samples:
        raise ValueError(f"aucun échantillon powermetrics dans {display_path(path)}")
    missing = {key: 0 for key in POWER_METRICS}
    for sample in samples:
        for key in POWER_METRICS:
            if key not in sample.metrics:
                missing[key] += 1
        required = (CPU_POWER, PROCESSOR_GPU_POWER, ANE_POWER, COMBINED_POWER)
        if all(key in sample.metrics for key in required):
            sample.metrics[COMBINED_RESIDUAL] = (
                sample.metrics[COMBINED_POWER]
                - sample.metrics[CPU_POWER]
                - sample.metrics[PROCESSOR_GPU_POWER]
                - sample.metrics[ANE_POWER]
            )
    diagnostics = {
        "sample_count": len(samples),
        "section_counts": section_counts,
        "missing_power_metrics": missing,
        "unparsed_power_lines": unparsed_power_lines,
        "min_elapsed_seconds": min(sample.elapsed_seconds for sample in samples),
        "max_elapsed_seconds": max(sample.elapsed_seconds for sample in samples),
        "raw_sha256": sha256_file(path),
    }
    return samples, diagnostics


def build_child_timing(raw_path: Path, result_path: Path, raw_stat, result_stat, raw_sha: str, result_sha: str) -> dict:
    """Construit les offsets depuis les stats fournis (injectables en test)."""
    doc = json.loads(Path(result_path).read_text(encoding="utf-8"))
    raw_birthtime = getattr(raw_stat, "st_birthtime", None)
    result_birthtime = getattr(result_stat, "st_birthtime", None)
    parent_wall = float(doc["parent_wall_seconds"])
    cold = float(doc["cold_wall_seconds"])
    warmup_wall = float((doc.get("warmup") or {}).get("wall_seconds") or 0.0)
    parent_start = result_birthtime - parent_wall if result_birthtime is not None else None
    raw_crosscheck = raw_birthtime + STARTUP_GRACE_SECONDS if raw_birthtime is not None else None
    delta = parent_start - raw_crosscheck if parent_start is not None and raw_crosscheck is not None else None
    hot_windows = []
    offset = cold
    for index, run in enumerate(doc.get("runs") or [], 1):
        wall = float(run["wall_seconds"])
        hot_windows.append({
            "index": index,
            "start_offset_seconds": offset,
            "end_offset_seconds": offset + wall,
            "wall_seconds": wall,
        })
        offset += wall
    config, case = raw_path.name.replace(".powermetrics.raw", "").split("__", 1)
    return {
        "config": config,
        "case": case,
        "raw_file": f"logs/{raw_path.name}",
        "result_file": f"results/{config}/{case}.json",
        "raw_sha256": raw_sha,
        "result_sha256": result_sha,
        "raw_birthtime_unix": raw_birthtime,
        "raw_mtime_unix": getattr(raw_stat, "st_mtime", None),
        "result_birthtime_unix": result_birthtime,
        "result_mtime_unix": getattr(result_stat, "st_mtime", None),
        "parent_wall_seconds": parent_wall,
        "cold_wall_seconds": cold,
        "warmup_wall_seconds": warmup_wall,
        "audio_seconds": doc.get("audio_seconds"),
        "wall_median_seconds": doc.get("wall_median_seconds"),
        "rtf_median": doc.get("rtf_median"),
        "generated_tokens_median": doc.get("generated_tokens_median"),
        "quality_median": doc.get("quality_median"),
        "texts_ids_identical_across_runs": doc.get("texts_ids_identical_across_runs"),
        "hot_windows": hot_windows,
        "parent_start_estimate_unix": parent_start,
        "raw_start_crosscheck_unix": raw_crosscheck,
        "crosscheck_delta_seconds": delta,
        "raw_birthtime_plausible": (
            delta is not None and abs(delta) <= RAW_BIRTH_CROSSCHECK_TOLERANCE_SECONDS
        ),
    }


def snapshot_timing(logs_dir: Path, results_dir: Path, output: Path) -> dict:
    children = {}
    for raw_path in sorted(Path(logs_dir).glob("*__*.powermetrics.raw")):
        config, case = raw_path.name.replace(".powermetrics.raw", "").split("__", 1)
        result_path = Path(results_dir) / config / f"{case}.json"
        child = build_child_timing(
            raw_path,
            result_path,
            raw_path.stat(),
            result_path.stat(),
            sha256_file(raw_path),
            sha256_file(result_path),
        )
        children[f"{config}__{case}"] = child
    if not children:
        raise ValueError("aucun couple brut/JSON trouvé")
    payload = {
        "schema": TIMING_SCHEMA,
        "startup_grace_seconds": STARTUP_GRACE_SECONDS,
        "method": {
            "parent_start": (
                "result_birthtime_unix - parent_wall_seconds ; le JSON atomique est un nouveau "
                "fichier, mais son birthtime inclut un petit overhead après parent_wall"
            ),
            "capture_start": "parent_start_estimate_unix - startup_grace_seconds",
            "sample_time": "capture_start_estimate_unix + somme cumulative des elapsed",
            "validation": (
                "résidu entre temps estimés et timestamps des samples ; raw_birthtime + grace "
                "sert seulement de recoupement et peut être invalide si le brut a été réutilisé"
            ),
        },
        "children": children,
    }
    atomic_write_json(Path(output), payload)
    return payload


def assign_times(samples: list[Sample], capture_start: float) -> dict:
    cumulative = 0.0
    residuals = []
    for sample in samples:
        sample.relative_start = cumulative
        cumulative += sample.elapsed_seconds
        sample.relative_end = cumulative
        sample.estimated_start = capture_start + sample.relative_start
        sample.estimated_end = capture_start + sample.relative_end
        residuals.append(sample.estimated_end - sample.header_timestamp_unix)
    absolute = [abs(value) for value in residuals]
    maximum = max(absolute)
    return {
        "capture_start_estimate_unix": capture_start,
        "capture_start_estimate_utc": datetime.fromtimestamp(capture_start, timezone.utc).isoformat(),
        "header_residual_max_seconds": maximum,
        "header_residual_median_seconds": statistics.median(absolute),
        "header_residual_tolerance_seconds": HEADER_RESIDUAL_TOLERANCE_SECONDS,
        "timing_consistent": maximum <= HEADER_RESIDUAL_TOLERANCE_SECONDS,
        "capture_duration_seconds": cumulative,
    }


def _interval(sample: Sample, estimated: bool) -> tuple[float, float]:
    if estimated:
        if sample.estimated_start is None or sample.estimated_end is None:
            raise ValueError("temps estimés non initialisés")
        return sample.estimated_start, sample.estimated_end
    return sample.relative_start, sample.relative_end


def metric_summary(samples: list[Sample], key: str, start: float, end: float, estimated: bool) -> dict:
    weighted = 0.0
    coverage = 0.0
    count = 0
    values = []
    for sample in samples:
        if key not in sample.metrics:
            continue
        interval_start, interval_end = _interval(sample, estimated)
        overlap = max(0.0, min(interval_end, end) - max(interval_start, start))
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


def window_summary(samples: list[Sample], start: float, end: float, estimated: bool) -> dict:
    duration = end - start
    metrics = {key: metric_summary(samples, key, start, end, estimated) for key in ALL_METRICS}
    return {
        "start_unix" if estimated else "start_relative_seconds": start,
        "end_unix" if estimated else "end_relative_seconds": end,
        "duration_seconds": duration,
        "estimated_alignment": estimated,
        "metrics": metrics,
    }


def derive_energy(child: dict, windows: dict) -> dict | None:
    """Énergie SYSTÈME estimée pendant hot_all, jamais énergie du modèle seul."""
    hot = windows.get("hot_all")
    if not hot:
        return None
    metrics = hot.get("metrics") or {}
    combined_mw = (metrics.get(COMBINED_POWER) or {}).get("mean")
    if combined_mw is None:
        return None
    duration = float(hot["duration_seconds"])
    run_count = len(child.get("hot_windows") or [])
    energy_j = float(combined_mw) * duration / 1000.0
    per_run_j = energy_j / run_count if run_count else None
    audio_seconds = child.get("audio_seconds")
    tokens = child.get("generated_tokens_median")

    def mean_w(key):
        value = (metrics.get(key) or {}).get("mean")
        return float(value) / 1000.0 if value is not None else None

    return {
        "scope": "system_combined_power_during_estimated_hot_all_not_model_only",
        "estimated_alignment": True,
        "hot_run_count": run_count,
        "hot_all_duration_seconds": duration,
        "combined_power_mean_w": float(combined_mw) / 1000.0,
        "cpu_power_mean_w": mean_w(CPU_POWER),
        "processor_gpu_power_mean_w": mean_w(PROCESSOR_GPU_POWER),
        "ane_power_mean_w": mean_w(ANE_POWER),
        "gpu_usage_power_mean_w": mean_w(GPU_USAGE_POWER),
        "gpu_active_residency_mean_percent": (metrics.get(GPU_ACTIVE_RESIDENCY) or {}).get("mean"),
        "hot_all_energy_j": energy_j,
        "energy_per_hot_run_j": per_run_j,
        "energy_per_hot_run_per_audio_second_j": (
            per_run_j / float(audio_seconds)
            if per_run_j is not None and audio_seconds and float(audio_seconds) > 0
            else None
        ),
        "energy_per_hot_run_per_1k_tokens_j": (
            per_run_j * 1000.0 / float(tokens)
            if per_run_j is not None and tokens and float(tokens) > 0
            else None
        ),
    }


def analyze_child(archive: Path, child: dict, alignment_shift: float, sensitivity_shift: float) -> dict:
    raw_path = Path(archive) / child["raw_file"]
    result_path = Path(archive) / child["result_file"]
    if sha256_file(raw_path) != child["raw_sha256"] or sha256_file(result_path) != child["result_sha256"]:
        raise ValueError(f"SHA256 modifié pour {child['config']}/{child['case']}")
    samples, diagnostics = parse_powermetrics(raw_path)
    parent_start = child.get("parent_start_estimate_unix")
    warnings = []
    timing = None
    windows = {}
    sensitivity = None
    if parent_start is None:
        warnings.append("parent_start indisponible : fenêtres non calculées")
    else:
        timing = assign_times(samples, parent_start - STARTUP_GRACE_SECONDS)
        timing.update({
            "parent_start_estimate_unix": parent_start,
            "parent_start_estimate_utc": datetime.fromtimestamp(parent_start, timezone.utc).isoformat(),
            "raw_birthtime_unix": child.get("raw_birthtime_unix"),
            "raw_start_crosscheck_unix": child.get("raw_start_crosscheck_unix"),
            "crosscheck_delta_seconds": child.get("crosscheck_delta_seconds"),
            "raw_birthtime_plausible": child.get("raw_birthtime_plausible"),
            "alignment_grade": "estimated_from_atomic_result_birthtime_not_release_grade",
        })
        if child.get("raw_birthtime_plausible") is False:
            warnings.append(
                "birthtime du brut réutilisé/incohérent : recoupement brut indisponible ; "
                "alignement fondé sur le JSON atomique et les résidus des samples"
            )
        if not timing["timing_consistent"]:
            warnings.append("résidu de timestamps > tolérance : fenêtres non calculées")
        else:
            cold = float(child["cold_wall_seconds"])
            warmup_wall = float(child.get("warmup_wall_seconds") or 0.0)
            definitions = {
                "load": (0.0, cold - warmup_wall),
                "warmup": (cold - warmup_wall, cold),
            }
            hot_windows = child.get("hot_windows") or []
            if hot_windows:
                definitions["hot_all"] = (
                    hot_windows[0]["start_offset_seconds"],
                    hot_windows[-1]["end_offset_seconds"],
                )
                for hot in hot_windows:
                    definitions[f"hot_run_{hot['index']}"] = (
                        hot["start_offset_seconds"], hot["end_offset_seconds"]
                    )
            for name, (offset_start, offset_end) in definitions.items():
                windows[name] = window_summary(
                    samples,
                    parent_start + offset_start + alignment_shift,
                    parent_start + offset_end + alignment_shift,
                    estimated=True,
                )
            if sensitivity_shift > 0 and "hot_all" in definitions:
                start_offset, end_offset = definitions["hot_all"]
                sensitivity = {"shift_seconds": sensitivity_shift, "metrics": {}}
                for key in ALL_METRICS:
                    means = []
                    for shift in (-sensitivity_shift, 0.0, sensitivity_shift):
                        summary = metric_summary(
                            samples,
                            key,
                            parent_start + start_offset + shift,
                            parent_start + end_offset + shift,
                            estimated=True,
                        )
                        if summary["mean"] is not None:
                            means.append(summary["mean"])
                    sensitivity["metrics"][key] = {
                        "min_mean": min(means) if means else None,
                        "max_mean": max(means) if means else None,
                    }
    full_start = samples[0].relative_start
    full_end = samples[-1].relative_end
    # assign_times n'a pas encore été appelé si parent_start est absent.
    if timing is None:
        cumulative = 0.0
        for sample in samples:
            sample.relative_start = cumulative
            cumulative += sample.elapsed_seconds
            sample.relative_end = cumulative
        full_end = cumulative
    derived = derive_energy(child, windows)
    return {
        "config": child["config"],
        "case": child["case"],
        "audio_seconds": child.get("audio_seconds"),
        "wall_median_seconds": child.get("wall_median_seconds"),
        "rtf_median": child.get("rtf_median"),
        "generated_tokens_median": child.get("generated_tokens_median"),
        "quality_median": child.get("quality_median"),
        "texts_ids_identical_across_runs": child.get("texts_ids_identical_across_runs"),
        "derived_energy": derived,
        "raw_file": child["raw_file"],
        "result_file": child["result_file"],
        "raw_sha256": diagnostics["raw_sha256"],
        "format": diagnostics,
        "timing": timing,
        "warnings": warnings,
        "full_capture": window_summary(samples, full_start, full_end, estimated=False),
        "windows": windows,
        "hot_all_sensitivity": sensitivity,
    }


def _ratio(numerator, denominator):
    if numerator is None or denominator in (None, 0):
        return None
    return float(numerator) / float(denominator)


def _reduction_percent(new, reference):
    ratio = _ratio(new, reference)
    return (1.0 - ratio) * 100.0 if ratio is not None else None


def build_comparisons(children: list[dict]) -> list[dict]:
    """Comparaisons par cas, uniquement si les trois configurations sont présentes."""
    grouped = {}
    for child in children:
        grouped.setdefault(child["case"], {})[child["config"]] = child
    names = ("hf-mps-fp16", "ane-pal4-greedy", "ane-pal4-spec32")
    order = {"fr_10": 0, "fr_long_24": 1, "en_long_58": 2}
    comparisons = []
    for case in sorted(grouped, key=lambda name: (order.get(name, 99), name)):
        configs = grouped[case]
        if any(name not in configs for name in names):
            continue
        hf, greedy, spec = (configs[name] for name in names)
        derived = [hf.get("derived_energy"), greedy.get("derived_energy"), spec.get("derived_energy")]
        if any(item is None for item in derived):
            continue
        hf_e, greedy_e, spec_e = derived
        comparisons.append({
            "case": case,
            "wall_speedup_greedy_vs_hf": _ratio(
                hf.get("wall_median_seconds"), greedy.get("wall_median_seconds")
            ),
            "wall_speedup_spec32_vs_hf": _ratio(
                hf.get("wall_median_seconds"), spec.get("wall_median_seconds")
            ),
            "wall_speedup_spec32_vs_greedy": _ratio(
                greedy.get("wall_median_seconds"), spec.get("wall_median_seconds")
            ),
            "combined_power_mean_w": {
                "hf": hf_e["combined_power_mean_w"],
                "greedy": greedy_e["combined_power_mean_w"],
                "spec32": spec_e["combined_power_mean_w"],
            },
            "ane_power_mean_w": {
                "hf": hf_e["ane_power_mean_w"],
                "greedy": greedy_e["ane_power_mean_w"],
                "spec32": spec_e["ane_power_mean_w"],
            },
            "gpu_active_residency_mean_percent": {
                "hf": hf_e["gpu_active_residency_mean_percent"],
                "greedy": greedy_e["gpu_active_residency_mean_percent"],
                "spec32": spec_e["gpu_active_residency_mean_percent"],
            },
            "energy_per_hot_run_j": {
                "hf": hf_e["energy_per_hot_run_j"],
                "greedy": greedy_e["energy_per_hot_run_j"],
                "spec32": spec_e["energy_per_hot_run_j"],
            },
            "energy_per_hot_run_per_audio_second_j": {
                "hf": hf_e["energy_per_hot_run_per_audio_second_j"],
                "greedy": greedy_e["energy_per_hot_run_per_audio_second_j"],
                "spec32": spec_e["energy_per_hot_run_per_audio_second_j"],
            },
            "combined_power_reduction_greedy_vs_hf_percent": _reduction_percent(
                greedy_e["combined_power_mean_w"], hf_e["combined_power_mean_w"]
            ),
            "combined_power_reduction_spec32_vs_hf_percent": _reduction_percent(
                spec_e["combined_power_mean_w"], hf_e["combined_power_mean_w"]
            ),
            "combined_power_reduction_spec32_vs_greedy_percent": _reduction_percent(
                spec_e["combined_power_mean_w"], greedy_e["combined_power_mean_w"]
            ),
            "energy_reduction_greedy_vs_hf_percent": _reduction_percent(
                greedy_e["energy_per_hot_run_j"], hf_e["energy_per_hot_run_j"]
            ),
            "energy_reduction_spec32_vs_hf_percent": _reduction_percent(
                spec_e["energy_per_hot_run_j"], hf_e["energy_per_hot_run_j"]
            ),
            "energy_reduction_spec32_vs_greedy_percent": _reduction_percent(
                spec_e["energy_per_hot_run_j"], greedy_e["energy_per_hot_run_j"]
            ),
            "scope": "estimated_hot_all_system_power_not_model_only",
        })
    return comparisons


def analyze_archive(archive: Path, alignment_shift: float = 0.0, sensitivity_shift: float = 0.75) -> dict:
    archive = Path(archive)
    timing_path = archive / "timing-metadata.json"
    timing_doc = json.loads(timing_path.read_text(encoding="utf-8"))
    if timing_doc.get("schema") != TIMING_SCHEMA:
        raise ValueError("timing-metadata.json de schéma incompatible")
    if timing_doc.get("startup_grace_seconds") != STARTUP_GRACE_SECONDS:
        raise ValueError("startup_grace_seconds différent entre le sidecar et le parseur")
    children = [
        analyze_child(archive, child, alignment_shift, sensitivity_shift)
        for _key, child in sorted(timing_doc.get("children", {}).items())
    ]
    if not children:
        raise ValueError("aucun enfant dans timing-metadata.json")
    manifest_path = archive / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}
    return {
        "schema": SCHEMA,
        "status": "exploratory_estimated_alignment_not_release_grade",
        "release_power_metrics_validated": False,
        "archive": display_path(archive),
        "campaign_generated_at_utc": manifest.get("campaign_generated_at_utc"),
        "benchmark_source_tree_sha256": manifest.get("source_tree_sha256"),
        "archive_manifest_sha256": sha256_file(manifest_path) if manifest_path.exists() else None,
        "timing_metadata_sha256": sha256_file(timing_path),
        "analysis_code_sha256": sha256_file(Path(__file__).resolve()),
        "alignment_shift_seconds": alignment_shift,
        "sensitivity_shift_seconds": sensitivity_shift,
        "startup_grace_seconds": STARTUP_GRACE_SECONDS,
        "warning": (
            "Les fenêtres utilisent un alignement estimé. Les moyennes full_capture mélangent "
            "chargement, warmup et runs chauds. Aucune valeur ici ne prouve une exécution "
            "exclusive ANE ni une consommation de release validée."
        ),
        "children": children,
        "comparisons": build_comparisons(children),
    }


def _mean(metrics: dict, key: str) -> float | None:
    value = (metrics.get(key) or {}).get("mean")
    return float(value) if value is not None and math.isfinite(float(value)) else None


def _fmt(value, digits=1) -> str:
    return "—" if value is None else f"{value:.{digits}f}"


def _coverage(window: dict) -> float:
    duration = window.get("duration_seconds") or 0.0
    coverages = [
        (metric.get("coverage_seconds") or 0.0)
        for key, metric in (window.get("metrics") or {}).items()
        if key in POWER_METRICS
    ]
    return min(coverages) / duration if duration and coverages else 0.0


def render_markdown(analysis: dict) -> str:
    lines = []
    add = lines.append
    add("# Analyse exploratoire des bruts powermetrics")
    add("")
    add("> **Statut : alignement estimé, pas une validation de release.** ")
    add("> Les moyennes `full_capture` mélangent chargement, warmup et runs chauds. ")
    add("> Les fenêtres chaud utilisent un alignement estimé depuis les birthtimes atomiques. ")
    add("> Aucune conclusion sur l’exclusivité ANE ou le « % GPU » n’est déduite de ces seuls fichiers.")
    add("")
    add(f"- Schéma : `{analysis['schema']}`")
    add(f"- Archive : `{analysis['archive']}`")
    add(f"- Campagne : `{analysis.get('campaign_generated_at_utc')}`")
    add(f"- SHA256 source du benchmark : `{analysis.get('benchmark_source_tree_sha256')}`")
    add(f"- SHA256 du manifeste d’archive : `{analysis.get('archive_manifest_sha256')}`")
    add(f"- SHA256 du sidecar de timing : `{analysis.get('timing_metadata_sha256')}`")
    add(f"- SHA256 du script d’analyse : `{analysis.get('analysis_code_sha256')}`")
    add(f"- Décalage appliqué : {analysis['alignment_shift_seconds']} s")
    add(f"- Sensibilité : ±{analysis['sensitivity_shift_seconds']} s")
    add(f"- `release_power_metrics_validated` : **{analysis['release_power_metrics_validated']}**")
    add("")
    add("## 1. Ce que les fichiers contiennent")
    add("")
    add("Les sections `Processor usage` et `GPU usage` sont conservées séparément. ")
    add("En particulier, `Processor usage / GPU Power` et `GPU usage / GPU Power` sont **deux séries distinctes** ; ")
    add("elles ne sont jamais additionnées ni moyennées entre elles.")
    total_samples = sum(child["format"]["sample_count"] for child in analysis["children"])
    missing_total = sum(
        sum(child["format"]["missing_power_metrics"].values())
        for child in analysis["children"]
    )
    unparsed_total = sum(
        len(child["format"]["unparsed_power_lines"]) for child in analysis["children"]
    )
    residual_max = max(
        [
            max(
                abs(child["full_capture"]["metrics"][COMBINED_RESIDUAL]["min"] or 0.0),
                abs(child["full_capture"]["metrics"][COMBINED_RESIDUAL]["max"] or 0.0),
            )
            for child in analysis["children"]
        ]
        + [0.0]
    )
    add("")
    add(f"- **Échantillons analysés : {total_samples}.**")
    add(f"- **Valeurs de puissance manquantes : {missing_total} ; lignes de puissance non parsées : {unparsed_total}.**")
    add(f"- **Résidu maximal `|Combined − (CPU+GPU+ANE)|` : {residual_max:.3f} mW**, compatible avec les arrondis affichés.")
    add("")
    add("| Config | Cas | Samples | elapsed min/max (ms) | Résidu timestamp max (s) | Recoupement birthtime (s) | Birthtime brut plausible |")
    add("|---|---|---:|---:|---:|---:|---|")
    for child in analysis["children"]:
        timing = child.get("timing") or {}
        fmt = child["format"]
        add(
            f"| {child['config']} | {child['case']} | {fmt['sample_count']} "
            f"| {fmt['min_elapsed_seconds'] * 1000:.1f}/{fmt['max_elapsed_seconds'] * 1000:.1f} "
            f"| {_fmt(timing.get('header_residual_max_seconds'), 3)} "
            f"| {_fmt(timing.get('crosscheck_delta_seconds'), 3)} "
            f"| {timing.get('raw_birthtime_plausible')} |"
        )
    add("")
    add("## 2. Moyennes sur capture complète — phases mélangées")
    add("")
    add("Pondération par recouvrement des intervalles `elapsed`. **Ne pas comparer ces moyennes comme si elles étaient chaud-only.**")
    add("")
    add("| Config | Cas | CPU mW | GPU processeur mW | ANE mW | Combiné mW | GPU usage mW | GPU actif % | Samples |")
    add("|---|---|---:|---:|---:|---:|---:|---:|---:|")
    for child in analysis["children"]:
        window = child["full_capture"]
        metrics = window["metrics"]
        add(
            f"| {child['config']} | {child['case']} "
            f"| {_fmt(_mean(metrics, CPU_POWER))} "
            f"| {_fmt(_mean(metrics, PROCESSOR_GPU_POWER))} "
            f"| {_fmt(_mean(metrics, ANE_POWER))} "
            f"| {_fmt(_mean(metrics, COMBINED_POWER))} "
            f"| {_fmt(_mean(metrics, GPU_USAGE_POWER))} "
            f"| {_fmt(_mean(metrics, GPU_ACTIVE_RESIDENCY))} "
            f"| {child['format']['sample_count']} |"
        )
    add("")
    add("## 3. Fenêtre `hot_all` — alignement estimé")
    add("")
    add("La couverture est le minimum des couvertures des cinq métriques de puissance divisé par la durée de la fenêtre.")
    max_residual = max(
        (child.get("timing") or {}).get("header_residual_max_seconds") or 0.0
        for child in analysis["children"]
    )
    add("")
    add(
        f"Le décalage de sensibilité de ±{analysis['sensitivity_shift_seconds']} s n’est **pas un intervalle de confiance**. "
        f"Le résidu maximal observé est de {max_residual:.3f} s ; la plage teste la robustesse aux décalages, "
        "sans couvrir tous les biais de mesure ou de sémantique des capteurs."
    )
    add("")
    add("| Config | Cas | CPU mW | GPU processeur mW | ANE mW | Combiné mW | GPU usage mW | GPU actif % | Couverture |")
    add("|---|---|---:|---:|---:|---:|---:|---:|---:|")
    for child in analysis["children"]:
        window = (child.get("windows") or {}).get("hot_all")
        if not window:
            continue
        metrics = window["metrics"]
        add(
            f"| {child['config']} | {child['case']} "
            f"| {_fmt(_mean(metrics, CPU_POWER))} "
            f"| {_fmt(_mean(metrics, PROCESSOR_GPU_POWER))} "
            f"| {_fmt(_mean(metrics, ANE_POWER))} "
            f"| {_fmt(_mean(metrics, COMBINED_POWER))} "
            f"| {_fmt(_mean(metrics, GPU_USAGE_POWER))} "
            f"| {_fmt(_mean(metrics, GPU_ACTIVE_RESIDENCY))} "
            f"| {_coverage(window) * 100:.1f} % |"
        )
    add("")
    add(f"### Sensibilité de `hot_all` à un décalage de ±{analysis['sensitivity_shift_seconds']} s")
    add("")
    add("| Config | Cas | Métrique | Moyenne min | Moyenne max |")
    add("|---|---|---|---:|---:|")
    for child in analysis["children"]:
        sensitivity = child.get("hot_all_sensitivity")
        if not sensitivity:
            continue
        for key in (CPU_POWER, PROCESSOR_GPU_POWER, ANE_POWER, COMBINED_POWER, GPU_USAGE_POWER, GPU_ACTIVE_RESIDENCY):
            values = sensitivity["metrics"].get(key) or {}
            add(
                f"| {child['config']} | {child['case']} | {key} "
                f"| {_fmt(values.get('min_mean'))} | {_fmt(values.get('max_mean'))} |"
            )
    add("")
    add("## 4. Contexte du benchmark — wall et qualité")
    add("")
    add("Ces champs viennent des JSON du benchmark, pas de powermetrics. Ils servent à relire les signaux de puissance sans confondre latence, qualité et énergie.")
    add("")
    add("| Config | Cas | Wall médian (s) | RTF | Tokens médians | WER vérité | WER vs HF | IDs identiques intra-config |")
    add("|---|---|---:|---:|---:|---:|---:|---|")
    for child in analysis["children"]:
        quality = child.get("quality_median") or {}
        add(
            f"| {child['config']} | {child['case']} "
            f"| {_fmt(child.get('wall_median_seconds'), 3)} "
            f"| {_fmt(child.get('rtf_median'), 3)} "
            f"| {_fmt(child.get('generated_tokens_median'), 0)} "
            f"| {_fmt(quality.get('wer_truth'), 4)} "
            f"| {_fmt(quality.get('wer_vs_hf'), 4)} "
            f"| {child.get('texts_ids_identical_across_runs')} |"
        )
    add("")
    add("")
    add("`IDs identiques intra-config` compare les runs chauds **au sein de chaque configuration** ; cela ne prouve ni égalité greedy/spec32 ni égalité avec HF. Sur `en_long_58`, les tokens ANE et HF ne sont pas directement comparables à cause du découpage VAD et des chevauchements.")
    add("")
    add("## 5. Énergie SYSTÈME estimée pendant `hot_all`")
    add("")
    add("Formule : `énergie (J) = puissance combinée moyenne (mW) × durée (s) / 1000`. ")
    add("La valeur par run divise par le nombre de runs chauds. **Il s’agit de la puissance système combinée pendant la fenêtre, pas de l’énergie du modèle seul** : le CPU et les tâches d’arrière-plan sont inclus.")
    add("")
    add("`J/run/seconde audio source` normalise par la durée du clip source, pas par la somme des tranches effectivement traitées. `J/run/1k tokens` n’est pas directement comparable sur `en_long_58`, où le VAD produit un nombre de tokens différent de HF.")
    add("")
    add("| Config | Cas | Combiné W | ANE W | GPU usage W | Énergie tous runs (J) | J/run | J/run/seconde audio source | J/run/1k tokens |")
    add("|---|---|---:|---:|---:|---:|---:|---:|---:|")
    for child in analysis["children"]:
        derived = child.get("derived_energy")
        if not derived:
            continue
        add(
            f"| {child['config']} | {child['case']} "
            f"| {_fmt(derived['combined_power_mean_w'], 3)} "
            f"| {_fmt(derived['ane_power_mean_w'], 3)} "
            f"| {_fmt(derived['gpu_usage_power_mean_w'], 3)} "
            f"| {_fmt(derived['hot_all_energy_j'], 2)} "
            f"| {_fmt(derived['energy_per_hot_run_j'], 2)} "
            f"| {_fmt(derived['energy_per_hot_run_per_audio_second_j'], 3)} "
            f"| {_fmt(derived['energy_per_hot_run_per_1k_tokens_j'], 3)} |"
        )
    add("")
    add("## 6. Comparaisons directes par cas")
    add("")
    add("| Cas | Speedup greedy vs HF | Speedup spec32 vs HF | Speedup spec32 vs greedy | Combiné HF / greedy / spec32 (W) | J/run HF / greedy / spec32 | Réduction énergie spec32 vs HF | Réduction spec32 vs greedy |")
    add("|---|---:|---:|---:|---:|---:|---:|---:|")
    for comparison in analysis.get("comparisons") or []:
        power = comparison["combined_power_mean_w"]
        energy = comparison["energy_per_hot_run_j"]
        add(
            f"| {comparison['case']} "
            f"| {_fmt(comparison['wall_speedup_greedy_vs_hf'], 2)}× "
            f"| {_fmt(comparison['wall_speedup_spec32_vs_hf'], 2)}× "
            f"| {_fmt(comparison['wall_speedup_spec32_vs_greedy'], 2)}× "
            f"| {_fmt(power['hf'], 2)} / {_fmt(power['greedy'], 2)} / {_fmt(power['spec32'], 2)} "
            f"| {_fmt(energy['hf'], 1)} / {_fmt(energy['greedy'], 1)} / {_fmt(energy['spec32'], 1)} "
            f"| {_fmt(comparison['energy_reduction_spec32_vs_hf_percent'], 1)} % "
            f"| {_fmt(comparison['energy_reduction_spec32_vs_greedy_percent'], 1)} % |"
        )
    add("")
    add("### Lecture des signaux par cas")
    add("")
    for comparison in analysis.get("comparisons") or []:
        ane = comparison["ane_power_mean_w"]
        gpu = comparison["gpu_active_residency_mean_percent"]
        add(
            f"- **{comparison['case']}** : ANE moyen HF/greedy/spec32 = "
            f"{_fmt(ane['hf'], 3)} / {_fmt(ane['greedy'], 3)} / {_fmt(ane['spec32'], 3)} W ; "
            f"GPU actif = {_fmt(gpu['hf'], 1)} / {_fmt(gpu['greedy'], 1)} / {_fmt(gpu['spec32'], 1)} %. "
            f"Énergie/run greedy vs HF : {_fmt(comparison['energy_reduction_greedy_vs_hf_percent'], 1)} % de moins ; "
            f"spec32 vs HF : {_fmt(comparison['energy_reduction_spec32_vs_hf_percent'], 1)} % de moins ; "
            f"spec32 vs greedy : {_fmt(comparison['energy_reduction_spec32_vs_greedy_percent'], 1)} % de moins. "
            f"Puissance combinée spec32 vs HF : {_fmt(comparison['combined_power_reduction_spec32_vs_hf_percent'], 1)} % de moins ; "
            f"spec32 vs greedy : {_fmt(comparison['combined_power_reduction_spec32_vs_greedy_percent'], 1)} % de moins."
        )
    add("")
    add("Ces signaux sont **compatibles avec un déplacement d’exécution vers l’ANE** dans les configurations ANE : `ANE Power` y est élevé alors qu’il est proche de zéro dans HF, et la résidence GPU active est beaucoup plus forte dans HF. Ils ne prouvent ni que tout le graphe est sur l’ANE ni que toute la différence de puissance vient du modèle.")
    add("")
    add("## 7. Signaux CPU / GPU / ANE pendant `hot_all`")
    add("")
    add("| Config | Cas | CPU W | ANE W | GPU usage W | GPU actif % |")
    add("|---|---|---:|---:|---:|---:|")
    for child in analysis["children"]:
        derived = child.get("derived_energy")
        if not derived:
            continue
        add(
            f"| {child['config']} | {child['case']} "
            f"| {_fmt(derived['cpu_power_mean_w'], 3)} "
            f"| {_fmt(derived['ane_power_mean_w'], 3)} "
            f"| {_fmt(derived['gpu_usage_power_mean_w'], 3)} "
            f"| {_fmt(derived['gpu_active_residency_mean_percent'], 2)} |"
        )
    add("")
    add("## 8. Détail des fenêtres par enfant")
    add("")
    for child in analysis["children"]:
        add(f"### {child['config']} / {child['case']}")
        add("")
        timing = child.get("timing") or {}
        add(f"- Début parent estimé : `{timing.get('parent_start_estimate_utc')}`")
        add(f"- Début capture estimé : `{timing.get('capture_start_estimate_utc')}`")
        add(f"- Grade : `{timing.get('alignment_grade')}`")
        add(f"- Avertissements : {child.get('warnings') or 'aucun'}")
        add("")
        add("| Fenêtre | Durée (s) | CPU mW | GPU processeur mW | ANE mW | Combiné mW | GPU usage mW | GPU actif % | Couverture |")
        add("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
        for name, window in (child.get("windows") or {}).items():
            metrics = window["metrics"]
            add(
                f"| {name} | {window['duration_seconds']:.3f} "
                f"| {_fmt(_mean(metrics, CPU_POWER))} "
                f"| {_fmt(_mean(metrics, PROCESSOR_GPU_POWER))} "
                f"| {_fmt(_mean(metrics, ANE_POWER))} "
                f"| {_fmt(_mean(metrics, COMBINED_POWER))} "
                f"| {_fmt(_mean(metrics, GPU_USAGE_POWER))} "
                f"| {_fmt(_mean(metrics, GPU_ACTIVE_RESIDENCY))} "
                f"| {_coverage(window) * 100:.1f} % |"
            )
        add("")
    comparisons = analysis.get("comparisons") or []
    add("## 9. Conclusion opérationnelle — limitée à ces fichiers")
    add("")
    if comparisons:
        wall_spec = [c["wall_speedup_spec32_vs_hf"] for c in comparisons if c["wall_speedup_spec32_vs_hf"] is not None]
        energy_hf = [c["energy_reduction_spec32_vs_hf_percent"] for c in comparisons if c["energy_reduction_spec32_vs_hf_percent"] is not None]
        energy_greedy = [c["energy_reduction_spec32_vs_greedy_percent"] for c in comparisons if c["energy_reduction_spec32_vs_greedy_percent"] is not None]
        power_hf = [c["combined_power_reduction_spec32_vs_hf_percent"] for c in comparisons if c["combined_power_reduction_spec32_vs_hf_percent"] is not None]
        add(
            f"- **Vitesse** : spec32 est {_fmt(min(wall_spec), 2)}–{_fmt(max(wall_spec), 2)}× plus rapide que HF "
            "sur les médianes chaud de ces cas."
        )
        add(
            f"- **Puissance système moyenne pendant `hot_all`** : spec32 est {_fmt(min(power_hf), 1)}–{_fmt(max(power_hf), 1)} % "
            "en dessous de HF."
        )
        add(
            f"- **Énergie système estimée par run** : spec32 est {_fmt(min(energy_hf), 1)}–{_fmt(max(energy_hf), 1)} % "
            f"en dessous de HF et {_fmt(min(energy_greedy), 1)}–{_fmt(max(energy_greedy), 1)} % en dessous de greedy."
        )
    else:
        add("- Comparaisons HF/greedy/spec32 incomplètes dans cette archive synthétique.")
    ane_values = [
        child["derived_energy"]["ane_power_mean_w"]
        for child in analysis["children"]
        if child.get("derived_energy") and child["config"].startswith("ane-")
    ]
    hf_ane_values = [
        child["derived_energy"]["ane_power_mean_w"]
        for child in analysis["children"]
        if child.get("derived_energy") and child["config"] == "hf-mps-fp16"
    ]
    if ane_values and hf_ane_values:
        add(
            f"- **Signal device** : `ANE Power` moyen est de {_fmt(min(ane_values), 3)}–{_fmt(max(ane_values), 3)} W "
            f"dans les configurations ANE, contre {_fmt(min(hf_ane_values), 3)}–{_fmt(max(hf_ane_values), 3)} W dans HF. "
            "C’est un indice fort de sollicitation de l’ANE, pas une preuve d’exclusivité."
        )
    coverages = [
        _coverage(child["windows"]["hot_all"])
        for child in analysis["children"]
        if (child.get("windows") or {}).get("hot_all")
    ]
    if coverages:
        add(
            f"- **Couverture des fenêtres chaud** : {_fmt(min(coverages) * 100, 1)}–{_fmt(max(coverages) * 100, 1)} %. "
            "La sensibilité de décalage est détaillée section 3 ; elle ne supprime pas l’incertitude de méthode."
        )
    add("- **À ne pas extrapoler** : ces valeurs ne donnent ni l’énergie du modèle seul, ni une consommation batterie, ni un résultat universel sur d’autres clips, modèles ou machines.")
    add("")
    add("## 10. Limites obligatoires de lecture")
    add("")
    add("- Les moyennes de puissance sont des estimations sur échantillons, pas des mesures énergie intégrales certifiées.")
    add("- Le birthtime du JSON atomique inclut un petit overhead après `parent_wall` ; le décalage est donc estimé, pas exact.")
    add("- Un brut réutilisé peut avoir un ancien birthtime : le recoupement brut est signalé `raw_birthtime_plausible=false` et n’est pas utilisé pour l’alignement principal.")
    add("- Les timestamps des samples sont arrondis à la seconde ; les `elapsed` fournissent la durée relative, pas une horloge absolue parfaite.")
    add("- Les deux séries `GPU Power` peuvent avoir des sémantiques ou des rails différents : aucune fusion n’est faite sans documentation supplémentaire.")
    add("- `GPU HW active residency` est une résidence matérielle rapportée par powermetrics, pas une preuve que tout le modèle utilise le GPU ou l’ANE.")
    add("- Les speedups comparent des pipelines complets (matériel, runtime, palettisation, décodage), pas l’ANE seul à précision égale ; `en_long_58` ajoute VAD contre mono-passe HF.")
    add("- Sur `en_long_58`, les normalisations par token et par seconde audio traitée ne sont pas directement comparables : tokens et chevauchements VAD diffèrent. Préférer les valeurs par run et par seconde audio **source**, avec cette réserve.")
    add("- Pour une métrique de release, il faudra instrumenter des timestamps absolus explicites au départ/à la fin de chaque run chaud ou valider une méthode d’alignement indépendante.")
    add("")
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    snapshot = subparsers.add_parser("snapshot", help="fige les birthtimes et offsets dans un sidecar")
    snapshot.add_argument("--logs-dir", type=Path, required=True)
    snapshot.add_argument("--results-dir", type=Path, required=True)
    snapshot.add_argument("--output", type=Path, required=True)
    analyze = subparsers.add_parser("analyze", help="analyse une archive avec timing-metadata.json")
    analyze.add_argument("--archive", type=Path, required=True)
    analyze.add_argument("--output-dir", type=Path, required=True)
    analyze.add_argument("--alignment-shift", type=float, default=0.0)
    analyze.add_argument("--sensitivity-shift", type=float, default=0.75)
    return parser


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "snapshot":
        payload = snapshot_timing(args.logs_dir, args.results_dir, args.output)
        print(f"Timing écrit : {display_path(args.output)} ({len(payload['children'])} enfants)")
        return 0
    analysis = analyze_archive(args.archive, args.alignment_shift, args.sensitivity_shift)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    json_path = args.output_dir / "powermetrics-analysis.json"
    markdown_path = args.output_dir / "powermetrics-analysis.md"
    atomic_write_json(json_path, analysis)
    atomic_write_text(markdown_path, render_markdown(analysis))
    print(f"Analyse JSON : {display_path(json_path)}")
    print(f"Rapport Markdown : {display_path(markdown_path)}")
    print("STATUT : alignement estimé, pas une validation de release.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
