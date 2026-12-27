#!/usr/bin/env python3
"""Stdlib tests for the powermetrics parser, without sudo or models."""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import eval.analyze_powermetrics as ap  # noqa: E402

TZ = timezone(timedelta(hours=1))
BASE = datetime(2026, 12, 25, 17, 26, 4, tzinfo=TZ).timestamp()
WEEKDAYS = ("Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun")
MONTHS = ("Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec")


def stamp(value):
    parsed = datetime.fromtimestamp(value, TZ)
    return (
        f"{WEEKDAYS[parsed.weekday()]} {MONTHS[parsed.month - 1]} {parsed.day} "
        f"{parsed:%H:%M:%S} {parsed.year} +0100"
    )


def sample_text(index, elapsed_ms=400, missing_ane=False):
    cpu = 100.0 * (index + 1)
    gpu = 10.0 + index
    ane = 20.0 + index
    combined = cpu + gpu + ane
    gpu_usage = 11.0 + index
    lines = [
        f"*** Sampled system activity ({stamp(BASE + index * 0.4)}) ({elapsed_ms}ms elapsed) ***",
        "**** Processor usage ****",
        f"CPU Power: {cpu} mW",
        f"GPU Power: {gpu} mW",
    ]
    if not missing_ane:
        lines.append(f"ANE Power: {ane} mW")
    lines.extend([
        f"Combined Power (CPU + GPU + ANE): {combined} mW",
        "",
        "**** GPU usage ****",
        f"GPU HW active residency: {index * 5}.00% (389 MHz: 100%)",
        f"GPU idle residency: {100 - index * 5}.00%",
        f"GPU Power: {gpu_usage} mW",
        "",
    ])
    return "\n".join(lines)


def write_archive(root: Path, raw_birth_offset=0.0):
    logs = root / "logs"
    results = root / "results/ane-pal4-spec32"
    logs.mkdir(parents=True)
    results.mkdir(parents=True)
    raw = logs / "ane-pal4-spec32__fr_10.powermetrics.raw"
    raw.write_text("".join(sample_text(index) for index in range(10)), encoding="utf-8")
    capture_start = BASE - 0.2
    parent_start = capture_start + ap.STARTUP_GRACE_SECONDS
    doc = {
        "parent_wall_seconds": 2.5,
        "cold_wall_seconds": 0.5,
        "warmup": {"wall_seconds": 0.25},
        "runs": [{"wall_seconds": 0.5}, {"wall_seconds": 0.5}],
    }
    result = results / "fr_10.json"
    result.write_text(json.dumps(doc), encoding="utf-8")
    child = ap.build_child_timing(
        raw,
        result,
        SimpleNamespace(
            st_birthtime=capture_start + raw_birth_offset,
            st_mtime=capture_start + 4.0,
        ),
        SimpleNamespace(
            st_birthtime=parent_start + doc["parent_wall_seconds"],
            st_mtime=parent_start + doc["parent_wall_seconds"],
        ),
        ap.sha256_file(raw),
        ap.sha256_file(result),
    )
    timing = {
        "schema": ap.TIMING_SCHEMA,
        "startup_grace_seconds": ap.STARTUP_GRACE_SECONDS,
        "children": {"ane-pal4-spec32__fr_10": child},
    }
    (root / "timing-metadata.json").write_text(json.dumps(timing), encoding="utf-8")
    return child


class TimestampTest(unittest.TestCase):
    def test_parse_timestamp_with_timezone_without_locale(self):
        self.assertEqual(ap.parse_timestamp(stamp(BASE)), BASE)

    def test_invalid_timestamp_refused(self):
        with self.assertRaises(ValueError):
            ap.parse_timestamp("not a timestamp")


class ParseTest(unittest.TestCase):
    def test_sections_units_and_duplicate_gpu_power_are_preserved(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "sample.raw"
            path.write_text(sample_text(0) + sample_text(1), encoding="utf-8")
            samples, diagnostics = ap.parse_powermetrics(path)
            self.assertEqual(len(samples), 2)
            self.assertEqual(samples[0].metrics[ap.CPU_POWER], 100.0)
            self.assertEqual(samples[1].metrics[ap.CPU_POWER], 200.0)
            self.assertNotEqual(
                samples[0].metrics[ap.PROCESSOR_GPU_POWER],
                samples[0].metrics[ap.GPU_USAGE_POWER],
            )
            self.assertEqual(samples[0].metrics[ap.COMBINED_RESIDUAL], 0.0)
            self.assertEqual(diagnostics["missing_power_metrics"][ap.ANE_POWER], 0)
            self.assertEqual(diagnostics["section_counts"]["Processor usage"], 2)
            self.assertEqual(diagnostics["section_counts"]["GPU usage"], 2)

    def test_watts_are_converted_to_milliwatts(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "sample.raw"
            text = sample_text(0).replace("CPU Power: 100.0 mW", "CPU Power: 1.5 W")
            path.write_text(text, encoding="utf-8")
            samples, _diagnostics = ap.parse_powermetrics(path)
            self.assertEqual(samples[0].metrics[ap.CPU_POWER], 1500.0)

    def test_missing_metric_is_explicit(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "sample.raw"
            path.write_text(sample_text(0, missing_ane=True), encoding="utf-8")
            samples, diagnostics = ap.parse_powermetrics(path)
            self.assertEqual(diagnostics["missing_power_metrics"][ap.ANE_POWER], 1)
            self.assertNotIn(ap.COMBINED_RESIDUAL, samples[0].metrics)


class WeightedMetricsTest(unittest.TestCase):
    def setUp(self):
        self.samples = [
            ap.Sample(0, BASE, stamp(BASE), 0.2, {ap.CPU_POWER: 100.0}),
            ap.Sample(1, BASE + 1, stamp(BASE + 1), 0.4, {ap.CPU_POWER: 1000.0}),
        ]
        self.samples[0].relative_start = 0.0
        self.samples[0].relative_end = 0.2
        self.samples[1].relative_start = 0.2
        self.samples[1].relative_end = 0.6

    def test_full_capture_is_elapsed_weighted(self):
        summary = ap.metric_summary(self.samples, ap.CPU_POWER, 0.0, 0.6, estimated=False)
        self.assertAlmostEqual(summary["mean"], 700.0)
        self.assertAlmostEqual(summary["coverage_seconds"], 0.6)
        self.assertEqual(summary["sample_count"], 2)

    def test_partial_overlap_at_window_boundaries(self):
        summary = ap.metric_summary(self.samples, ap.CPU_POWER, 0.1, 0.3, estimated=False)
        self.assertAlmostEqual(summary["mean"], 550.0)
        self.assertAlmostEqual(summary["coverage_seconds"], 0.2)

    def test_empty_window_has_no_invented_mean(self):
        summary = ap.metric_summary(self.samples, ap.CPU_POWER, 2.0, 3.0, estimated=False)
        self.assertIsNone(summary["mean"])
        self.assertEqual(summary["coverage_seconds"], 0.0)


class TimingTest(unittest.TestCase):
    def test_estimated_times_and_header_residual(self):
        samples = [
            ap.Sample(0, BASE, stamp(BASE), 0.2, {}),
            ap.Sample(1, BASE + 1, stamp(BASE + 1), 0.4, {}),
        ]
        timing = ap.assign_times(samples, BASE - 0.2)
        self.assertTrue(timing["timing_consistent"])
        self.assertAlmostEqual(timing["capture_duration_seconds"], 0.6)
        self.assertLessEqual(timing["header_residual_max_seconds"], 1.0)

    def test_inconsistent_times_are_refused_for_windows(self):
        samples = [ap.Sample(0, BASE, stamp(BASE), 0.2, {})]
        timing = ap.assign_times(samples, BASE + 10.0)
        self.assertFalse(timing["timing_consistent"])

    def test_reused_raw_birthtime_is_flagged(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            child = write_archive(root, raw_birth_offset=-1000.0)
            self.assertFalse(child["raw_birthtime_plausible"])
            analysis = ap.analyze_archive(root, sensitivity_shift=0.1)
            child_analysis = analysis["children"][0]
            self.assertIn("hot_all", child_analysis["windows"])
            self.assertFalse(child_analysis["timing"]["raw_birthtime_plausible"])


class ComparisonTest(unittest.TestCase):
    def test_speedup_power_and_energy_ratios(self):
        def child(config, wall, power, energy):
            return {
                "case": "fr_10",
                "config": config,
                "wall_median_seconds": wall,
                "derived_energy": {
                    "combined_power_mean_w": power,
                    "ane_power_mean_w": 0.0,
                    "gpu_active_residency_mean_percent": 0.0,
                    "energy_per_hot_run_j": energy,
                    "energy_per_hot_run_per_audio_second_j": energy / 10.0,
                },
            }

        comparisons = ap.build_comparisons([
            child("hf-mps-fp16", 100.0, 10.0, 100.0),
            child("ane-pal4-greedy", 50.0, 5.0, 40.0),
            child("ane-pal4-spec32", 25.0, 4.0, 20.0),
        ])
        self.assertEqual(len(comparisons), 1)
        comparison = comparisons[0]
        self.assertAlmostEqual(comparison["wall_speedup_greedy_vs_hf"], 2.0)
        self.assertAlmostEqual(comparison["wall_speedup_spec32_vs_hf"], 4.0)
        self.assertAlmostEqual(comparison["wall_speedup_spec32_vs_greedy"], 2.0)
        self.assertAlmostEqual(comparison["energy_reduction_spec32_vs_hf_percent"], 80.0)
        self.assertAlmostEqual(comparison["energy_reduction_spec32_vs_greedy_percent"], 50.0)
        self.assertAlmostEqual(comparison["combined_power_reduction_spec32_vs_hf_percent"], 60.0)


class ArchiveTest(unittest.TestCase):
    def test_archive_analysis_has_full_capture_and_estimated_hot_window(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write_archive(root)
            analysis = ap.analyze_archive(root, sensitivity_shift=0.1)
            self.assertFalse(analysis["release_power_metrics_validated"])
            self.assertEqual(analysis["status"], "exploratory_estimated_alignment_not_release_grade")
            child = analysis["children"][0]
            self.assertEqual(child["format"]["sample_count"], 10)
            self.assertIn("full_capture", child)
            self.assertIn("hot_all", child["windows"])
            self.assertTrue(child["windows"]["hot_all"]["estimated_alignment"])
            self.assertAlmostEqual(child["windows"]["hot_all"]["duration_seconds"], 1.0)
            for key in ap.POWER_METRICS:
                self.assertAlmostEqual(
                    child["windows"]["hot_all"]["metrics"][key]["coverage_seconds"],
                    1.0,
                )
            self.assertIsNotNone(child["hot_all_sensitivity"])
            derived = child["derived_energy"]
            hot = child["windows"]["hot_all"]
            expected_j = hot["metrics"][ap.COMBINED_POWER]["mean"] * hot["duration_seconds"] / 1000.0
            self.assertAlmostEqual(derived["hot_all_energy_j"], expected_j)
            self.assertAlmostEqual(derived["energy_per_hot_run_j"], expected_j / 2.0)
            self.assertEqual(
                derived["scope"],
                "system_combined_power_during_estimated_hot_all_not_model_only",
            )
            markdown = ap.render_markdown(analysis)
            self.assertIn("estimated alignment", markdown)
            self.assertIn("two distinct series", markdown)
            self.assertIn("hot_all", markdown)

    def test_cli_writes_json_and_markdown(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write_archive(root)
            output = root / "analysis"
            code = ap.main([
                "analyze", "--archive", str(root), "--output-dir", str(output),
                "--sensitivity-shift", "0.1",
            ])
            self.assertEqual(code, 0)
            self.assertTrue((output / "powermetrics-analysis.json").exists())
            self.assertTrue((output / "powermetrics-analysis.md").exists())


if __name__ == "__main__":
    unittest.main()
