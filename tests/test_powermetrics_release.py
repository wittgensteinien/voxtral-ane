#!/usr/bin/env python3
"""Tests du validateur release powermetrics avec horloges synthétiques."""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import eval.analyze_powermetrics as legacy  # noqa: E402
import eval.powermetrics_release as release  # noqa: E402
from eval.powermetrics_capture import SCHEMA as RECEIPT_SCHEMA, timing_path_for  # noqa: E402

BASE = 1800000000.0
WEEKDAYS = ("Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun")
MONTHS = ("Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec")


def stamp(value):
    parsed = datetime.fromtimestamp(value, timezone.utc)
    return (
        f"{WEEKDAYS[parsed.weekday()]} {MONTHS[parsed.month - 1]} {parsed.day} "
        f"{parsed:%H:%M:%S} {parsed.year} +0000"
    )


def receipts(count):
    return [BASE + 0.25 + index * 0.2 for index in range(count)]


def sample_text(index, receipt):
    cpu = 1000.0 + index
    gpu = 100.0 + index
    ane = 500.0 + index
    combined = cpu + gpu + ane
    gpu_usage = 150.0 + index
    active = 10.0 + index
    return "\n".join([
        f"*** Sampled system activity ({stamp(float(int(receipt)))}) (200ms elapsed) ***",
        "**** Processor usage ****",
        f"CPU Power: {cpu} mW",
        f"GPU Power: {gpu} mW",
        f"ANE Power: {ane} mW",
        f"Combined Power (CPU + GPU + ANE): {combined} mW",
        "**** GPU usage ****",
        f"GPU HW active residency: {active}%",
        f"GPU idle residency: {100.0 - active}%",
        f"GPU Power: {gpu_usage} mW",
        "",
    ])


def event(name, wall, **extra):
    payload = {
        "schema": RECEIPT_SCHEMA,
        "event": name,
        "wall_unix": wall,
        "monotonic": 1000.0 + wall - BASE,
    }
    payload.update(extra)
    return payload


def write_case(results_dir: Path, logs_dir: Path, config="ane-pal4-spec32", case="fr_10", count=30):
    results_dir.mkdir(parents=True, exist_ok=True)
    logs_dir.mkdir(parents=True, exist_ok=True)
    raw = logs_dir / f"{config}__{case}.powermetrics.raw"
    timing = timing_path_for(raw)
    times = receipts(count)
    raw.write_text("".join(sample_text(index, value) for index, value in enumerate(times)), encoding="utf-8")
    events = [
        event("capture_start", BASE, argv=["fake"], sample_rate_ms=200, sample_count_requested=-1),
        event("process_start", BASE + 0.01, pid=42),
    ]
    for index, value in enumerate(times):
        events.append(event(
            "sample_header",
            value,
            index=index,
            header_timestamp_raw=stamp(float(int(value))),
            elapsed_ms=200.0,
        ))
    events.append(event(
        "capture_end",
        times[-1] + 0.1,
        returncode=-2,
        sample_count=count,
        stop_requested=True,
        stop_signals=[2],
    ))
    timing.write_text("".join(json.dumps(item) + "\n" for item in events), encoding="utf-8")
    walls = {"hf-mps-fp16": 100.0, "ane-pal4-greedy": 50.0, "ane-pal4-spec32": 25.0}
    doc = {
        "schema": release.BENCHMARK_SCHEMA,
        "absolute_timing_grade": "run-wall-clock/1",
        "config": config,
        "case": case,
        "source_tree_sha256": "abc123",
        "campaign_generated_at_utc": "2026-01-01T00:00:00+00:00",
        "runs_requested": 3,
        "runs": [
            {"start_unix": BASE + 1.0, "end_unix": BASE + 2.0, "wall_seconds": 1.0},
            {"start_unix": BASE + 2.2, "end_unix": BASE + 3.2, "wall_seconds": 1.0},
            {"start_unix": BASE + 3.4, "end_unix": BASE + 4.4, "wall_seconds": 1.0},
        ],
        "audio_seconds": 10.0,
        "generated_tokens_median": 100,
        "wall_median_seconds": walls[config],
        "rtf_median": walls[config] / 10.0,
        "quality_median": {"wer_truth": 0.0, "wer_vs_hf": 0.0},
    }
    doc["powermetrics"] = {
        "capture_valid": True,
        "raw_sha256": legacy.sha256_file(raw),
        "timing_sha256": legacy.sha256_file(timing),
        "raw_bytes": raw.stat().st_size,
        "log": str(raw),
    }
    result = results_dir / config / f"{case}.json"
    result.parent.mkdir(parents=True, exist_ok=True)
    result.write_text(json.dumps(doc), encoding="utf-8")
    return raw, timing, result, doc


class ValidateCaptureTest(unittest.TestCase):
    def test_absolute_capture_is_validated_with_full_coverage(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            raw, timing, _result, doc = write_case(root / "results", root / "logs")
            validated = release.validate_capture(raw, timing, doc, doc["powermetrics"])
            self.assertTrue(validated["parsed"], validated.get("error"))
            self.assertTrue(validated["format_valid"])
            self.assertTrue(validated["alignment_valid"])
            self.assertEqual(validated["alignment_grade"], release.ALIGNMENT_GRADE)
            self.assertEqual(validated["sample_count"], 30)
            self.assertAlmostEqual(validated["receipt_jitter_max_seconds"], 0.0, places=6)
            self.assertLessEqual(validated["header_residual_max_seconds"], 1.5)
            self.assertAlmostEqual(validated["hot_all"]["coverage_ratio"], 1.0, places=6)
            self.assertEqual(len(validated["hot_runs"]), 3)
            self.assertFalse(validated["hot_all"]["estimated_alignment"])
            energy = validated["energy"]
            self.assertFalse(energy["estimated_alignment"])
            self.assertEqual(energy["hot_run_count"], 3)
            self.assertEqual(len(energy["per_run_energy_j"]), 3)
            self.assertGreater(energy["combined_power_mean_w"], 0.0)
            self.assertGreater(energy["ane_power_mean_w"], 0.0)
            self.assertIsNone(validated["error"])

    def test_single_sample_probe_uses_the_same_validator(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            raw, timing, _result, doc = write_case(root / "results", root / "logs", count=1)
            validated = release.validate_probe_capture(raw, timing, doc["powermetrics"])
            self.assertTrue(validated["parsed"], validated.get("error"))
            self.assertEqual(validated["sample_count"], 1)

    def test_missing_sidecar_is_not_validated(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            raw, timing, _result, doc = write_case(root / "results", root / "logs")
            timing.unlink()
            validated = release.validate_capture(raw, timing, doc, doc["powermetrics"])
            self.assertFalse(validated["parsed"])
            self.assertIn("illisible", validated["error"])

    def test_missing_absolute_run_timestamp_is_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            raw, timing, _result, doc = write_case(root / "results", root / "logs")
            del doc["runs"][0]["start_unix"]
            validated = release.validate_capture(raw, timing, doc, doc["powermetrics"])
            self.assertFalse(validated["parsed"])
            self.assertFalse(validated["alignment_valid"])
            self.assertIn("start_unix", validated["error"])

    def test_excess_receipt_jitter_is_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            raw, timing, _result, doc = write_case(root / "results", root / "logs")
            events = [json.loads(line) for line in timing.read_text(encoding="utf-8").splitlines()]
            headers = [item for item in events if item["event"] == "sample_header"]
            headers[1]["wall_unix"] += 1.0
            timing.write_text("".join(json.dumps(item) + "\n" for item in events), encoding="utf-8")
            doc["powermetrics"]["timing_sha256"] = legacy.sha256_file(timing)
            validated = release.validate_capture(raw, timing, doc, doc["powermetrics"])
            self.assertFalse(validated["parsed"])
            self.assertIn("gigue", validated["error"])

    def test_insufficient_hot_coverage_is_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            raw, timing, _result, doc = write_case(root / "results", root / "logs")
            doc["runs"][0]["start_unix"] = BASE - 10.0
            doc["runs"][0]["end_unix"] = BASE - 9.0
            validated = release.validate_capture(raw, timing, doc, doc["powermetrics"])
            self.assertFalse(validated["parsed"])
            self.assertIn("couverture", validated["error"])

    def test_raw_sha_mismatch_is_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            raw, timing, _result, doc = write_case(root / "results", root / "logs")
            base = dict(doc["powermetrics"], raw_sha256="00" * 32)
            validated = release.validate_capture(raw, timing, doc, base)
            self.assertFalse(validated["parsed"])
            self.assertIn("SHA256", validated["error"])

    def test_timing_sha_mismatch_is_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            raw, timing, _result, doc = write_case(root / "results", root / "logs")
            base = dict(doc["powermetrics"], timing_sha256="11" * 32)
            validated = release.validate_capture(raw, timing, doc, base)
            self.assertFalse(validated["parsed"])
            self.assertIn("sidecar", validated["error"])
            self.assertIn("SHA256", validated["error"])

    def test_missing_power_metric_is_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            raw, timing, _result, doc = write_case(root / "results", root / "logs")
            raw.write_text(raw.read_text(encoding="utf-8").replace("ANE Power:", "ANE Power missing:"), encoding="utf-8")
            doc["powermetrics"]["raw_sha256"] = legacy.sha256_file(raw)
            validated = release.validate_capture(raw, timing, doc, doc["powermetrics"])
            self.assertFalse(validated["parsed"])
            self.assertFalse(validated["format_valid"])
            self.assertIn("manquantes", validated["error"])


class ReleaseReportTest(unittest.TestCase):
    def test_nine_children_report_and_comparisons(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            results = root / "results"
            logs = root / "logs"
            for config in release.CONFIGS:
                for case in release.CASES:
                    write_case(results, logs, config, case)
            (results / "summary.json").write_text(json.dumps({
                "schema": release.BENCHMARK_SCHEMA,
                "release_metrics_complete": True,
                "powermetrics": {"requested": True, "parsed": True, "alignment_valid": True},
                "generated_at_utc": "2026-01-01T00:00:00+00:00",
                "source_tree_sha256": "abc123",
                "runs": 3,
            }), encoding="utf-8")
            report = release.build_release_report(results, logs)
            self.assertTrue(report["release_power_metrics_validated"])
            self.assertEqual(report["status"], "absolute_receipt_wall_clock_validated")
            self.assertEqual(len(report["children"]), 9)
            self.assertEqual(len(report["comparisons"]), 3)
            comparison = report["comparisons"][0]
            self.assertAlmostEqual(comparison["wall_speedup_spec32_vs_hf"], 4.0)
            markdown = release.render_release_markdown(report)
            self.assertIn("alignement absolu validé", markdown)
            self.assertIn("release_power_metrics_validated` : **True**", markdown)
            self.assertIn("Couverture", markdown)
            self.assertTrue(markdown.endswith("\n"))
            self.assertFalse(markdown.endswith("\n\n"))

    def test_mixed_campaign_is_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            results = root / "results"
            logs = root / "logs"
            for config in release.CONFIGS:
                for case in release.CASES:
                    write_case(results, logs, config, case)
            (results / "summary.json").write_text(json.dumps({
                "schema": release.BENCHMARK_SCHEMA,
                "release_metrics_complete": True,
                "powermetrics": {"requested": True, "parsed": True, "alignment_valid": True},
                "generated_at_utc": "2026-01-01T00:00:00+00:00",
                "source_tree_sha256": "abc123",
                "runs": 3,
            }), encoding="utf-8")
            mixed_path = results / "ane-pal4-spec32" / "fr_10.json"
            mixed = json.loads(mixed_path.read_text(encoding="utf-8"))
            mixed["source_tree_sha256"] = "autre-campagne"
            mixed_path.write_text(json.dumps(mixed), encoding="utf-8")
            report = release.build_release_report(results, logs)
            self.assertFalse(report["release_power_metrics_validated"])
            child = next(item for item in report["children"] if item["config"] == "ane-pal4-spec32" and item["case"] == "fr_10")
            self.assertIn("source_tree_sha256", child["powermetrics"]["error"])


if __name__ == "__main__":
    unittest.main()
