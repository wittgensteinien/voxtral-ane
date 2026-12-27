#!/usr/bin/env python3
"""Tests for eval/bench_gpu_vs_ane.py: stdlib unittest and fakes only.

No torch / coreai / network / models: real child processes are never launched,
the subprocess runner is faked, and clocks are injected.
"""
from __future__ import annotations

import asyncio
import hashlib
import io
import json
import os
import signal
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import eval.bench_gpu_vs_ane as bench  # noqa: E402

HEAVY_MODULES = (
    "torch",
    "transformers",
    "coreai",
    "soundfile",
    "numpy",
    "runtime.ane_pipeline",
    "runtime.vad_chunking",
    "eval.vad_chunk_validate",
)


def make_manifest(root: Path) -> Path:
    """Temporary manifest with the three protocol cases."""
    clips = {
        name: {
            "name": name,
            "kind": "short" if name == "fr_10" else "long_concatenated",
            "wav": f"{name}.wav",
            "duration_seconds": 10.0,
            "transcript": f"transcript of {name}",
        }
        for name in ("fr_10", "fr_long_24", "en_long_58")
    }
    manifest = root / "manifest.json"
    manifest.write_text(json.dumps({"clips": clips}), encoding="utf-8")
    return manifest


def make_fake_assets(root: Path) -> Path:
    """Fake assets: empty files at expected paths, no loading."""
    assets = root / "assets"
    for case in bench.CASES:
        encoder = assets / case["encoder"] / "encoder.aimodel"
        encoder.parent.mkdir(parents=True, exist_ok=True)
        encoder.write_bytes(b"")
    for chunk in ("chunk0", "chunk1"):
        path = assets / "pal4" / chunk / "decoder.aimodel"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"")
    lm_head = assets / "lmhead" / "lmhead.aimodel"
    lm_head.parent.mkdir(parents=True, exist_ok=True)
    lm_head.write_bytes(b"")
    return assets


def make_args(root: Path, extra=()) -> SimpleNamespace:
    manifest = make_manifest(root)
    assets = make_fake_assets(root)
    model_dir = root / "model"
    model_dir.mkdir(exist_ok=True)
    argv = [
        "--manifest", str(manifest),
        "--assets-dir", str(assets),
        "--model-dir", str(model_dir),
        "--output-dir", str(root / "out"),
        "--log-dir", str(root / "logs"),
    ] + list(extra)
    args = bench.build_parser().parse_args(argv)
    args.runs_explicit = args.runs is not None
    args.runs = args.runs if args.runs is not None else bench.EXPECTED_RUNS
    return args


def fake_meta(**overrides):
    meta = {
        "generated_at_utc": "2026-01-01T00:00:00+00:00",
        "source_revision": bench.SOURCE_REVISION,
        "coreai_models_commit": bench.COREAI_MODELS_COMMIT,
        "source_tree_sha256": "abc123",
        "source_tree_files": 42,
        "source_tree_algorithm": bench.SOURCE_TREE_ALGORITHM,
        "machine": {
            "system": "Darwin",
            "machine": "arm64",
            "release": "27.0",
            "cpu_brand": "Apple M99",
            "memsize_bytes": 16 * 1024 ** 3,
        },
        "python_version": "3.11.0",
        "dtype": "float16",
        "runs": 3,
        "swap": {"used_bytes": 0, "raw": "used = 0.00M"},
        "loadavg": [0.1, 0.2, 0.3],
        "loadavg_role": "informational only; does not block the campaign",
        "cpu_idle": {
            "method": "fake top",
            "threshold_percent": 90.0,
            "samples_percent": [95.0, 95.0, 95.0],
            "median_idle_percent": 95.0,
            "min_idle_percent": 95.0,
            "error": None,
        },
        "active_processes": {"processes": [], "error": None},
        "preconditions_compliant": True,
        "derogations": [],
        "powermetrics": {"requested": False, "parsed": False, "note": "hint"},
        "memory_method": bench.MEMORY_METHOD,
    }
    meta.update(overrides)
    return meta


class MeasureHotTest(unittest.TestCase):
    """Median/min/max and warmup+3 via injectable measure_hot."""

    def test_warmup_plus_three_runs_median_min_max(self):
        readings = iter([10.0, 12.0, 12.0, 13.0, 13.0, 16.0, 16.0, 20.0])
        clock = lambda: next(readings)  # noqa: E731
        calls = []

        def invoke():
            calls.append(1)
            return {
                "text": "hello",
                "generated_ids": [5, 6],
                "generated_tokens": 2,
                "decode_tokens_per_second": 4.0,
            }

        hot = bench.measure_hot(invoke, 3, parent_start=9.0, audio_seconds=10.0, clock=clock)
        # 1 warmup + 3 hot runs in the same process.
        self.assertEqual(len(calls), 4)
        # cold_wall = end of first call - parent_start (imports+load+prep+1st call).
        self.assertAlmostEqual(hot["cold_wall_seconds"], 12.0 - 9.0)
        self.assertAlmostEqual(hot["warmup"]["wall_seconds"], 2.0)
        walls = [run["wall_seconds"] for run in hot["runs"]]
        self.assertEqual(walls, [1.0, 3.0, 4.0])
        self.assertAlmostEqual(hot["wall_median_seconds"], 3.0)
        self.assertAlmostEqual(hot["wall_min_seconds"], 1.0)
        self.assertAlmostEqual(hot["wall_max_seconds"], 4.0)
        self.assertAlmostEqual(hot["rtf_median"], 0.3)
        self.assertAlmostEqual(hot["rtf_min"], 0.1)
        self.assertAlmostEqual(hot["rtf_max"], 0.4)
        self.assertEqual(hot["runs_requested"], 3)
        self.assertTrue(hot["texts_ids_identical_across_runs"])
        self.assertAlmostEqual(hot["decode_tokens_per_second_median"], 4.0)
        self.assertEqual(hot["generated_tokens_median"], 2)

    def test_absolute_run_timestamps_are_recorded_without_changing_perf_walls(self):
        perf = iter([0.0, 1.0, 2.0, 4.0, 5.0, 9.0])
        wall = iter([100.0, 101.0, 102.0, 104.0, 105.0, 109.0])

        def invoke():
            return {"text": "x", "generated_ids": [1], "generated_tokens": 1}

        hot = bench.measure_hot(
            invoke,
            2,
            parent_start=0.0,
            clock=lambda: next(perf),
            wall_clock=lambda: next(wall),
        )
        self.assertEqual([run["wall_seconds"] for run in hot["runs"]], [2.0, 4.0])
        self.assertEqual([run["start_unix"] for run in hot["runs"]], [102.0, 105.0])
        self.assertEqual([run["end_unix"] for run in hot["runs"]], [104.0, 109.0])
        self.assertEqual([run["wall_clock_seconds"] for run in hot["runs"]], [2.0, 4.0])
        self.assertEqual(hot["hot_start_unix"], 102.0)
        self.assertEqual(hot["hot_end_unix"], 109.0)
        self.assertEqual(hot["absolute_timing_grade"], "run-wall-clock/1")

    def test_texts_ids_identical_false_when_runs_differ(self):
        readings = iter([0.0, 1.0, 1.0, 2.0, 2.0, 3.0])
        clock = lambda: next(readings)  # noqa: E731
        texts = iter(["a", "b", "a"])

        def invoke():
            return {"text": next(texts), "generated_ids": [1], "generated_tokens": 1}

        hot = bench.measure_hot(invoke, 2, parent_start=0.0, clock=clock)
        self.assertFalse(hot["texts_ids_identical_across_runs"])

    def test_measure_hot_async(self):
        readings = iter([0.0, 5.0, 5.0, 6.0, 6.0, 8.0, 8.0, 11.0])
        clock = lambda: next(readings)  # noqa: E731
        calls = []

        async def invoke():
            calls.append(1)
            return {"text": "x", "generated_ids": [1], "generated_tokens": 1}

        hot = asyncio.run(
            bench.measure_hot_async(invoke, 3, parent_start=1.0, clock=clock)
        )
        self.assertEqual(len(calls), 4)
        self.assertAlmostEqual(hot["cold_wall_seconds"], 4.0)
        self.assertAlmostEqual(hot["wall_median_seconds"], 2.0)
        self.assertAlmostEqual(hot["wall_min_seconds"], 1.0)
        self.assertAlmostEqual(hot["wall_max_seconds"], 3.0)

    def test_runs_zero_raises(self):
        """runs=0 must never reach statistics.median."""
        with self.assertRaises(ValueError):
            bench.measure_hot(lambda: {"text": "x"}, 0, 0.0)

        async def invoke():
            return {"text": "x"}

        with self.assertRaises(ValueError):
            asyncio.run(bench.measure_hot_async(invoke, 0, 0.0))


class VmStatTest(unittest.TestCase):
    SAMPLE = """Mach Virtual Memory Statistics: (page size of 16384 bytes)
Pages free:                                100.
Pages active:                              200.
Pages inactive:                            300.
Pages speculative:                         7.
Pages wired down:                          400.
Pages purgeable:                           11.
"Translation faults":                      123456.
Pages copy-on-write:                       13.
Pages zero filled:                         17.
Pages reactivated:                         19.
Pages purged:                              23.
File-backed pages:                         29.
Anonymous pages:                           31.
Pages stored in compressor:                37.
Pages occupied by compressor:              41.
Decompressions:                            43.
Compressions:                              47.
Page ins:                                  53.
Page outs:                                 59.
Swap ins:                                  61.
Swap outs:                                 67.
"""

    def test_parse_vm_stat_counters_and_page_size(self):
        parsed = bench.parse_vm_stat(self.SAMPLE)
        self.assertEqual(parsed["page_size"], 16384)
        counters = parsed["counters"]
        self.assertEqual(counters["pages_free"], 100)
        self.assertEqual(counters["pages_active"], 200)
        self.assertEqual(counters["pages_wired_down"], 400)
        self.assertEqual(counters["translation_faults"], 123456)
        self.assertEqual(counters["pages_stored_in_compressor"], 37)
        self.assertEqual(counters["swap_outs"], 67)

    def test_vm_stat_snapshot_bytes(self):
        def fake_runner(argv, **kwargs):
            return SimpleNamespace(stdout=self.SAMPLE, stderr="", returncode=0)

        snapshot = bench.vm_stat_snapshot(runner=fake_runner)
        self.assertEqual(snapshot["page_size"], 16384)
        self.assertEqual(snapshot["pages_free_bytes"], 100 * 16384)
        self.assertEqual(snapshot["pages_active_bytes"], 200 * 16384)
        self.assertEqual(snapshot["pages_stored_in_compressor_bytes"], 37 * 16384)

    def test_vm_stat_snapshot_returncode_error(self):
        """Failing vm_stat -> EXPLICIT error, not an empty snapshot."""
        def fake_runner(argv, **kwargs):
            return SimpleNamespace(stdout="", stderr="boom", returncode=1)

        snapshot = bench.vm_stat_snapshot(runner=fake_runner)
        self.assertIn("code 1", snapshot["error"])
        self.assertEqual(snapshot["stderr"], "boom")

    def test_vm_stat_snapshot_empty_output_error(self):
        def fake_runner(argv, **kwargs):
            return SimpleNamespace(stdout="garbage without counters", stderr="", returncode=0)

        snapshot = bench.vm_stat_snapshot(runner=fake_runner)
        self.assertIn("no usable counters", snapshot["error"])


class QualityIdsTest(unittest.TestCase):
    def test_quality_truth_and_vs_hf(self):
        quality = bench.compute_run_quality(
            "Hello world today",
            "hello world today",
            hf_reference={"text": "Hello world today!"},
        )
        self.assertEqual(quality["wer_truth"], 0.0)
        self.assertEqual(quality["cer_truth"], 0.0)
        self.assertTrue(quality["exact_truth"])
        self.assertEqual(quality["wer_vs_hf"], 0.0)
        self.assertTrue(quality["exact_vs_hf"])

    def test_quality_wer_partial(self):
        quality = bench.compute_run_quality("hello world today", "hello today")
        self.assertAlmostEqual(quality["wer_truth"], 1.0 / 3.0)
        self.assertIsNone(quality["wer_vs_hf"])

    def test_quality_without_transcript(self):
        quality = bench.compute_run_quality("", "text")
        self.assertIsNone(quality["wer_truth"])
        self.assertIsNone(quality["exact_truth"])

    def test_compare_ids_with_prompt_tokens(self):
        # HF returns prompt + generated: prompt is stripped via prompt_tokens.
        comparison = bench.compare_ids([5, 6, 7], [1, 2, 5, 6, 7], 2)
        self.assertTrue(comparison["equal"])
        self.assertEqual(comparison["n_hf_new"], 3)
        comparison = bench.compare_ids([5, 6, 8], [1, 2, 5, 6, 7], 2)
        self.assertFalse(comparison["equal"])
        self.assertEqual(comparison["common_prefix"], 2)
        self.assertEqual(comparison["first_divergence"], 2)

    def test_attach_quality_after_timing(self):
        hot = {
            "warmup": {"text": "hello world today", "generated_ids": [5, 6]},
            "runs": [
                {"text": "hello world today", "generated_ids": [5, 6]},
                {"text": "hello today", "generated_ids": [5, 9]},
            ],
        }
        hf_reference = {
            "text": "hello world today",
            "generated_ids": [1, 2, 5, 6],
            "prompt_tokens": 2,
        }
        bench.attach_quality(hot, "hello world today", hf_reference)
        self.assertEqual(hot["runs"][0]["quality"]["wer_truth"], 0.0)
        self.assertTrue(hot["runs"][0]["ids_vs_hf"]["equal"])
        self.assertFalse(hot["runs"][1]["ids_vs_hf"]["equal"])
        self.assertEqual(hot["quality_median"]["wer_truth"], 1.0 / 6.0)
        self.assertEqual(hot["quality_median"]["wer_vs_hf"], 1.0 / 6.0)
        self.assertEqual(hot["quality_median"]["n_runs_excluded"], 0)

    def test_vad_ids_comparison_disabled(self):
        """en_long_58 (VAD): ids_vs_hf NEVER computed, explicit note, raw IDs
        kept for trace only; prompt_tokens_sum_segments instead of single-pass."""
        hot = {
            "warmup": {"text": "hello world today", "generated_ids": [5, 6], "fusion_reliable": True},
            "runs": [
                {
                    "text": "hello world today",
                    "generated_ids": [5, 6],
                    "fusion_reliable": True,
                    "prompt_tokens_sum_segments": 7,
                }
            ],
        }
        hf_reference = {
            "text": "hello world today",
            "generated_ids": [1, 2, 5, 6],
            "prompt_tokens": 2,
        }
        bench.attach_quality(
            hot,
            "hello world today",
            hf_reference,
            compare_ids_enabled=False,
            ids_comparison_note="VAD NOTE",
        )
        run = hot["runs"][0]
        self.assertNotIn("ids_vs_hf", run)
        self.assertNotIn("ids_vs_hf", hot["warmup"])
        self.assertEqual(run["ids_comparison_note"], "VAD NOTE")
        # Raw IDs kept for traceability only.
        self.assertEqual(run["generated_ids"], [5, 6])
        self.assertEqual(run["prompt_tokens_sum_segments"], 7)
        self.assertNotIn("prompt_tokens", run)
        # TEXT comparison vs HF is still computed when fusion is reliable.
        self.assertTrue(run["quality_interpretable"])
        self.assertEqual(run["quality"]["wer_vs_hf"], 0.0)

    def test_fusion_unreliable_excludes_quality(self):
        """fusion_reliable=false -> quality None for THAT run, excluded from aggregates."""
        hot = {
            "warmup": {"text": "hello world today", "generated_ids": [5, 6], "fusion_reliable": True},
            "runs": [
                {"text": "hello world today", "generated_ids": [5, 6], "fusion_reliable": True},
                {"text": "wrong text", "generated_ids": [9], "fusion_reliable": False},
            ],
        }
        bench.attach_quality(hot, "hello world today")
        good, bad = hot["runs"]
        self.assertTrue(good["quality_interpretable"])
        self.assertEqual(good["quality"]["wer_truth"], 0.0)
        self.assertFalse(bad["quality_interpretable"])
        for key, value in bad["quality"].items():
            self.assertIsNone(value, key)
        # Aggregates: only the reliable run counts.
        self.assertEqual(hot["quality_median"]["wer_truth"], 0.0)
        self.assertEqual(hot["quality_median"]["n_runs_interpretable"], 1)
        self.assertEqual(hot["quality_median"]["n_runs_excluded"], 1)
        self.assertEqual(hot["quality_runs_excluded"], 1)

    def test_aggregate_quality_all_excluded(self):
        aggregated = bench.aggregate_quality(
            [{"quality_interpretable": False, "quality": dict(bench.EMPTY_QUALITY)}]
        )
        self.assertIsNone(aggregated["wer_truth"])
        self.assertIsNone(aggregated["wer_vs_hf"])
        self.assertEqual(aggregated["n_runs_interpretable"], 0)
        self.assertEqual(aggregated["n_runs_excluded"], 1)

    def test_extract_hf_reference_exposes_stability(self):
        hf_doc = {
            "runs": [{"text": "t", "generated_ids": [1], "prompt_tokens": 2}],
            "texts_ids_identical_across_runs": False,
        }
        reference = bench.extract_hf_reference(hf_doc, "/tmp/hf.json")
        self.assertFalse(reference["stable"])
        self.assertFalse(reference["texts_ids_identical_across_runs"])
        self.assertEqual(reference["n_runs"], 1)
        hf_doc["texts_ids_identical_across_runs"] = True
        self.assertTrue(bench.extract_hf_reference(hf_doc, "/tmp/hf.json")["stable"])
        del hf_doc["texts_ids_identical_across_runs"]
        self.assertIsNone(bench.extract_hf_reference(hf_doc, "/tmp/hf.json")["stable"])


class PreconditionsTest(unittest.TestCase):
    @staticmethod
    def cpu(median=95.0, error=None):
        return {
            "median_idle_percent": median,
            "samples_percent": [median, median, median],
            "threshold_percent": bench.CPU_IDLE_THRESHOLD_PERCENT,
            "error": error,
        }

    @staticmethod
    def processes(items=None, error=None):
        return {"processes": [] if items is None else items, "error": error}

    def evaluate(self, swap=0, cpu=None, runs=3, explicit=False, active=None, **kwargs):
        return bench.evaluate_preconditions(
            swap,
            self.cpu() if cpu is None else cpu,
            runs,
            explicit,
            active_processes=self.processes() if active is None else active,
            **kwargs,
        )

    def test_nominal_compliant_even_with_high_loadavg_metadata(self):
        # Loadavg is no longer passed to evaluation: it is only recorded.
        violations, derogations = self.evaluate(cpu=self.cpu(95.0))
        self.assertEqual(violations, [])
        self.assertEqual(derogations, [])

    def test_swap_refused_by_default_then_derogation(self):
        violations, _ = self.evaluate(swap=1024)
        self.assertTrue(any("swap" in v for v in violations))
        violations, derogations = self.evaluate(swap=1024, allow_nonzero_swap=True)
        self.assertEqual(violations, [])
        self.assertTrue(any("swap" in d for d in derogations))

    def test_low_cpu_idle_refused(self):
        violations, derogations = self.evaluate(cpu=self.cpu(89.99))
        self.assertTrue(any("CPU idle" in v for v in violations))
        self.assertEqual(derogations, [])

    def test_cpu_measurement_error_refused(self):
        violations, _ = self.evaluate(cpu=self.cpu(None, error="top unavailable"))
        self.assertTrue(any("top unavailable" in v for v in violations))
        violations, _ = self.evaluate(cpu=self.cpu(None))
        self.assertTrue(any("CPU idle unmeasurable" in v for v in violations))

    def test_active_ane_process_refused(self):
        active = self.processes([{"pid": 42, "comm": "Python", "marker": ".aimodel"}])
        violations, _ = self.evaluate(active=active)
        self.assertTrue(any("pid 42" in v for v in violations))

    def test_process_measurement_error_refused(self):
        violations, _ = self.evaluate(active=self.processes(None, error="ps unavailable"))
        self.assertTrue(any("ps unavailable" in v for v in violations))
        violations, _ = self.evaluate(active=None)
        # None is replaced by the empty fake in helper; test the missing case directly.
        violations, _ = bench.evaluate_preconditions(0, self.cpu(), 3, False, active_processes=None)
        self.assertTrue(any("unverifiable" in v for v in violations))

    def test_runs_not_three(self):
        violations, _ = self.evaluate(runs=5)
        self.assertTrue(any("runs" in v for v in violations))
        violations, derogations = self.evaluate(runs=5, explicit=True)
        self.assertEqual(violations, [])
        self.assertTrue(any("runs=5" in d for d in derogations))

    def test_swap_none_refused(self):
        violations, derogations = self.evaluate(swap=None)
        self.assertTrue(any("swap unmeasurable" in v for v in violations))
        self.assertEqual(derogations, [])
        violations, derogations = self.evaluate(swap=None, allow_nonzero_swap=True)
        self.assertTrue(any("swap unmeasurable" in v for v in violations))
        self.assertEqual(derogations, [])

    def test_runs_zero_refused_even_with_derogation(self):
        violations, derogations = self.evaluate(runs=0, explicit=True)
        self.assertTrue(any("runs=0 < 1" in v for v in violations))
        self.assertEqual(derogations, [])
        violations, _ = self.evaluate(runs=-2, explicit=True)
        self.assertTrue(any("runs=-2 < 1" in v for v in violations))

    def test_parse_swap_usage(self):
        self.assertEqual(
            bench.parse_swap_usage("vm.swapusage: total = 2048.00M  used = 0.00M  free = 2048.00M"),
            0,
        )
        self.assertEqual(
            bench.parse_swap_usage("total = 1.00G  used = 256.00M  free = 768.00M"),
            256 * 1024 * 1024,
        )
        self.assertEqual(bench.parse_swap_usage("used = 1.50G"), int(1.5 * 1024 ** 3))
        self.assertEqual(bench.parse_swap_usage("used = 94,75M"), int(94.75 * 1024 ** 2))
        with self.assertRaises(ValueError):
            bench.parse_swap_usage("no swap here")


class CpuIdleMeasurementTest(unittest.TestCase):
    SAMPLE = """Processes: 660 total, 3 running, 657 sleeping
CPU usage: 12.50% user, 18.26% sys, 69.23% idle
CPU usage: 3.17% user, 3.36% sys, 93.46% idle
CPU usage: 4,00% user, 2,00% sys, 94,00% idle
CPU usage: 5.00% user, 1.00% sys, 92.00% idle
"""

    def test_parse_decimal_comma_and_english_lines(self):
        self.assertEqual(
            bench.parse_cpu_idle_samples(self.SAMPLE),
            [69.23, 93.46, 94.0, 92.0],
        )

    def test_median_ignores_first_cumulative_sample(self):
        def fake_runner(argv, **kwargs):
            return SimpleNamespace(returncode=0, stdout=self.SAMPLE, stderr="")

        measured = bench.measure_cpu_idle(runner=fake_runner)
        self.assertIsNone(measured["error"])
        self.assertEqual(measured["ignored_first_sample_percent"], 69.23)
        self.assertEqual(measured["samples_percent"], [93.46, 94.0, 92.0])
        self.assertEqual(measured["median_idle_percent"], 93.46)
        self.assertEqual(measured["min_idle_percent"], 92.0)

    def test_incomplete_or_failed_top_is_explicit_error(self):
        def incomplete(argv, **kwargs):
            return SimpleNamespace(returncode=0, stdout="CPU usage: 1% user, 99% idle\n", stderr="")

        measured = bench.measure_cpu_idle(runner=incomplete)
        self.assertIsNone(measured["median_idle_percent"])
        self.assertIn("samples", measured["error"])

        def failed(argv, **kwargs):
            return SimpleNamespace(returncode=1, stdout="", stderr="boom")

        measured = bench.measure_cpu_idle(runner=failed)
        self.assertIsNone(measured["median_idle_percent"])
        self.assertIn("code 1", measured["error"])


class ActiveProcessMeasurementTest(unittest.TestCase):
    def test_own_process_excluded_and_other_ane_process_detected(self):
        output = "\n".join([
            "100 Python eval/bench_gpu_vs_ane.py --powermetrics",
            "101 Python runtime/transcribe_ane.py --wav x.wav",
            "102 powermetrics --samplers cpu_power",
            "103 zsh -c echo bench_gpu_vs_ane.py",
        ])

        def fake_runner(argv, **kwargs):
            return SimpleNamespace(returncode=0, stdout=output, stderr="")

        found = bench.find_active_ane_processes(runner=fake_runner, own_pid=100)
        self.assertIsNone(found["error"])
        self.assertEqual([p["pid"] for p in found["processes"]], [101, 102])

    def test_ps_error_is_not_empty_process_list(self):
        def fake_runner(argv, **kwargs):
            return SimpleNamespace(returncode=1, stdout="", stderr="boom")

        found = bench.find_active_ane_processes(runner=fake_runner, own_pid=100)
        self.assertIsNone(found["processes"])
        self.assertIn("code 1", found["error"])


class ParentOrderTest(unittest.TestCase):
    """Sequential order of parent commands: all HF cases then ANE."""

    def test_plan_order_and_hf_json_passing(self):
        with tempfile.TemporaryDirectory() as tmp:
            args = make_args(Path(tmp))
            manifest = bench.load_manifest(args.manifest)
            plan = bench.plan_children(args, manifest)
            self.assertEqual(len(plan), 9)  # 3 configs x 3 cases
            sequence = [(spec.config["name"], spec.case["name"]) for spec in plan]
            self.assertEqual(
                sequence,
                [
                    ("hf-mps-fp16", "fr_10"),
                    ("hf-mps-fp16", "fr_long_24"),
                    ("hf-mps-fp16", "en_long_58"),
                    ("ane-pal4-greedy", "fr_10"),
                    ("ane-pal4-greedy", "fr_long_24"),
                    ("ane-pal4-greedy", "en_long_58"),
                    ("ane-pal4-spec32", "fr_10"),
                    ("ane-pal4-spec32", "fr_long_24"),
                    ("ane-pal4-spec32", "en_long_58"),
                ],
            )
            for spec in plan:
                output = bench.child_output_path(args, spec.config["name"], spec.case["name"])
                hf_json = (
                    None
                    if spec.config["kind"] == "hf"
                    else bench.child_output_path(args, bench.HF_CONFIG, spec.case["name"])
                )
                argv = bench.child_argv(spec, args, 123.5, output, hf_json)
                self.assertIn("--child", argv)
                self.assertEqual(argv[argv.index("--parent-start") + 1], repr(123.5))
                self.assertEqual(argv[argv.index("--output") + 1], str(output))
                if spec.config["kind"] == "hf":
                    self.assertNotIn("--hf-json", argv)
                else:
                    # The ANE child receives the HF JSON of the SAME case from this campaign.
                    self.assertEqual(
                        argv[argv.index("--hf-json") + 1],
                        str(Path(args.output_dir) / "hf-mps-fp16" / f"{spec.case['name']}.json"),
                    )

    def _fake_child_doc(self, config, case):
        doc = {
            "schema": bench.SCHEMA,
            "config": config,
            "case": case,
            "kind": "hf" if config == bench.HF_CONFIG else "ane-direct",
            "cold_wall_seconds": 12.0,
            "wall_median_seconds": 2.0,
            "wall_min_seconds": 1.5,
            "wall_max_seconds": 2.5,
            "rtf_median": 0.2,
            "decode_tokens_per_second_median": 30.0,
            "generated_tokens_median": 60,
            "quality_median": {"wer_truth": 0.1, "wer_vs_hf": 0.0},
            "texts_ids_identical_across_runs": True,
            "memory": {"max_rss_bytes": 1024},
            "warmup": {"text": "t", "generated_ids": [1]},
            "runs": [{"text": "t", "generated_ids": [1], "wall_seconds": 2.0}],
        }
        if config != bench.HF_CONFIG:
            doc["hf_reference"] = {
                "stable": True,
                "source": "current campaign",
                "text": "t",
                "generated_ids": [1],
                "prompt_tokens": 1,
            }
            doc["ids_comparison_note"] = bench.DIRECT_IDS_NOTE
        return doc

    def test_run_campaign_sequential_and_summaries(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            args = make_args(root)
            calls = []

            def fake_runner(argv, stdout=None, stderr=None):
                calls.append(list(argv))
                config = argv[argv.index("--config") + 1]
                case = argv[argv.index("--case") + 1]
                output = Path(argv[argv.index("--output") + 1])
                bench.atomic_write_json(output, self._fake_child_doc(config, case))
                return SimpleNamespace(returncode=0)

            clock_values = iter(range(1000))
            clock = lambda: float(next(clock_values))  # noqa: E731
            with redirect_stdout(io.StringIO()):
                code = bench.run_campaign(
                    args, meta=fake_meta(), runner=fake_runner, clock=clock
                )
            self.assertEqual(code, 0)
            # Strictly sequential: 9 calls, in plan order.
            self.assertEqual(len(calls), 9)
            sequence = [
                (argv[argv.index("--config") + 1], argv[argv.index("--case") + 1])
                for argv in calls
            ]
            self.assertEqual(sequence[:3], [("hf-mps-fp16", c) for c in ("fr_10", "fr_long_24", "en_long_58")])
            self.assertEqual([c for c, _ in sequence[3:6]], ["ane-pal4-greedy"] * 3)
            self.assertEqual([c for c, _ in sequence[6:]], ["ane-pal4-spec32"] * 3)
            # ANE children receive the fresh HF reference for the same case.
            for argv in calls[3:]:
                case = argv[argv.index("--case") + 1]
                self.assertEqual(
                    argv[argv.index("--hf-json") + 1],
                    str(root / "out" / "hf-mps-fp16" / f"{case}.json"),
                )
            # One JSON per config/case + summary.json + summary.md.
            for config in ("hf-mps-fp16", "ane-pal4-greedy", "ane-pal4-spec32"):
                for case in ("fr_10", "fr_long_24", "en_long_58"):
                    self.assertTrue((root / "out" / config / f"{case}.json").exists())
            summary = json.loads((root / "out" / "summary.json").read_text(encoding="utf-8"))
            self.assertTrue(summary["preconditions_compliant"])
            self.assertNotIn("protocol_compliant", summary)
            # parsed=false -> release never declared complete.
            self.assertFalse(summary["release_metrics_complete"])
            self.assertEqual(summary["warnings"], [])
            md = (root / "out" / "summary.md").read_text(encoding="utf-8")
            self.assertIn("Median", md)
            self.assertIn("Memory / Power", md)
            # The parent enriched the child JSON with its total wall time.
            enriched = json.loads((root / "out" / "hf-mps-fp16" / "fr_10.json").read_text(encoding="utf-8"))
            self.assertIn("parent_wall_seconds", enriched)
            self.assertTrue(enriched["preconditions_compliant"])

    def test_production_path_uses_monitored_popen_for_all_children(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            args = make_args(root)
            calls = []

            def fake_child_popen(argv, **kwargs):
                calls.append((list(argv), dict(kwargs)))
                config = argv[argv.index("--config") + 1]
                case = argv[argv.index("--case") + 1]
                output = Path(argv[argv.index("--output") + 1])
                bench.atomic_write_json(output, self._fake_child_doc(config, case))
                return FakeProc(returncode=0)

            with redirect_stdout(io.StringIO()):
                code = bench.run_campaign(
                    args,
                    meta=fake_meta(),
                    runner=None,
                    child_popen=fake_child_popen,
                    clock=lambda: 0.0,
                    sleep_func=lambda _seconds: None,
                )
            self.assertEqual(code, 0)
            self.assertEqual(len(calls), 9)
            for _argv, kwargs in calls:
                self.assertEqual(kwargs.get("process_group"), 0)
                self.assertFalse(kwargs.get("start_new_session", False))

    def test_run_campaign_stops_on_child_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            args = make_args(Path(tmp))

            def failing_runner(argv, stdout=None, stderr=None):
                return SimpleNamespace(returncode=1)

            with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                code = bench.run_campaign(
                    args, meta=fake_meta(), runner=failing_runner, clock=lambda: 0.0
                )
            self.assertEqual(code, 1)

    def test_main_green_preflight_passes_measurements_to_campaign(self):
        with tempfile.TemporaryDirectory() as tmp:
            args = make_args(Path(tmp))
            argv = [
                "--manifest", str(args.manifest),
                "--assets-dir", str(args.assets_dir),
                "--model-dir", str(args.model_dir),
                "--output-dir", str(args.output_dir),
                "--log-dir", str(args.log_dir),
            ]
            cpu = {
                "median_idle_percent": 96.0,
                "samples_percent": [95.0, 96.0, 97.0],
                "threshold_percent": 90.0,
                "error": None,
            }
            active = {"processes": [], "error": None}
            with (
                patch.object(bench, "read_swap_usage", return_value={"used_bytes": 0}),
                patch.object(bench, "read_loadavg", return_value=None),
                patch.object(bench, "measure_cpu_idle", return_value=cpu),
                patch.object(bench, "find_active_ane_processes", return_value=active),
                patch.object(bench, "find_missing_assets", return_value=[]),
                patch.object(bench, "run_campaign", return_value=0) as campaign_mock,
                patch.object(bench, "source_tree_sha256", return_value=("abc", 1)),
                patch.object(bench, "read_sysctl", return_value={"value": None, "error": None}),
            ):
                code = bench.main(argv)
            self.assertEqual(code, 0)
            campaign_mock.assert_called_once()
            meta = campaign_mock.call_args.kwargs["meta"]
            self.assertIs(meta["cpu_idle"], cpu)
            self.assertIs(meta["active_processes"], active)
            self.assertIsNone(meta["loadavg"])
            self.assertTrue(meta["preconditions_compliant"])

    def test_main_refuses_missing_assets_before_campaign(self):
        """Missing ANE assets -> refused BEFORE long HF runs."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest = make_manifest(root)
            model_dir = root / "model"
            model_dir.mkdir()
            argv = [
                "--manifest", str(manifest),
                "--assets-dir", str(root / "missing-assets"),
                "--model-dir", str(model_dir),
                "--output-dir", str(root / "out"),
                "--log-dir", str(root / "logs"),
            ]
            with (
                patch.object(bench, "read_swap_usage", return_value={"used_bytes": 0, "raw": "used = 0.00M"}),
                patch.object(bench, "read_loadavg", return_value=[0.1, 0.2, 0.3]),
                patch.object(bench, "measure_cpu_idle", return_value={
                    "median_idle_percent": 95.0,
                    "samples_percent": [95.0, 95.0, 95.0],
                    "threshold_percent": 90.0,
                    "error": None,
                }),
                patch.object(bench, "find_active_ane_processes", return_value={
                    "processes": [], "error": None,
                }),
                patch.object(bench, "run_campaign") as campaign_mock,
                redirect_stderr(io.StringIO()) as stderr,
            ):
                code = bench.main(argv)
            self.assertEqual(code, 2)
            campaign_mock.assert_not_called()
            self.assertIn("missing required assets", stderr.getvalue())

    def test_preflight_only_success_never_launches_campaign(self):
        with tempfile.TemporaryDirectory() as tmp:
            args = make_args(Path(tmp))
            argv = [
                "--preflight-only",
                "--manifest", str(args.manifest),
                "--assets-dir", str(args.assets_dir),
                "--model-dir", str(args.model_dir),
                "--output-dir", str(args.output_dir),
                "--log-dir", str(args.log_dir),
            ]
            with (
                patch.object(bench, "read_swap_usage", return_value={"used_bytes": 0}),
                patch.object(bench, "read_loadavg", return_value=[99.0, 99.0, 99.0]),
                patch.object(bench, "measure_cpu_idle", return_value={
                    "median_idle_percent": 95.0,
                    "samples_percent": [94.0, 95.0, 96.0],
                    "error": None,
                }),
                patch.object(bench, "find_active_ane_processes", return_value={
                    "processes": [], "error": None,
                }),
                patch.object(bench, "run_campaign") as campaign_mock,
                patch.object(bench, "find_missing_assets") as assets_mock,
                redirect_stdout(io.StringIO()) as stdout,
            ):
                code = bench.main(argv)
            self.assertEqual(code, 0)
            campaign_mock.assert_not_called()
            assets_mock.assert_not_called()
            self.assertIn("PREFLIGHT OK", stdout.getvalue())
            self.assertIn("99.0", stdout.getvalue())

    def test_preflight_only_refuses_low_cpu_before_assets(self):
        with tempfile.TemporaryDirectory() as tmp:
            args = make_args(Path(tmp))
            argv = [
                "--preflight-only",
                "--manifest", str(args.manifest),
                "--assets-dir", str(args.assets_dir),
                "--model-dir", str(args.model_dir),
            ]
            with (
                patch.object(bench, "read_swap_usage", return_value={"used_bytes": 0}),
                patch.object(bench, "read_loadavg", return_value=[0.1, 0.2, 0.3]),
                patch.object(bench, "measure_cpu_idle", return_value={
                    "median_idle_percent": 20.0, "error": None,
                }),
                patch.object(bench, "find_active_ane_processes", return_value={
                    "processes": [], "error": None,
                }),
                patch.object(bench, "run_campaign") as campaign_mock,
                patch.object(bench, "find_missing_assets") as assets_mock,
                redirect_stderr(io.StringIO()) as stderr,
            ):
                code = bench.main(argv)
            self.assertEqual(code, 2)
            campaign_mock.assert_not_called()
            assets_mock.assert_not_called()
            self.assertIn("CPU idle", stderr.getvalue())

    def test_find_missing_assets_factorized(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            args = make_args(root)
            self.assertEqual(bench.find_missing_assets(args), [])
            args.assets_dir = root / "missing"
            missing = bench.find_missing_assets(args)
            self.assertTrue(any("encoder1600" in item for item in missing))
            self.assertTrue(any("lmhead" in item for item in missing))


class ResumeTest(unittest.TestCase):
    """Strict JSON resume, always explicitly diagnostic."""

    def _doc(self, spec):
        config = spec.config
        case = spec.case
        kind = "hf" if config["kind"] == "hf" else f"ane-{case['mode']}"
        doc = {
            "schema": bench.SCHEMA,
            "config": config["name"],
            "case": case["name"],
            "kind": kind,
            "runs_requested": 3,
            "max_new": 1024,
            "ctx": 512,
            "prefill_qlen": 8,
            "source_revision": bench.SOURCE_REVISION,
            "coreai_models_commit": bench.COREAI_MODELS_COMMIT,
            "source_tree_sha256": "abc123",
            "dtype": "float16",
            "preconditions_compliant": True,
            "cold_wall_seconds": 10.0,
            "parent_wall_seconds": 12.0,
            "wall_median_seconds": 2.0,
            "wall_min_seconds": 1.8,
            "wall_max_seconds": 2.2,
            "rtf_median": 0.2,
            "decode_tokens_per_second_median": 20.0,
            "generated_tokens_median": 40,
            "quality_median": {"wer_truth": 0.0, "wer_vs_hf": 0.0},
            "texts_ids_identical_across_runs": True,
            "memory": {"max_rss_bytes": 1024},
            "powermetrics": {
                "raw_sha256": "ab" * 32,
                "raw_bytes": 100,
                "capture_valid": True,
                "parsed": False,
            },
            "warmup": {"text": "t", "generated_ids": [1], "prompt_tokens": 1},
            "runs": [
                {"text": "t", "generated_ids": [1], "prompt_tokens": 1, "wall_seconds": 2.0}
                for _ in range(3)
            ],
        }
        if config["kind"] == "ane":
            doc.update({
                "spec_draft": config["spec_draft"],
                "fallback": "none",
                "encoder": case["encoder"],
                "t_mel": case["t_mel"],
                "hf_reference": {"stable": True, "text": "t", "generated_ids": [1]},
            })
        return doc

    def test_resume_all_valid_children_never_launches_process_and_marks_diagnostic(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            args = make_args(root, extra=["--resume", "--powermetrics"])
            manifest = bench.load_manifest(args.manifest)
            plan = bench.plan_children(args, manifest)
            before = {}
            for spec in plan:
                path = bench.child_output_path(args, spec.config["name"], spec.case["name"])
                bench.atomic_write_json(path, self._doc(spec))
                before[path] = path.read_bytes()
            calls = []

            def forbidden(*argv, **kwargs):
                calls.append((argv, kwargs))
                raise AssertionError("no process should be launched")

            meta = fake_meta(powermetrics={"requested": True, "parsed": False, "note": "x"})
            with redirect_stdout(io.StringIO()):
                code = bench.run_campaign(
                    args,
                    meta=meta,
                    runner=forbidden,
                    sudo_runner=forbidden,
                    clock=lambda: 0.0,
                )
            self.assertEqual(code, 0)
            self.assertEqual(calls, [])
            self.assertEqual(len(meta["resumed_children"]), 9)
            self.assertEqual(meta["resume_warnings"], [])
            for path, content in before.items():
                self.assertEqual(path.read_bytes(), content)  # measurements not overwritten
            summary = json.loads((root / "out" / "summary.json").read_text(encoding="utf-8"))
            self.assertFalse(summary["release_metrics_complete"])
            self.assertTrue(any("--resume mode" in r for r in summary["release_metrics_reasons"]))
            self.assertIn("diagnostic only", (root / "out" / "summary.md").read_text(encoding="utf-8"))

    def test_legacy_hf_json_is_allowed_with_visible_warnings(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            args = make_args(root, extra=["--powermetrics"])
            spec = bench.plan_children(args, bench.load_manifest(args.manifest))[0]
            doc = self._doc(spec)
            doc["schema"] = bench.LEGACY_SCHEMA
            del doc["source_tree_sha256"]
            raw = root / "legacy.raw"
            raw.write_bytes(b"sudo: a password is required\n")
            del doc["powermetrics"]["capture_valid"]
            doc["powermetrics"]["log"] = str(raw)
            errors, warnings = bench.validate_resume_doc(doc, spec, args, fake_meta())
            self.assertEqual(errors, [])
            self.assertTrue(any("legacy schema" in w for w in warnings))
            self.assertTrue(any("source_tree_sha256 missing" in w for w in warnings))
            self.assertTrue(any("invalid legacy" in w for w in warnings))

    def test_resume_refuses_protocol_mismatch_before_child(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            args = make_args(root, extra=["--resume"])
            spec = bench.plan_children(args, bench.load_manifest(args.manifest))[0]
            doc = self._doc(spec)
            doc["max_new"] = 999
            path = bench.child_output_path(args, spec.config["name"], spec.case["name"])
            bench.atomic_write_json(path, doc)
            calls = []

            def forbidden(argv, **kwargs):
                calls.append(argv)
                return SimpleNamespace(returncode=0)

            stderr = io.StringIO()
            with redirect_stdout(io.StringIO()), redirect_stderr(stderr):
                code = bench.run_campaign(
                    args,
                    meta=fake_meta(),
                    runner=forbidden,
                    clock=lambda: 0.0,
                )
            self.assertEqual(code, 2)
            self.assertEqual(calls, [])
            self.assertIn("max_new", stderr.getvalue())
            self.assertFalse((root / "out" / "summary.json").exists())


class DryRunTest(unittest.TestCase):
    def test_dry_run_lightweight_on_temp_manifest_and_fake_assets(self):
        with tempfile.TemporaryDirectory() as tmp:
            args = make_args(Path(tmp))
            before = set(sys.modules)
            buffer = io.StringIO()
            with (
                patch.object(
                    bench, "read_swap_usage",
                    side_effect=AssertionError("swap must not be checked during dry-run"),
                ),
                patch.object(
                    bench, "read_loadavg",
                    side_effect=AssertionError("load must not be checked during dry-run"),
                ),
                patch.object(
                    bench, "measure_cpu_idle",
                    side_effect=AssertionError("CPU must not be measured during dry-run"),
                ),
                patch.object(
                    bench, "find_active_ane_processes",
                    side_effect=AssertionError("processes must not be measured during dry-run"),
                ),
                redirect_stdout(buffer),
            ):
                code = bench.main([
                    "--dry-run",
                    "--manifest", str(args.manifest),
                    "--assets-dir", str(args.assets_dir),
                    "--model-dir", str(args.model_dir),
                    "--output-dir", str(args.output_dir),
                    "--log-dir", str(args.log_dir),
                ])
            self.assertEqual(code, 0)
            output = buffer.getvalue()
            self.assertIn("DRY-RUN PLAN", output)
            self.assertIn("hf-mps-fp16 / fr_10", output)
            self.assertIn("ane-pal4-spec32 / en_long_58", output)
            self.assertIn("strictly sequential", output)
            # No heavy module loaded by dry-run.
            loaded = {
                name for name in set(sys.modules) - before
                if name.split(".")[0] in {h.split(".")[0] for h in HEAVY_MODULES}
                or name in HEAVY_MODULES
            }
            self.assertEqual(loaded, set())

    def test_dry_run_missing_assets_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest = make_manifest(root)
            model_dir = root / "model"
            model_dir.mkdir()
            with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                code = bench.main([
                    "--dry-run",
                    "--manifest", str(manifest),
                    "--assets-dir", str(root / "missing-assets"),
                    "--model-dir", str(model_dir),
                ])
            self.assertEqual(code, 2)


class SummaryTest(unittest.TestCase):
    """Summary built from fake JSONs with a fresh HF reference."""

    def _fake_results(self, root: Path) -> dict:
        hf_doc = {
            "config": "hf-mps-fp16",
            "case": "fr_10",
            "kind": "hf",
            "cold_wall_seconds": 20.0,
            "parent_wall_seconds": 25.0,
            "wall_median_seconds": 2.0,
            "wall_min_seconds": 1.8,
            "wall_max_seconds": 2.2,
            "rtf_median": 0.2,
            "decode_tokens_per_second_median": 50.0,
            "quality_median": {"wer_truth": 0.1, "wer_vs_hf": None},
            "texts_ids_identical_across_runs": True,
            "memory": {"max_rss_bytes": 4096},
            "powermetrics": None,
            "runs": [{
                "text": "hello world today",
                "generated_ids": [1, 2, 5, 6],
                "prompt_tokens": 2,
            }],
            "warmup": {"text": "hello world today", "generated_ids": [1, 2, 5, 6]},
        }
        hf_path = root / "hf-mps-fp16" / "fr_10.json"
        bench.atomic_write_json(hf_path, hf_doc)
        hf_reference = bench.extract_hf_reference(hf_doc, hf_path)
        self.assertEqual(hf_reference["prompt_tokens"], 2)
        self.assertTrue(hf_reference["stable"])
        self.assertIn("current campaign", hf_reference["source"])
        ane_doc = {
            "config": "ane-pal4-spec32",
            "case": "fr_10",
            "kind": "ane-direct",
            "cold_wall_seconds": 15.0,
            "parent_wall_seconds": 18.0,
            "wall_median_seconds": 1.0,
            "wall_min_seconds": 0.9,
            "wall_max_seconds": 1.4,
            "rtf_median": 0.1,
            "decode_tokens_per_second_median": 80.0,
            "quality_median": {"wer_truth": 0.1, "wer_vs_hf": 0.0},
            "texts_ids_identical_across_runs": True,
            "memory": {"max_rss_bytes": 8192},
            "powermetrics": None,
            "hf_reference": hf_reference,
            "ids_comparison_note": bench.DIRECT_IDS_NOTE,
            "runs": [{"text": "hello world today", "generated_ids": [5, 6]}],
            "warmup": {"text": "hello world today", "generated_ids": [5, 6]},
        }
        return {
            ("hf-mps-fp16", "fr_10"): hf_doc,
            ("ane-pal4-spec32", "fr_10"): ane_doc,
        }

    def test_summary_uses_new_hf_reference(self):
        with tempfile.TemporaryDirectory() as tmp:
            results = self._fake_results(Path(tmp))
            summary = bench.build_summary(results, fake_meta())
            row = summary["results"]["ane-pal4-spec32"]["fr_10"]
            # WER vs HF computed against THIS campaign's fresh HF reference.
            self.assertEqual(row["quality_median"]["wer_vs_hf"], 0.0)
            self.assertIn("current campaign", row["hf_reference"]["source"])
            self.assertEqual(row["wall_median_seconds"], 1.0)
            self.assertEqual(row["max_rss_bytes"], 8192)
            md = bench.render_summary_md(summary)
            self.assertIn("| Config | Case | Cold (s) | Median (s) | RTF | Min (s) | Max (s) | tok/s | WER truth | WER vs HF | Alerts |", md)
            self.assertIn("ane-pal4-spec32", md)
            # Mandatory protocol notes.
            self.assertIn("non-quantized", md)
            self.assertIn("fallback='none'", md)
            self.assertIn("not an exhaustive measure of unified ANE memory", md)
            self.assertIn("powermetrics", md)
            self.assertIn("bimodality", md)
            self.assertIn("older validation `hf-mps` references", md)
            self.assertIn("preconditions_compliant", md)
            self.assertNotIn("protocol_compliant", md)
            # Memory / Power table visible in Markdown.
            self.assertIn("## Memory / Power", md)
            self.assertIn("Max RSS (GiB)", md)
            self.assertIn("release_metrics_complete", md)

    def test_preconditions_compliant_false_on_derogation(self):
        with tempfile.TemporaryDirectory() as tmp:
            results = self._fake_results(Path(tmp))
            meta = fake_meta(
                preconditions_compliant=False,
                derogations=["runs=5 instead of 3 (exploratory via --runs)"],
                runs=5,
            )
            summary = bench.build_summary(results, meta)
            self.assertFalse(summary["preconditions_compliant"])
            self.assertFalse(summary["release_metrics_complete"])
            self.assertIn("preconditions_compliant=false", summary["release_metrics_reasons"][0])
            md = bench.render_summary_md(summary)
            self.assertIn("preconditions_compliant: False", md)
            self.assertIn("release_metrics_complete: False", md)
            self.assertIn("Derogation", md)

    def test_release_metrics_complete_false_while_powermetrics_unparsed(self):
        with tempfile.TemporaryDirectory() as tmp:
            results = self._fake_results(Path(tmp))
            summary = bench.build_summary(results, fake_meta())
            self.assertFalse(summary["release_metrics_complete"])
            self.assertTrue(
                any("powermetrics parsed=false" in reason
                    for reason in summary["release_metrics_reasons"])
            )
            md = bench.render_summary_md(summary)
            self.assertIn("Incomplete reason", md)

    def test_release_metrics_complete_true_when_all_present(self):
        """Guardrail: the field is not trivially always false."""
        with tempfile.TemporaryDirectory() as tmp:
            results = self._fake_results(Path(tmp))
            for doc in results.values():
                doc["powermetrics"] = {
                    "raw_sha256": "ab" * 32,
                    "timing_sha256": "cd" * 32,
                    "raw_bytes": 100,
                    "capture_valid": True,
                    "parsed": True,
                    "alignment_valid": True,
                    "hot_all": {"coverage_ratio": 1.0},
                    "energy": {},
                }
            meta = fake_meta(powermetrics={
                "requested": True,
                "parsed": True,
                "alignment_valid": True,
                "note": "validated",
            })
            summary = bench.build_summary(results, meta)
            self.assertEqual(summary["release_metrics_reasons"], [])
            self.assertTrue(summary["release_metrics_complete"])
            md = bench.render_summary_md(summary)
            self.assertIn("release_metrics_complete: True", md)

    def test_release_complete_false_if_powermetrics_not_requested(self):
        with tempfile.TemporaryDirectory() as tmp:
            results = self._fake_results(Path(tmp))
            meta = fake_meta(powermetrics={"requested": False, "parsed": True, "note": "x"})
            summary = bench.build_summary(results, meta)
            self.assertFalse(summary["release_metrics_complete"])
            self.assertTrue(any("powermetrics not requested" in r for r in summary["release_metrics_reasons"]))

    def test_summary_warnings_visible(self):
        """Non-identical runs, unreliable fusion, unstable HF reference: VISIBLE
        warnings in summary.md, not only in JSON."""
        with tempfile.TemporaryDirectory() as tmp:
            results = self._fake_results(Path(tmp))
            hf_doc = results[("hf-mps-fp16", "fr_10")]
            hf_doc["texts_ids_identical_across_runs"] = False
            ane_doc = results[("ane-pal4-spec32", "fr_10")]
            ane_doc["hf_reference"] = dict(ane_doc["hf_reference"], stable=False)
            ane_doc["runs"] = [{"text": "x", "generated_ids": [1], "fusion_reliable": False}]
            ane_doc["warmup"] = {"text": "x", "generated_ids": [1], "fusion_reliable": True}
            ane_doc["quality_runs_excluded"] = 1
            ane_doc["quality_median"] = {
                "wer_truth": None,
                "wer_vs_hf": None,
                "n_runs_interpretable": 0,
                "n_runs_excluded": 1,
            }
            summary = bench.build_summary(results, fake_meta())
            warnings = summary["warnings"]
            self.assertTrue(any("non-identical runs" in w for w in warnings))
            self.assertTrue(any("unstable HF reference" in w for w in warnings))
            self.assertTrue(any("unreliable VAD fusion" in w for w in warnings))
            row = summary["results"]["ane-pal4-spec32"]["fr_10"]
            self.assertFalse(row["fusion_reliable"])
            self.assertFalse(row["hf_reference_stable"])
            self.assertFalse(summary["release_metrics_complete"])
            md = bench.render_summary_md(summary)
            self.assertIn("## Warnings", md)
            self.assertIn("⚠", md)
            self.assertIn("unstable HF ref.", md)  # Alerts column
            self.assertIn("unreliable fusion", md)
            self.assertIn("non-identical runs", md)

    def test_summary_memory_power_table(self):
        with tempfile.TemporaryDirectory() as tmp:
            results = self._fake_results(Path(tmp))
            ane_doc = results[("ane-pal4-spec32", "fr_10")]
            ane_doc["memory"] = {"max_rss_bytes": 2 * 1024 ** 3}
            ane_doc["powermetrics"] = {
                "raw_sha256": "ab" * 32,
                "raw_bytes": 100,
                "capture_valid": True,
                "parsed": False,
            }
            summary = bench.build_summary(results, fake_meta())
            md = bench.render_summary_md(summary)
            self.assertIn("## Memory / Power (by config and case)", md)
            self.assertIn("| Config | Case | Max RSS (GiB) | Powermetrics | Raw SHA256 |", md)
            self.assertIn("2.00", md)  # GiB
            self.assertIn("raw captured (100 bytes), parsed=False", md)
            self.assertIn("`abababababababab…`", md)
            self.assertIn("not captured", md)  # HF row without powermetrics


class SanitizeTest(unittest.TestCase):
    def test_sanitize_masks_home_and_non_finite(self):
        home = str(Path.home())
        payload = {
            "path": f"{home}/secret/project/file.json",
            "bad_float": float("nan"),
            "inf": float("inf"),
            "_private": "stripped",
            "nested": {"ok": 1.5},
        }
        sanitized = bench.sanitize_json(payload)
        self.assertNotIn(home, json.dumps(sanitized))
        self.assertIsNone(sanitized["bad_float"])
        self.assertIsNone(sanitized["inf"])
        self.assertNotIn("_private", sanitized)
        self.assertEqual(sanitized["nested"]["ok"], 1.5)
        # strictly serializable (allow_nan=False must not raise).
        json.dumps(sanitized, allow_nan=False)

    def test_atomic_write_json_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "sub" / "doc.json"
            bench.atomic_write_json(path, {"a": 1, "b": float("nan")})
            doc = json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual(doc, {"a": 1, "b": None})
            # no leftover .tmp file
            self.assertEqual([p.name for p in path.parent.iterdir()], ["doc.json"])


class SourceTreeTest(unittest.TestCase):
    def test_source_tree_sha256_deterministic(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "runtime").mkdir()
            (root / "runtime" / "a.py").write_text("print(1)\n", encoding="utf-8")
            (root / "pyproject.toml").write_text("[project]\n", encoding="utf-8")
            sha1, count1 = bench.source_tree_sha256(root)
            sha2, count2 = bench.source_tree_sha256(root)
            self.assertEqual(sha1, sha2)
            self.assertEqual(count1, 2)
            self.assertEqual(count2, 2)
            (root / "runtime" / "a.py").write_text("print(2)\n", encoding="utf-8")
            sha3, _ = bench.source_tree_sha256(root)
            self.assertNotEqual(sha1, sha3)

    def test_source_tree_includes_tests_and_streaming_algorithm(self):
        """The tests/ group is hashed; algorithm = sorted rel+NUL+bytes+NUL."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "runtime").mkdir()
            (root / "runtime" / "a.py").write_bytes(b"print(1)\n")
            (root / "tests").mkdir()
            (root / "tests" / "test_a.py").write_bytes(b"def test_x(): pass\n")
            (root / "pyproject.toml").write_bytes(b"[project]\n")
            sha, count = bench.source_tree_sha256(root)
            self.assertEqual(count, 3)
            expected = hashlib.sha256()
            for relative, content in (
                ("pyproject.toml", b"[project]\n"),
                ("runtime/a.py", b"print(1)\n"),
                ("tests/test_a.py", b"def test_x(): pass\n"),
            ):
                expected.update(relative.encode("utf-8"))
                expected.update(b"\0")
                expected.update(content)
                expected.update(b"\0")
            self.assertEqual(sha, expected.hexdigest())
            # Modifying a test file changes the digest: tests/ is included.
            (root / "tests" / "test_a.py").write_bytes(b"def test_y(): pass\n")
            sha2, _ = bench.source_tree_sha256(root)
            self.assertNotEqual(sha, sha2)

    def test_source_tree_includes_release_shell_wrapper(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            wrapper = root / "tools" / "run_release_benchmark.sh"
            wrapper.parent.mkdir(parents=True)
            wrapper.write_text("#!/bin/bash\necho v1\n", encoding="utf-8")
            sha1, count1 = bench.source_tree_sha256(root)
            self.assertEqual(count1, 1)
            wrapper.write_text("#!/bin/bash\necho v2\n", encoding="utf-8")
            sha2, count2 = bench.source_tree_sha256(root)
            self.assertEqual(count2, 1)
            self.assertNotEqual(sha1, sha2)


class FakeProc:
    """Fake process with poll/wait/send_signal for parent and children."""

    def __init__(self, pid=4242, wait_errors=(), returncode=None, poll_results=()):
        self.pid = pid
        self.wait_errors = list(wait_errors)
        self.returncode = returncode
        self.poll_results = list(poll_results)
        self.signals = []

    def poll(self):
        if self.poll_results:
            self.returncode = self.poll_results.pop(0)
        return self.returncode

    def wait(self, timeout=None):
        if self.wait_errors:
            raise self.wait_errors.pop(0)
        if self.returncode is None:
            self.returncode = 0
        return self.returncode

    def send_signal(self, sig):
        self.signals.append(sig)


def sudo_ok(argv, **kwargs):
    """Fake sudo_runner: timestamp always valid (never invokes real sudo)."""
    return SimpleNamespace(returncode=0, stdout="", stderr="")


class SudoSequence:
    """Fake sudo_runner with sequenced responses (e.g. 0 then 1 = expiry)."""

    def __init__(self, *returncodes):
        self.returncodes = list(returncodes)
        self.calls = 0

    def __call__(self, argv, **kwargs):
        self.calls += 1
        code = self.returncodes.pop(0) if self.returncodes else 0
        return SimpleNamespace(returncode=code, stdout="", stderr="")


class PowermetricsTest(unittest.TestCase):
    def test_start_preserves_tty_and_uses_dedicated_process_group(self):
        with tempfile.TemporaryDirectory() as tmp:
            log = Path(tmp) / "pm.raw"
            recorded = {}

            def fake_popen(argv, **kwargs):
                recorded["argv"] = argv
                recorded["kwargs"] = kwargs
                return FakeProc()

            _proc, handle = bench.start_powermetrics(log, popen=fake_popen)
            self.assertEqual(recorded["kwargs"].get("process_group"), 0)
            self.assertFalse(recorded["kwargs"].get("start_new_session", False))
            self.assertTrue(any("powermetrics" in arg for arg in recorded["argv"]))
            self.assertIn("gpu_power,ane_power,cpu_power", recorded["argv"])
            self.assertIn("--timing-path", recorded["argv"])
            handle.close()

    def test_stop_sigint_then_sigkill(self):
        with tempfile.TemporaryDirectory() as tmp:
            log = Path(tmp) / "pm.raw"
            handle = open(log, "wb")
            handle.write(b"raw!")
            handle.flush()
            proc = FakeProc(
                wait_errors=[subprocess.TimeoutExpired(cmd="pm", timeout=10)]
            )
            with patch("os.killpg") as killpg_mock:
                info = bench.stop_powermetrics(proc, handle, log)
            self.assertTrue(handle.closed)
            sigs = [call.args[1] for call in killpg_mock.call_args_list]
            self.assertEqual(sigs, [signal.SIGINT, signal.SIGKILL])
            self.assertFalse(info["parsed"])
            self.assertEqual(info["raw_sha256"], hashlib.sha256(b"raw!").hexdigest())
            self.assertEqual(info["raw_bytes"], 4)

    def test_stop_sigint_suffices(self):
        with tempfile.TemporaryDirectory() as tmp:
            log = Path(tmp) / "pm.raw"
            log.write_bytes(b"")
            handle = open(log, "wb")
            proc = FakeProc()
            with patch("os.killpg") as killpg_mock:
                info = bench.stop_powermetrics(proc, handle, log)
            sigs = [call.args[1] for call in killpg_mock.call_args_list]
            self.assertEqual(sigs, [signal.SIGINT])
            self.assertFalse(info["parsed"])

    def test_run_campaign_stops_powermetrics_on_error(self):
        """Even if subprocess.run raises, finally stops powermetrics (killpg)."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            args = make_args(root, extra=["--powermetrics"])
            procs = []

            def fake_popen(argv, **kwargs):
                proc = FakeProc()
                procs.append(proc)
                return proc

            def raising_runner(argv, stdout=None, stderr=None):
                raise RuntimeError("child boom")

            with (
                patch("os.killpg") as killpg_mock,
                redirect_stdout(io.StringIO()),
                redirect_stderr(io.StringIO()),
            ):
                code = bench.run_campaign(
                    args,
                    meta=fake_meta(powermetrics={"requested": True, "parsed": False, "note": "x"}),
                    runner=raising_runner,
                    popen=fake_popen,
                    sudo_runner=sudo_ok,
                    clock=lambda: 0.0,
                    pm_startup_grace=0,
                )
            self.assertEqual(code, 1)
            self.assertEqual(len(procs), 1)  # only one child attempted
            sigs = [call.args[1] for call in killpg_mock.call_args_list]
            self.assertIn(signal.SIGINT, sigs)

    def test_run_campaign_stops_powermetrics_on_json_error(self):
        """Invalid child JSON read -> powermetrics still stopped."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            args = make_args(root, extra=["--powermetrics"])
            procs = []

            def fake_popen(argv, **kwargs):
                proc = FakeProc()
                procs.append(proc)
                return proc

            def bad_json_runner(argv, stdout=None, stderr=None):
                output = Path(argv[argv.index("--output") + 1])
                output.parent.mkdir(parents=True, exist_ok=True)
                output.write_text("{invalid json", encoding="utf-8")
                return SimpleNamespace(returncode=0)

            with (
                patch("os.killpg") as killpg_mock,
                redirect_stdout(io.StringIO()),
                redirect_stderr(io.StringIO()),
            ):
                code = bench.run_campaign(
                    args,
                    meta=fake_meta(powermetrics={"requested": True, "parsed": False, "note": "x"}),
                    runner=bad_json_runner,
                    popen=fake_popen,
                    sudo_runner=sudo_ok,
                    clock=lambda: 0.0,
                    pm_startup_grace=0,
                )
            self.assertEqual(code, 1)
            self.assertEqual(len(procs), 1)
            sigs = [call.args[1] for call in killpg_mock.call_args_list]
            self.assertIn(signal.SIGINT, sigs)

    def test_sudo_expiry_before_second_child_aborts(self):
        """Child 1 OK then sudo expired before child 2: second child is NOT
        launched, child 1's powermetrics is stopped in finally, and the error
        asks to refresh 'sudo -v'."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            args = make_args(root, extra=["--powermetrics"])
            procs = []
            runner_calls = []

            def fake_popen(argv, **kwargs):
                proc = FakeProc()
                procs.append(proc)
                kwargs["stdout"].write(b"fake powermetrics\n")
                return proc

            def ok_runner(argv, stdout=None, stderr=None):
                runner_calls.append(list(argv))
                config = argv[argv.index("--config") + 1]
                case = argv[argv.index("--case") + 1]
                output = Path(argv[argv.index("--output") + 1])
                bench.atomic_write_json(output, {
                    "config": config,
                    "case": case,
                    "kind": "hf",
                    "wall_median_seconds": 1.0,
                })
                return SimpleNamespace(returncode=0)

            sudo = SudoSequence(0, 1)  # valid before child 1, expired before child 2
            stderr = io.StringIO()
            with (
                patch("os.killpg") as killpg_mock,
                redirect_stdout(io.StringIO()),
                redirect_stderr(stderr),
            ):
                code = bench.run_campaign(
                    args,
                    meta=fake_meta(powermetrics={"requested": True, "parsed": False, "note": "x"}),
                    runner=ok_runner,
                    popen=fake_popen,
                    sudo_runner=sudo,
                    clock=lambda: 0.0,
                    pm_startup_grace=0,
                )
            self.assertEqual(code, 2)
            self.assertIn("sudo -v", stderr.getvalue())
            self.assertIn("sudo timestamp expired", stderr.getvalue())
            # Second child was not launched (neither runner nor powermetrics).
            self.assertEqual(len(runner_calls), 1)
            self.assertEqual(len(procs), 1)
            self.assertEqual(sudo.calls, 2)
            # First child's powermetrics was properly stopped (finally).
            sigs = [call.args[1] for call in killpg_mock.call_args_list]
            self.assertIn(signal.SIGINT, sigs)
            first = json.loads(
                (root / "out" / "hf-mps-fp16" / "fr_10.json").read_text(encoding="utf-8")
            )
            self.assertIsNotNone(first["powermetrics"])
            self.assertIsNotNone(first["powermetrics"]["raw_sha256"])
            # No JSON for second child, no campaign summary.
            self.assertFalse((root / "out" / "hf-mps-fp16" / "fr_long_24.json").exists())
            self.assertFalse((root / "out" / "summary.json").exists())

    def test_start_powermetrics_failure_aborts_with_clear_message(self):
        """A failing powermetrics startup does not silently produce an empty raw file."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            args = make_args(root, extra=["--powermetrics"])
            runner_calls = []

            def failing_popen(argv, **kwargs):
                raise OSError("powermetrics not found")

            def ok_runner(argv, stdout=None, stderr=None):
                runner_calls.append(list(argv))
                return SimpleNamespace(returncode=0)

            stderr = io.StringIO()
            with redirect_stdout(io.StringIO()), redirect_stderr(stderr):
                code = bench.run_campaign(
                    args,
                    meta=fake_meta(powermetrics={"requested": True, "parsed": False, "note": "x"}),
                    runner=ok_runner,
                    popen=failing_popen,
                    sudo_runner=sudo_ok,
                    clock=lambda: 0.0,
                    pm_startup_grace=0,
                )
            self.assertEqual(code, 2)
            self.assertEqual(runner_calls, [])  # no child launched
            self.assertIn("powermetrics invalid before", stderr.getvalue())
            self.assertIn("NO child launched", stderr.getvalue())
            self.assertIn("sudo -v", stderr.getvalue())

    def test_main_probe_only_writes_report_without_preflight_or_model(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            info = {
                "capture_valid": True,
                "parsed": True,
                "alignment_valid": True,
                "raw_bytes": 12,
                "raw_sha256": "ab" * 32,
                "error": None,
                "log": str(root / "logs" / "powermetrics-probe.raw"),
                "timing_log": str(root / "logs" / "powermetrics-probe.powermetrics.timing.jsonl"),
            }
            with (
                patch.object(bench, "probe_powermetrics", return_value=info) as probe_mock,
                patch.object(
                    bench,
                    "read_swap_usage",
                    side_effect=AssertionError("preflight must not be executed"),
                ),
                redirect_stdout(io.StringIO()) as stdout,
            ):
                code = bench.main([
                    "--powermetrics-probe",
                    "--log-dir", str(root / "logs"),
                ])
            self.assertEqual(code, 0)
            probe_mock.assert_called_once()
            self.assertTrue((root / "logs" / "powermetrics-probe.json").exists())
            self.assertIn("parsed=true", stdout.getvalue())

    def test_stop_powermetrics_empty_raw_flagged(self):
        """An empty raw file is flagged as unusable, not as a valid SHA."""
        with tempfile.TemporaryDirectory() as tmp:
            log = Path(tmp) / "pm.raw"
            log.write_bytes(b"")
            handle = open(log, "wb")
            with patch("os.killpg"):
                info = bench.stop_powermetrics(FakeProc(), handle, log)
            self.assertFalse(info["parsed"])
            self.assertIsNone(info["raw_sha256"])
            self.assertEqual(info["raw_bytes"], 0)
            self.assertIn("empty", info["error"])
            self.assertFalse(info["capture_valid"])

    def test_sudo_error_raw_aborts_before_any_child(self):
        """The 29-byte sudo error message must never launch a long child."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            args = make_args(root, extra=["--powermetrics"])
            runner_calls = []

            def fake_popen(argv, **kwargs):
                kwargs["stdout"].write(b"sudo: a password is required\n")
                kwargs["stdout"].flush()
                return FakeProc(returncode=1)

            def forbidden_runner(argv, stdout=None, stderr=None):
                runner_calls.append(list(argv))
                return SimpleNamespace(returncode=0)

            stderr = io.StringIO()
            with (
                patch("os.killpg"),
                redirect_stdout(io.StringIO()),
                redirect_stderr(stderr),
            ):
                code = bench.run_campaign(
                    args,
                    meta=fake_meta(powermetrics={"requested": True, "parsed": False}),
                    runner=forbidden_runner,
                    popen=fake_popen,
                    sudo_runner=sudo_ok,
                    clock=lambda: 0.0,
                    pm_startup_grace=0,
                )
            self.assertEqual(code, 2)
            self.assertEqual(runner_calls, [])
            self.assertIn("sudo: a password is required", stderr.getvalue())
            self.assertIn("NO child launched", stderr.getvalue())
            self.assertFalse((root / "out" / "hf-mps-fp16" / "fr_10.json").exists())

    def test_powermetrics_death_during_child_terminates_child_group(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pm_log = root / "pm.raw"
            pm_log.write_bytes(b"sample powermetrics\n")
            pm_handle = open(pm_log, "ab")
            pm_proc = FakeProc(pid=4242, returncode=1)
            child = FakeProc(pid=5150)
            recorded = {}

            def fake_child_popen(argv, **kwargs):
                recorded["argv"] = argv
                recorded["kwargs"] = kwargs
                return child

            with patch("os.killpg") as killpg_mock:
                outcome = bench.run_child_monitored(
                    ["python", "child.py"],
                    root / "child.log",
                    pm_context=(pm_proc, pm_handle),
                    pm_log_path=pm_log,
                    popen=fake_child_popen,
                    clock=lambda: 0.0,
                    sleep=lambda _seconds: None,
                    poll_interval=0,
                )
            pm_handle.close()
            self.assertIn("exited prematurely", outcome["powermetrics_error"])
            self.assertEqual(recorded["kwargs"].get("process_group"), 0)
            self.assertFalse(recorded["kwargs"].get("start_new_session", False))
            killpg_mock.assert_any_call(child.pid, signal.SIGINT)

    def test_probe_accepts_nonempty_sample_without_parsing(self):
        with tempfile.TemporaryDirectory() as tmp:
            log = Path(tmp) / "probe.raw"
            recorded = {}

            def fake_runner(argv, **kwargs):
                recorded["argv"] = argv
                recorded["kwargs"] = kwargs
                return SimpleNamespace(returncode=0, stdout=b"CPU power: 1.2 W\n")

            info = bench.probe_powermetrics(log, runner=fake_runner)
            self.assertTrue(info["capture_valid"])
            self.assertFalse(info["parsed"])
            self.assertEqual(info["raw_bytes"], len(b"CPU power: 1.2 W\n"))
            self.assertEqual(log.read_bytes(), b"CPU power: 1.2 W\n")
            self.assertEqual(recorded["argv"][-2:], ["--sample-count", "1"])
            self.assertEqual(recorded["kwargs"]["stderr"], subprocess.STDOUT)
            self.assertNotIn("start_new_session", recorded["kwargs"])

    def test_probe_rejects_sudo_error_even_with_hashable_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            log = Path(tmp) / "probe.raw"

            def fake_runner(argv, **kwargs):
                return SimpleNamespace(
                    returncode=1,
                    stdout=b"sudo: a password is required\n",
                )

            info = bench.probe_powermetrics(log, runner=fake_runner)
            self.assertFalse(info["capture_valid"])
            self.assertFalse(info["parsed"])
            self.assertIsNotNone(info["raw_sha256"])
            self.assertIn("password is required", info["error"])


class ReleaseWrapperTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.path = bench.PROJECT_ROOT / "tools" / "run_release_benchmark.sh"
        cls.text = cls.path.read_text(encoding="utf-8")

    def test_bash_syntax_and_help(self):
        syntax = subprocess.run(
            ["bash", "-n", str(self.path)],
            capture_output=True,
            text=True,
            timeout=30,
        )
        self.assertEqual(syntax.returncode, 0, syntax.stderr)
        help_result = subprocess.run(
            ["bash", str(self.path), "--help"],
            capture_output=True,
            text=True,
            timeout=30,
        )
        self.assertEqual(help_result.returncode, 0, help_result.stderr)
        self.assertIn("--full", help_result.stdout)
        self.assertIn("--probe-only", help_result.stdout)

    def test_full_and_resume_modes_run_under_nounset_with_fake_python(self):
        """Reproduces macOS Bash 3.2 --full without model, sudo, or ANE."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fake_python = root / "fake-python"
            call_log = root / "calls.log"
            fake_python.write_text(
                """#!/bin/bash
set -u
if [[ "${1:-}" == "-B" && "${2:-}" == "-" ]]; then
  cat >/dev/null
  echo "fake Python"
  exit 0
fi
printf '%s\\n' "$*" >> "$FAKE_CALL_LOG"
""",
                encoding="utf-8",
            )
            fake_python.chmod(0o755)
            coreai = root / "coreai"
            (coreai / "python" / "src" / "coreai_models").mkdir(parents=True)
            validation = root / "validation"
            validation.mkdir()
            (validation / "manifest.json").write_text("{}\n", encoding="utf-8")
            mpsgraph = root / "mpsgraph"
            mpsgraph.mkdir()
            for mode in ("--full", "--resume"):
                with self.subTest(mode=mode):
                    call_log.write_text("", encoding="utf-8")
                    env = os.environ.copy()
                    env.update({
                        "VOXTRAL_PYTHON": str(fake_python),
                        "VOXTRAL_COREAI_MODELS_DIR": str(coreai),
                        "VOXTRAL_VALIDATION_DIR": str(validation),
                        "VOXTRAL_WORK_DIR": str(root),
                        "VOXTRAL_MPSGRAPH_ROOT": str(mpsgraph),
                        "FAKE_CALL_LOG": str(call_log),
                    })
                    result = subprocess.run(
                        ["bash", str(self.path), mode, "--preflight-only"],
                        capture_output=True,
                        text=True,
                        timeout=30,
                        env=env,
                    )
                    self.assertEqual(
                        result.returncode,
                        0,
                        msg=result.stdout + result.stderr,
                    )
                    self.assertNotIn("unbound variable", result.stderr)
                    calls = call_log.read_text(encoding="utf-8")
                    self.assertIn("--preflight-only", calls)
                    dry_run = next(
                        line for line in calls.splitlines() if "--dry-run" in line
                    )
                    if mode == "--full":
                        self.assertNotIn("--resume", dry_run)
                    else:
                        self.assertIn("--resume", dry_run)

    def test_wrapper_contains_single_command_workflow_and_sudo_keepalive(self):
        self.assertIn("MODE=resume", self.text)
        self.assertIn("run_bench()", self.text)
        self.assertNotIn("CAMPAIGN_ARGS", self.text)
        self.assertIn('"$PY" -B "$BENCH" --powermetrics-probe', self.text)
        self.assertIn("run_bench --powermetrics", self.text)
        self.assertIn("sudo -v", self.text)
        self.assertIn("while sudo -n true", self.text)

    def test_wrapper_has_no_absolute_home_and_never_cleans_all_mpsgraph(self):
        self.assertNotIn(str(Path.home()), self.text)
        self.assertNotIn("clean_ane_temps.sh --all", self.text)
        self.assertIn('[[ -n "$KEEPALIVE_PID" ]]', self.text)


class SysctlTest(unittest.TestCase):
    def test_read_sysctl_success(self):
        def fake_runner(argv, **kwargs):
            return SimpleNamespace(returncode=0, stdout="Apple M99\n", stderr="")

        result = bench.read_sysctl("machdep.cpu.brand_string", runner=fake_runner)
        self.assertEqual(result, {"value": "Apple M99", "error": None})

    def test_read_sysctl_error_explicit(self):
        def fake_runner(argv, **kwargs):
            return SimpleNamespace(returncode=1, stdout="", stderr="unknown")

        result = bench.read_sysctl("hw.memsize", runner=fake_runner)
        self.assertIsNone(result["value"])
        self.assertIn("code 1", result["error"])

        def raising(argv, **kwargs):
            raise OSError("no sysctl")

        result = bench.read_sysctl("hw.memsize", runner=raising)
        self.assertIsNone(result["value"])
        self.assertIn("OSError", result["error"])

    def test_campaign_metadata_identity_fields(self):
        with tempfile.TemporaryDirectory() as tmp:
            args = make_args(Path(tmp))

            def fake_sysctl(name):
                if name == "machdep.cpu.brand_string":
                    return {"value": "Apple M99", "error": None}
                return {"value": str(16 * 1024 ** 3), "error": None}

            meta = bench.campaign_metadata(
                args,
                swap={"used_bytes": 0, "raw": "x"},
                load=[0.1, 0.2, 0.3],
                cpu_idle={
                    "median_idle_percent": 95.0,
                    "samples_percent": [95.0, 95.0, 95.0],
                    "threshold_percent": 90.0,
                    "error": None,
                },
                active_processes={"processes": [], "error": None},
                derogations=(),
                sysctl_reader=fake_sysctl,
            )
            self.assertEqual(meta["coreai_models_commit"], bench.COREAI_MODELS_COMMIT)
            self.assertEqual(meta["coreai_models_commit"], "4854e6536ce29da9e4c6637b1b07d5c5d84294c0")
            self.assertEqual(meta["machine"]["cpu_brand"], "Apple M99")
            self.assertEqual(meta["machine"]["memsize_bytes"], 16 * 1024 ** 3)
            self.assertTrue(meta["preconditions_compliant"])
            self.assertNotIn("protocol_compliant", meta)
            self.assertIn("streaming", meta["source_tree_algorithm"])
            for package in ("coreai-torch", "coreai-opt", "coreai-models", "huggingface-hub"):
                self.assertIn(package, bench.PACKAGE_NAMES)


if __name__ == "__main__":
    unittest.main()
