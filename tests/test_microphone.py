#!/usr/bin/env python3
"""Host-only tests for AVFoundation device listing and selection."""
from __future__ import annotations
import io
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from runtime.microphone import (  # noqa: E402
    AudioDevice,
    MicrophoneCapture,
    parse_audio_devices,
    select_device,
)

LISTING = """
[AVFoundation indev @ 0x123] AVFoundation video devices:
[AVFoundation indev @ 0x123] [0] FaceTime HD Camera
[AVFoundation indev @ 0x123] AVFoundation audio devices:
[AVFoundation indev @ 0x123] [0] External Microphone
[AVFoundation indev @ 0x123] [1] MacBook Pro Microphone
"""


class MicrophoneTest(unittest.TestCase):
    def setUp(self):
        self.devices = parse_audio_devices(LISTING)

    def test_parse_audio_only(self):
        self.assertEqual([(d.index, d.name) for d in self.devices], [
            (0, "External Microphone"),
            (1, "MacBook Pro Microphone"),
        ])

    def test_default_prefers_internal_microphone(self):
        self.assertEqual(select_device(self.devices, None).index, 1)

    def test_select_by_current_index_or_name(self):
        self.assertEqual(select_device(self.devices, "1").name, "MacBook Pro Microphone")
        self.assertEqual(select_device(self.devices, "external").index, 0)
        self.assertEqual(select_device(self.devices, "MacBook Pro Microphone").index, 1)

    def test_missing_or_ambiguous_selection_is_explicit(self):
        with self.assertRaisesRegex(ValueError, "not found"):
            select_device(self.devices, "9")
        with self.assertRaisesRegex(ValueError, "missing or ambiguous"):
            select_device(self.devices, "Microphone")

    def test_stderr_collection_uses_explicit_process_and_sink(self):
        capture = MicrophoneCapture(AudioDevice(0, "mic"))
        process = SimpleNamespace(stderr=io.BytesIO(b"first\nsecond\n"))
        sink = []
        capture._collect_stderr(process, sink)
        self.assertEqual(sink, ["first", "second"])
        self.assertEqual(capture.stderr_text, "")

    def test_close_invalidates_process_generation(self):
        capture = MicrophoneCapture(AudioDevice(0, "mic"))
        capture.process = SimpleNamespace(poll=lambda: 0, stdout=None, stderr=None)
        capture._stderr_thread = SimpleNamespace(join=lambda timeout: None, is_alive=lambda: False)
        generation = capture._generation
        capture.close()
        self.assertEqual(capture._generation, generation + 1)
        self.assertIsNone(capture.process)
        self.assertIsNone(capture._stderr_thread)


if __name__ == "__main__":
    unittest.main()
