"""Local microphone capture through FFmpeg AVFoundation (mono 16 kHz PCM16)."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re
import shutil
import subprocess
import threading

import numpy as np


@dataclass(frozen=True)
class AudioDevice:
    index: int
    name: str


def device_listing(ffmpeg: Path) -> str:
    result = subprocess.run(
        [str(ffmpeg), "-hide_banner", "-f", "avfoundation", "-list_devices", "true", "-i", ""],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        timeout=30,
        check=False,
    )
    return result.stdout


def parse_audio_devices(text: str) -> list[AudioDevice]:
    devices: list[AudioDevice] = []
    in_audio = False
    for line in text.splitlines():
        if "AVFoundation audio devices" in line:
            in_audio = True
            continue
        if "AVFoundation video devices" in line:
            in_audio = False
            continue
        if not in_audio:
            continue
        match = re.search(r"\[(\d+)\]\s+(.+?)\s*$", line)
        if match:
            devices.append(AudioDevice(int(match.group(1)), match.group(2)))
    return devices


def list_audio_devices(ffmpeg: Path) -> tuple[list[AudioDevice], str]:
    text = device_listing(ffmpeg)
    devices = parse_audio_devices(text)
    if not devices:
        raise RuntimeError(f"No AVFoundation audio device found:\n{text[-4000:]}")
    return devices, text


def select_device(devices: list[AudioDevice], selector: str | None) -> AudioDevice:
    if not devices:
        raise ValueError("No audio devices")
    if selector is None:
        return next((device for device in devices if device.name == "MacBook Pro Microphone"), devices[0])
    if selector.isdigit():
        index = int(selector)
        for device in devices:
            if device.index == index:
                return device
        raise ValueError(f"Audio device index {index} not found: {devices}")
    matches = [device for device in devices if device.name.casefold() == selector.casefold()]
    if not matches:
        matches = [device for device in devices if selector.casefold() in device.name.casefold()]
    if len(matches) != 1:
        raise ValueError(f"Audio device {selector!r} is missing or ambiguous: {devices}")
    return matches[0]


class MicrophoneCapture:
    def __init__(self, device: AudioDevice, ffmpeg: Path | None = None) -> None:
        self.device = device
        self.ffmpeg = ffmpeg or Path(shutil.which("ffmpeg") or "/opt/homebrew/bin/ffmpeg")
        self.process: subprocess.Popen | None = None
        self._stderr: list[str] = []
        self._stderr_thread: threading.Thread | None = None
        self._eof = False
        self._lock = threading.RLock()
        self._generation = 0

    @property
    def stderr_text(self) -> str:
        with self._lock:
            return "\n".join(self._stderr)

    def start(self) -> None:
        with self._lock:
            if self.process is not None:
                raise RuntimeError("Capture already started")
            self._generation += 1
            self._eof = False
            sink: list[str] = []
            self._stderr = sink
            process = subprocess.Popen(
                [
                    str(self.ffmpeg), "-nostdin", "-hide_banner", "-loglevel", "error",
                    "-f", "avfoundation", "-i", f":{self.device.index}",
                    "-ac", "1", "-ar", "16000", "-acodec", "pcm_s16le",
                    "-f", "s16le", "pipe:1",
                ],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                bufsize=0,
            )
            self.process = process
            thread = threading.Thread(
                target=self._collect_stderr, args=(process, sink), daemon=True
            )
            self._stderr_thread = thread
            try:
                thread.start()
            except Exception:
                process.kill()
                self.process = None
                self._stderr_thread = None
                raise

    def _collect_stderr(self, process: subprocess.Popen, sink: list[str]) -> None:
        assert process.stderr is not None
        for raw in iter(process.stderr.readline, b""):
            sink.append(raw.decode("utf-8", errors="replace").rstrip())
            if len(sink) > 100:
                del sink[:-100]

    def read(self, samples: int = 1280) -> np.ndarray:
        if samples <= 0:
            raise ValueError("samples must be positive")
        with self._lock:
            process = self.process
            generation = self._generation
            sink = self._stderr
            sink_text = "\n".join(sink)
            if process is None or process.stdout is None:
                raise RuntimeError("Capture is not started")
            if self._eof:
                raise RuntimeError(f"Microphone capture stopped: {sink_text}")
            stdout = process.stdout
        target = samples * 2
        data = bytearray()
        try:
            while len(data) < target:
                chunk = stdout.read(target - len(data))
                if not chunk:
                    with self._lock:
                        if generation == self._generation and self.process is process:
                            self._eof = True
                    break
                data.extend(chunk)
        except (OSError, ValueError) as error:
            with self._lock:
                if generation == self._generation and self.process is process:
                    self._eof = True
            raise RuntimeError(f"Microphone read failed: {sink_text}") from error
        with self._lock:
            if generation != self._generation or self.process is not process:
                raise RuntimeError("Capture was closed or restarted during read")
        if not data:
            raise RuntimeError(f"Microphone capture stopped: {sink_text}")
        usable = len(data) - (len(data) % 2)
        pcm = np.frombuffer(bytes(data[:usable]), dtype="<i2")
        return pcm.astype(np.float32) / 32768.0

    def close(self) -> None:
        with self._lock:
            process = self.process
            thread = self._stderr_thread
            if process is None and thread is None:
                return
            self._generation += 1
            self.process = None
            self._stderr_thread = None
            self._eof = True
            if process is not None and process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=5)
            if thread is not None:
                thread.join(timeout=2)
            if process is not None:
                if process.stdout:
                    process.stdout.close()
                if process.stderr:
                    process.stderr.close()
            if thread is not None:
                thread.join(timeout=1)
                if thread.is_alive():
                    raise RuntimeError("Microphone stderr thread did not stop")

    def __enter__(self) -> "MicrophoneCapture":
        self.start()
        return self

    def __exit__(self, exc_type, exc, traceback) -> None:
        self.close()
