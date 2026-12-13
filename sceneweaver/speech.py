"""Narration synthesis for SceneWeaver."""

from __future__ import annotations

import hashlib
import os
import re
import shutil
import sys
import urllib.error
import urllib.request
import wave
from pathlib import Path

import numpy as np


class VoiceAssetDownloadError(RuntimeError):
    """Raised when a required local speech model cannot be downloaded."""


class Narrator:
    def __init__(self, project_root: Path):
        self.project_root = project_root
        self.model_dir = Path(
            os.environ.get("SCENEWEAVER_MODEL_DIR",
                           os.environ.get("MODEL_DIR", str(project_root)))
        ).expanduser().resolve()
        self._engine = None

    def load(self):
        if self._engine is None:
            from kokoro_onnx import Kokoro

            model = self.model_dir / "kokoro-v1.0.onnx"
            voices = self.model_dir / "voices-v1.0.bin"
            ensure_voice_assets(self.model_dir)
            self._engine = Kokoro(str(model), str(voices))
        return self._engine

    def narrate(self, text: str, target: Path, voice: str,
                pace: float, cache: Path | None = None) -> float:
        if not 0.5 <= pace <= 2.0:
            raise ValueError("Narration pace must be between 0.5 and 2.0.")
        fingerprint = hashlib.sha256(
            f"{text}\0{voice}\0{pace}".encode("utf-8")
        ).hexdigest()
        cached = cache / "voice" / f"{fingerprint}.wav" if cache else None
        if cached and cached.is_file():
            print("[narration] Reusing cached voice track.", flush=True)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(cached, target)
            with wave.open(str(target), "rb") as audio:
                return audio.getnframes() / audio.getframerate()

        print("[narration] Loading local speech model…", flush=True)
        engine = self.load()
        frames = []
        sample_rate = 24000
        for passage in re.split(r"\[PAUSE\]", text, flags=re.I):
            for sentence in re.split(r"(?<=[.!?])\s+", passage.strip()):
                if sentence:
                    samples, sample_rate = engine.create(
                        sentence, voice=voice, speed=pace, lang="en-us"
                    )
                    frames.append(np.asarray(samples, dtype=np.float32))
            if passage.strip():
                frames.append(np.zeros(int(sample_rate * 0.42), dtype=np.float32))
        if not frames:
            raise ValueError("Cannot synthesize an empty narration.")
        samples = np.concatenate(frames)
        pcm = (np.clip(samples, -1, 1) * 32767).astype(np.int16)
        target.parent.mkdir(parents=True, exist_ok=True)
        with wave.open(str(target), "wb") as output:
            output.setnchannels(1)
            output.setsampwidth(2)
            output.setframerate(sample_rate)
            output.writeframes(pcm.tobytes())
        if cached:
            cached.parent.mkdir(parents=True, exist_ok=True)
            temporary = cached.with_suffix(".part")
            shutil.copyfile(target, temporary)
            temporary.replace(cached)
        return len(pcm) / float(sample_rate)


def ensure_voice_assets(project_root: Path) -> None:
    base = (
        "https://github.com/thewh1teagle/kokoro-onnx/releases/download/"
        "model-files-v1.0/"
    )
    for filename in ("kokoro-v1.0.onnx", "voices-v1.0.bin"):
        destination = project_root / filename
        if destination.is_file() and destination.stat().st_size:
            continue
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = destination.with_suffix(destination.suffix + ".part")
        try:
            print(f"[models] Downloading {filename}…", flush=True)
            with urllib.request.urlopen(base + filename, timeout=90) as response, \
                    temporary.open("wb") as output:
                total = int(response.headers.get("Content-Length", "0"))
                copied = 0
                while True:
                    block = response.read(1024 * 1024)
                    if not block:
                        break
                    output.write(block)
                    copied += len(block)
                    if total:
                        percent = copied * 100 // total
                        sys.stdout.write(f"\r[models] {filename}: {percent}%")
                        sys.stdout.flush()
            if not temporary.stat().st_size:
                raise OSError(f"Model download was empty: {filename}")
            temporary.replace(destination)
            print(f"\r[models] {filename} ready.             ", flush=True)
        except urllib.error.URLError as error:
            temporary.unlink(missing_ok=True)
            raise VoiceAssetDownloadError(
                f"Could not download speech model '{filename}' from GitHub: "
                f"{error.reason}. Check your internet connection, DNS settings, "
                "or proxy access to github.com, then try generating again."
            ) from error
        except Exception:
            temporary.unlink(missing_ok=True)
            raise
