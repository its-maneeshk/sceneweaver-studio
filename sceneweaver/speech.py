"""Narration synthesis for SceneWeaver."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import sys
import time
import urllib.error
import urllib.request
import wave
from pathlib import Path
from typing import Sequence

import numpy as np

from .progress import report_progress


KOKORO_LANG_CODES = {"en": "en-us", "hi": "hi"}
KOKORO_VOICES = {
    "en": frozenset({
        "af_heart", "af_bella", "af_nicole", "af_sarah",
        "am_adam", "am_michael", "am_fenrir", "bf_emma", "bm_george",
    }),
    "hi": frozenset({"hf_alpha", "hf_beta", "hm_omega", "hm_psi"}),
}
DEFAULT_KOKORO_VOICES = {"en": "af_heart", "hi": "hf_alpha"}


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
                pace: float, cache: Path | None = None,
                language: str = "en") -> float:
        duration, _ = self.narrate_segments(
            [text], target, voice, pace, cache=cache, language=language)
        return duration

    def narrate_segments(
        self,
        segments: Sequence[str],
        target: Path,
        voice: str,
        pace: float,
        cache: Path | None = None,
        language: str = "en",
    ) -> tuple[float, list[float]]:
        if not 0.5 <= pace <= 2.0:
            raise ValueError("Narration pace must be between 0.5 and 2.0.")
        if not segments or not any(segment.strip() for segment in segments):
            raise ValueError("Cannot synthesize an empty narration.")
        lang_code = KOKORO_LANG_CODES.get(language)
        if lang_code is None:
            raise ValueError(
                "Local Kokoro narration supports English and Hindi. "
                "For Nepali, provide a narration WAV."
            )
        if voice not in KOKORO_VOICES[language]:
            raise ValueError(f"Voice '{voice}' is not available for {language}.")
        text = "\n".join(segments)
        stage_started = time.monotonic()
        cache_version = "v4-hindi-phrases" if language == "hi" else "v3"
        fingerprint = hashlib.sha256(
            f"scene-segments-{cache_version}\0{text}\0{voice}\0{pace}\0{language}".encode("utf-8")
        ).hexdigest()
        cached = cache / "voice" / f"{fingerprint}.wav" if cache else None
        if cached and cached.is_file():
            print("[narration] Reusing cached voice track.", flush=True)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(cached, target)
            with wave.open(str(target), "rb") as audio:
                duration = audio.getnframes() / audio.getframerate()
            segment_durations = self._cached_segment_durations(
                cached, segments, duration)
            for index, segment_duration in enumerate(segment_durations, 1):
                report_progress(
                    "voicing", index, len(segments), phase="segment",
                    started_at=stage_started, segment_seconds=0.0,
                    audio_seconds=round(segment_duration, 3), cached=True,
                )
            report_progress(
                "voicing", len(segments), len(segments), phase="complete",
                started_at=stage_started, audio_seconds=round(duration, 3),
                cached=True,
            )
            return duration, segment_durations

        print("[narration] Loading local speech model…", flush=True)
        report_progress(
            "voicing", 0, len(segments), phase="started", started_at=stage_started)
        engine = self.load()
        has_timings = getattr(engine, "has_timings", False)
        continuous_synthesis = has_timings is True and language != "hi"
        if has_timings is False and language != "hi":
            print(
                "[narration] This Kokoro export lacks timing data; using "
                "standard phrase synthesis. Refresh model assets for "
                "continuous synthesis.",
                flush=True,
            )
        frames = []
        sample_rate = 24000
        segment_durations = []
        last_content_segment = max(
            (index for index, segment in enumerate(segments) if segment.strip()),
            default=-1,
        )
        for index, segment in enumerate(segments, 1):
            segment_started = time.monotonic()
            report_progress(
                "voicing", index, len(segments), phase="segment-start",
                started_at=stage_started, segment=index,
            )
            segment_frames = []
            passages = re.split(r"\[PAUSE\]", segment, flags=re.I)
            for passage_index, passage in enumerate(passages):
                sentences = (
                    re.split(r"(?<=[.!?।॥])\s+", passage.strip())
                    if language == "hi"
                    else [passage.strip()]
                )
                for sentence in sentences:
                    if not sentence:
                        continue
                    samples, sample_rate = engine.create(
                        sentence,
                        voice=voice,
                        speed=pace,
                        lang=lang_code,
                        continuous=continuous_synthesis,
                    )
                    segment_frames.append(np.asarray(samples, dtype=np.float32))
                is_pause = passage_index < len(passages) - 1
                is_final_passage = (
                    index - 1 == last_content_segment
                    and passage_index == len(passages) - 1
                )
                if passage.strip() and (is_pause or is_final_passage):
                    segment_frames.append(
                        np.zeros(int(sample_rate * 0.42), dtype=np.float32))
            segment_duration = sum(len(frame) for frame in segment_frames) / sample_rate
            segment_durations.append(segment_duration)
            frames.extend(segment_frames)
            report_progress(
                "voicing", index, len(segments), phase="segment",
                started_at=stage_started,
                segment_seconds=round(time.monotonic() - segment_started, 2),
                audio_seconds=round(segment_duration, 3),
            )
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
            self._write_segment_durations(cached, segment_durations)
        duration = len(pcm) / float(sample_rate)
        report_progress(
            "voicing", len(segments), len(segments), phase="complete",
            started_at=stage_started, audio_seconds=round(duration, 3),
        )
        return duration, segment_durations

    @staticmethod
    def _cached_segment_durations(
        cached: Path, segments: Sequence[str], duration: float,
    ) -> list[float]:
        metadata = cached.with_suffix(".json")
        try:
            values = json.loads(metadata.read_text(encoding="utf-8"))
            durations = values["segment_durations"]
            if (isinstance(durations, list) and len(durations) == len(segments)
                    and all(isinstance(value, (int, float)) and value >= 0
                            for value in durations)
                    and abs(sum(durations) - duration) < 0.05):
                return [float(value) for value in durations]
        except (OSError, ValueError, KeyError, TypeError):
            pass
        weights = [
            max(1, len(re.findall(r"\b[\w'-]+\b", re.sub(
                r"\[PAUSE\]", " ", segment, flags=re.I))))
            for segment in segments
        ]
        total = sum(weights)
        return [duration * weight / total for weight in weights]

    @staticmethod
    def _write_segment_durations(cached: Path, durations: list[float]) -> None:
        metadata = cached.with_suffix(".json")
        temporary = metadata.with_suffix(".json.part")
        temporary.write_text(json.dumps({
            "segment_durations": durations,
        }), encoding="utf-8")
        temporary.replace(metadata)


def ensure_voice_assets(project_root: Path) -> None:
    base = (
        "https://github.com/thewh1teagle/kokoro-onnx/releases/download/"
        "model-files-v1.1/"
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
