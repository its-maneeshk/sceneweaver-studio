"""Structured render progress events for the local studio."""

from __future__ import annotations

import json
import os
import time


def report_progress(
    stage: str,
    current: float = 0,
    total: float | None = None,
    *,
    phase: str = "progress",
    started_at: float | None = None,
    **details,
) -> None:
    event = {
        "stage": stage,
        "current": current,
        "total": total,
        "phase": phase,
    }
    if started_at is not None:
        event["elapsed_s"] = round(time.monotonic() - started_at, 2)
    if total is not None and total > 0:
        event["fraction"] = max(0.0, min(1.0, current / total))
    if phase == "complete":
        event["fraction"] = 1.0
    event.update(details)
    if os.environ.get("SCENEWEAVER_STUDIO_PROGRESS") == "1":
        print(
            "@@progress " + json.dumps(
                event, separators=(",", ":"), allow_nan=False),
            flush=True,
        )
        return
    labels = {
        "voicing": "Voicing",
        "converting": "Voice conversion",
        "whisper": "Whisper transcription",
        "mixing": "Audio mix",
        "footage": "Footage",
        "assembly": "Timeline assembly",
        "muxing": "Final mux",
    }
    label = labels.get(stage, stage)
    segment = details.get("segment", current if phase == "segment" else None)
    position = f" [{segment:g}/{total:g}]" if segment and total else ""
    timing = ""
    if "elapsed_s" in event:
        timing = f" · {event['elapsed_s']:.1f}s elapsed"
    if "segment_seconds" in details:
        timing += f" · {details['segment_seconds']:.1f}s segment"
    if "audio_seconds" in details and stage in {"voicing", "footage"}:
        timing += f" · {details['audio_seconds']:.2f}s audio"
    if phase == "started":
        message = f"[{label}] started"
    elif phase == "complete":
        message = f"[{label}] complete"
    elif phase == "segment-start":
        message = f"[{label}]{position} started"
    elif total and details.get("unit"):
        message = f"[{label}] {current:g}/{total:g}{details['unit']}"
    else:
        message = f"[{label}]{position}"
    print(message + timing, flush=True)
