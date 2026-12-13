"""Timed subtitle creation."""

from __future__ import annotations

import os
import re
import math
from pathlib import Path


class SubtitleWriter:
    def __init__(self, model_name: str | None = None):
        self.model_name = (
            model_name or os.environ.get("WHISPER_MODEL")
            or os.environ.get("WHISPER_SIZE", "base")
        )

    def create(self, voice_track: Path, destination: Path,
               device: str = "auto") -> Path:
        from faster_whisper import WhisperModel
        use_cuda = device == "cuda"
        if device == "auto":
            try:
                import torch
                use_cuda = torch.cuda.is_available()
            except ImportError:
                use_cuda = False
        model = WhisperModel(
            self.model_name,
            device="cuda" if use_cuda else "cpu",
            compute_type="float16" if use_cuda else "int8",
        )
        segments, _ = model.transcribe(str(voice_track), word_timestamps=True)
        lines = []
        timed_words = []
        for segment in segments:
            for word in getattr(segment, "words", None) or []:
                text = re.sub(r"\s+", " ", word.word).strip()
                if text and word.start is not None and word.end is not None:
                    start, end = float(word.start), float(word.end)
                    if math.isfinite(start) and math.isfinite(end) and end >= start:
                        timed_words.append((start, end, text))
        if not timed_words:
            raise RuntimeError("Whisper did not return any timed words for this audio.")
        for number, (start, end, text) in enumerate(timed_words, 1):
            lines.append(
                f"{number}\n{stamp(start)} --> {stamp(end)}\n{text}\n"
            )
        destination.parent.mkdir(parents=True, exist_ok=True)
        target = destination / f"{voice_track.stem}.srt"
        target.write_text("\n".join(lines), encoding="utf-8")
        write_karaoke_ass(timed_words, target.with_suffix(".ass"))
        return target


def write_karaoke_ass(
    words: list[tuple[float, float, str]], destination: Path,
) -> Path:
    groups = []
    current = []
    for word in words:
        current.append(word)
        if len(current) >= 7 or re.search(r"[.!?][\"')\]]?$", word[2]):
            groups.append(current)
            current = []
    if current:
        groups.append(current)

    events = []
    for group in groups:
        text = " ".join(
            "{\\k" + str(max(1, round((end - start) * 100))) + "}" +
            word.replace("\\", r"\\").replace("{", r"\{").replace("}", r"\}")
            for start, end, word in group
        )
        events.append(
            f"Dialogue: 0,{ass_stamp(group[0][0])},{ass_stamp(group[-1][1])},"
            f"Default,,0,0,0,,{text}"
        )
    document = (
        "[Script Info]\n"
        "Title: SceneWeaver timed captions\n"
        "ScriptType: v4.00+\n"
        "WrapStyle: 2\n"
        "ScaledBorderAndShadow: yes\n"
        "YCbCr Matrix: TV.709\n\n"
        "[V4+ Styles]\n"
        "Format: Name,Fontname,Fontsize,PrimaryColour,SecondaryColour,"
        "OutlineColour,BackColour,Bold,Italic,Underline,StrikeOut,ScaleX,"
        "ScaleY,Spacing,Angle,BorderStyle,Outline,Shadow,Alignment,"
        "MarginL,MarginR,MarginV,Encoding\n"
        "Style: Default,Arial,54,&H00FFFFFF,&H0000D7FF,&H00101010,"
        "&H80000000,-1,0,0,0,100,100,0,0,1,3,1,2,70,70,90,1\n\n"
        "[Events]\n"
        "Format: Layer,Start,End,Style,Name,MarginL,MarginR,MarginV,Effect,Text\n"
        + "\n".join(events) + ("\n" if events else "")
    )
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(document, encoding="utf-8")
    return destination


def ass_stamp(seconds: float) -> str:
    centiseconds = max(0, round(seconds * 100))
    hours, centiseconds = divmod(centiseconds, 360000)
    minutes, centiseconds = divmod(centiseconds, 6000)
    whole, centiseconds = divmod(centiseconds, 100)
    return f"{hours}:{minutes:02d}:{whole:02d}.{centiseconds:02d}"


def stamp(seconds: float) -> str:
    ms = max(0, round(seconds * 1000))
    h, ms = divmod(ms, 3600000)
    m, ms = divmod(ms, 60000)
    s, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"
