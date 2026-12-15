"""Timed subtitle creation."""

from __future__ import annotations

import os
import re
import math
import time
import wave
from pathlib import Path

from .progress import report_progress


CAPTION_PRESETS = {
    "clean": {
        "landscape_font_size": 62,
        "vertical_font_size": 76,
        "landscape_margin_x": 120,
        "vertical_margin_x": 88,
        "landscape_margin_v": 120,
        "vertical_margin_v": 260,
        "outline": 1.3,
        "shadow": 1.3,
        "words_per_line": 5,
        "max_words_per_chunk": 6,
        "landscape_chars_per_line": 52,
        "vertical_chars_per_line": 25,
    },
    "compact": {
        "landscape_font_size": 58,
        "vertical_font_size": 68,
        "landscape_margin_x": 150,
        "vertical_margin_x": 105,
        "landscape_margin_v": 150,
        "vertical_margin_v": 300,
        "outline": 1.0,
        "shadow": 1.0,
        "words_per_line": 6,
        "max_words_per_chunk": 6,
        "landscape_chars_per_line": 56,
        "vertical_chars_per_line": 26,
    },
}
ASS_BASE_TEXT_COLOR = "&H00F8F5EE&"
ASS_ACTIVE_WORD_COLOR = "&H0000D4FF&"
ASS_OUTLINE_COLOR = "&H990B1017"
ASS_SHADOW_COLOR = "&H7D111820"
HINDI_TRANSCRIPTION_PROMPT = (
    "Transcribe in Hindi. Write Hindi words in Devanagari script. "
    "Keep English names and acronyms in Latin script."
)


def caption_style_values(vertical: bool, preset: str = "clean") -> dict:
    try:
        values = CAPTION_PRESETS[preset]
    except KeyError as error:
        raise ValueError("Choose the clean or compact caption preset.") from error
    orientation = "vertical" if vertical else "landscape"
    return {
        "play_res": (1080, 1920) if vertical else (1920, 1080),
        "font_size": values[f"{orientation}_font_size"],
        "margin_x": values[f"{orientation}_margin_x"],
        "margin_v": values[f"{orientation}_margin_v"],
        "outline": values["outline"],
        "shadow": values["shadow"],
        "outline_color": ASS_OUTLINE_COLOR,
        "shadow_color": ASS_SHADOW_COLOR,
        "words_per_line": values["words_per_line"],
        "max_words_per_chunk": values["max_words_per_chunk"],
        "chars_per_line": values[f"{orientation}_chars_per_line"],
    }


class SubtitleWriter:
    def __init__(self, model_name: str | None = None):
        self.model_name = (
            model_name or os.environ.get("WHISPER_MODEL")
            or os.environ.get("WHISPER_SIZE", "base")
        )

    def create(
        self,
        voice_track: Path,
        destination: Path,
        device: str = "auto",
        language: str | None = None,
        vertical: bool = False,
        caption_style: str = "clean",
        highlight_active_word: bool = True,
    ) -> Path | None:
        stage_started = time.monotonic()
        try:
            with wave.open(str(voice_track), "rb") as audio:
                audio_duration = audio.getnframes() / audio.getframerate()
        except (OSError, wave.Error):
            audio_duration = None
        report_progress(
            "whisper", 0, audio_duration or None, phase="started",
            started_at=stage_started,
        )
        try:
            from faster_whisper import WhisperModel
        except ImportError as error:
            return self._disable_captions(
                "faster-whisper is not installed",
                stage_started,
                error,
            )
        use_cuda = device == "cuda"
        if device == "auto":
            try:
                import torch
                use_cuda = torch.cuda.is_available()
            except ImportError:
                use_cuda = False
            except Exception as error:
                print(
                    f"[captions] CUDA device check failed ({error}); "
                    "using CPU Whisper.",
                    file=os.sys.stderr,
                )
                use_cuda = False
        transcribe_options = {"word_timestamps": True}
        if language is not None:
            transcribe_options["language"] = language
        if language == "hi":
            transcribe_options["initial_prompt"] = HINDI_TRANSCRIPTION_PROMPT

        def transcribe_words(model_device: str):
            model = WhisperModel(
                self.model_name,
                device=model_device,
                compute_type="float16" if model_device == "cuda" else "int8",
            )
            segments, _ = model.transcribe(
                str(voice_track), **transcribe_options)
            words = []
            count = 0
            last_progress_at = stage_started
            for segment in segments:
                count += 1
                for word in getattr(segment, "words", None) or []:
                    text = re.sub(r"\s+", " ", word.word).strip()
                    if text and word.start is not None and word.end is not None:
                        start, end = float(word.start), float(word.end)
                        if math.isfinite(start) and math.isfinite(end) and end >= start:
                            words.append((start, end, text))
                segment_end = getattr(segment, "end", None)
                if segment_end is not None and audio_duration:
                    current = min(audio_duration, max(0.0, float(segment_end)))
                    total = audio_duration
                else:
                    current = count
                    total = None
                report_progress(
                    "whisper", current, total, phase="segment",
                    started_at=stage_started, segments=count, unit="s",
                    segment_seconds=round(
                        time.monotonic() - last_progress_at, 2),
                )
                last_progress_at = time.monotonic()
            return words

        try:
            timed_words = transcribe_words("cuda" if use_cuda else "cpu")
        except Exception as error:
            if use_cuda:
                print(
                    f"[captions] CUDA Whisper unavailable ({error}); "
                    "retrying on CPU.",
                    file=os.sys.stderr,
                )
                try:
                    timed_words = transcribe_words("cpu")
                except Exception as cpu_error:
                    return self._disable_captions(
                        "CPU Whisper transcription also failed",
                        stage_started,
                        cpu_error,
                    )
            else:
                return self._disable_captions(
                    "CPU Whisper transcription failed",
                    stage_started,
                    error,
                )
        if not timed_words:
            return self._disable_captions(
                "Whisper did not return any timed words for this audio",
                stage_started,
                RuntimeError("No word timestamps"),
            )
        timed_words = _clean_timed_words(timed_words)
        if not timed_words:
            return self._disable_captions(
                "Whisper returned only manuscript markup, not spoken words",
                stage_started,
                RuntimeError("No usable timed words"),
            )
        groups = _caption_groups(timed_words, vertical, caption_style)
        lines = []
        for number, group in enumerate(groups, 1):
            start, end = group[0][0], group[-1][1]
            text = "\n".join(_caption_lines(group, vertical, caption_style))
            lines.append(
                f"{number}\n{stamp(start)} --> {stamp(end)}\n{text}\n"
            )
        destination.mkdir(parents=True, exist_ok=True)
        target = destination / f"{voice_track.stem}.srt"
        target.write_text("\n".join(lines), encoding="utf-8")
        write_karaoke_ass(
            timed_words,
            target.with_suffix(".ass"),
            vertical=vertical,
            caption_style=caption_style,
            highlight_active_word=highlight_active_word,
        )
        report_progress(
            "whisper", 1, 1, phase="complete", started_at=stage_started,
            words=len(timed_words), audio_seconds=audio_duration,
        )
        return target

    def _disable_captions(
        self,
        reason: str,
        started_at: float,
        error: Exception,
    ) -> None:
        message = f"{reason}: {error}"
        print(f"[captions] Warning: {message}. Captions disabled.", file=os.sys.stderr)
        report_progress(
            "whisper", 1, 1, phase="disabled", started_at=started_at,
            warning=message,
        )
        return None


def _clean_timed_words(
    words: list[tuple[float, float, str]],
) -> list[tuple[float, float, str]]:
    cleaned = []
    inside_shot = False
    for start, end, raw_text in words:
        text = re.sub(r"\s+", " ", raw_text).strip()
        if inside_shot:
            closing = text.find("]")
            if closing < 0:
                continue
            text = text[closing + 1:]
            inside_shot = False
        text = re.sub(r"\[PAUSE\]", " ", text, flags=re.IGNORECASE)
        while True:
            opening = re.search(r"\[(?:SHOT|VISUAL)\s*:", text, re.IGNORECASE)
            if not opening:
                break
            closing = text.find("]", opening.end())
            if closing < 0:
                text = text[:opening.start()]
                inside_shot = True
                break
            text = text[:opening.start()] + " " + text[closing + 1:]
        text = re.sub(r"\s+", " ", text).strip()
        if text:
            cleaned.append((start, end, text))
    return cleaned


def _caption_lines(
    words: list[tuple[float, float, str]],
    vertical: bool,
    caption_style: str,
) -> list[str]:
    return [
        " ".join(word[2] for word in line)
        for line in _caption_word_lines(words, vertical, caption_style)
    ]


def _caption_word_lines(
    words: list[tuple[float, float, str]],
    vertical: bool,
    caption_style: str,
) -> list[list[tuple[float, float, str]]]:
    style = caption_style_values(vertical, caption_style)
    lines = []
    current = []
    for word in words:
        candidate = " ".join([item[2] for item in current + [word]])
        if current and (
            len(current) >= style["words_per_line"] or
            len(candidate) > style["chars_per_line"]
        ):
            lines.append(current)
            current = [word]
        else:
            current.append(word)
    if current:
        lines.append(current)
    return lines


def _caption_groups(
    words: list[tuple[float, float, str]],
    vertical: bool,
    caption_style: str,
) -> list[list[tuple[float, float, str]]]:
    style = caption_style_values(vertical, caption_style)
    max_words = style["max_words_per_chunk"]
    groups = []
    current = []
    for word in words:
        sentence_ended = bool(
            current and re.search(r"[.!?][\"')\]]?$", current[-1][2])
        )
        pause = bool(current and word[0] - current[-1][1] >= 0.65)
        candidate = current + [word]
        if current and (
            sentence_ended or pause or len(candidate) > max_words or
            len(_caption_lines(candidate, vertical, caption_style)) > 2
        ):
            groups.append(current)
            current = []
        current.append(word)
    if current:
        groups.append(current)
    return groups


def write_karaoke_ass(
    words: list[tuple[float, float, str]],
    destination: Path,
    vertical: bool = False,
    caption_style: str = "clean",
    highlight_active_word: bool = True,
) -> Path:
    timed_words = _clean_timed_words(words)
    groups = _caption_groups(timed_words, vertical, caption_style)
    style = caption_style_values(vertical, caption_style)
    width, height = style["play_res"]
    events = []
    for group in groups:
        lines = _caption_word_lines(group, vertical, caption_style)
        line_words = [
            [_escape_ass_text(word[2]) for word in line]
            for line in lines
        ]
        if not highlight_active_word:
            text = r"\N".join(" ".join(line) for line in line_words)
            events.append(
                f"Dialogue: 0,{ass_stamp(group[0][0])},"
                f"{ass_stamp(group[-1][1])},Default,,0,0,0,,{text}"
            )
            continue
        for active_word, word in enumerate(group):
            word_text = _escape_ass_text(word[2])
            active_text = (
                "{\\c" + ASS_ACTIVE_WORD_COLOR + "\\b1}" + word_text +
                "{\\c" + ASS_BASE_TEXT_COLOR + "\\b0}"
            )
            text_parts = []
            position = 0
            for rendered_words in line_words:
                words_in_line = []
                for rendered_word in rendered_words:
                    words_in_line.append(
                        active_text if position == active_word else rendered_word
                    )
                    position += 1
                text_parts.append(" ".join(words_in_line))
            text = r"\N".join(text_parts)
            start = word[0]
            end = (
                group[active_word + 1][0]
                if active_word + 1 < len(group)
                else word[1]
            )
            if end <= start:
                end = max(word[1], start + 0.01)
            events.append(
                f"Dialogue: 0,{ass_stamp(start)},{ass_stamp(end)},"
                f"Default,,0,0,0,,{text}"
            )
    document = (
        "[Script Info]\n"
        "Title: SceneWeaver timed captions\n"
        "ScriptType: v4.00+\n"
        "WrapStyle: 0\n"
        "ScaledBorderAndShadow: yes\n"
        f"PlayResX: {width}\n"
        f"PlayResY: {height}\n"
        "YCbCr Matrix: TV.709\n\n"
        "[V4+ Styles]\n"
        "Format: Name,Fontname,Fontsize,PrimaryColour,SecondaryColour,"
        "OutlineColour,BackColour,Bold,Italic,Underline,StrikeOut,ScaleX,"
        "ScaleY,Spacing,Angle,BorderStyle,Outline,Shadow,Alignment,"
        "MarginL,MarginR,MarginV,Encoding\n"
        f"Style: Default,Arial,{style['font_size']},"
        f"{ASS_BASE_TEXT_COLOR},{ASS_BASE_TEXT_COLOR},"
        f"{ASS_OUTLINE_COLOR},{ASS_SHADOW_COLOR},0,0,0,0,100,100,0,0,1,"
        f"{style['outline']},{style['shadow']},2,"
        f"{style['margin_x']},{style['margin_x']},"
        f"{style['margin_v']},1\n\n"
        "[Events]\n"
        "Format: Layer,Start,End,Style,Name,MarginL,MarginR,MarginV,Effect,Text\n"
        + "\n".join(events) + ("\n" if events else "")
    )
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(document, encoding="utf-8")
    return destination


def _escape_ass_text(text: str) -> str:
    return text.replace("\\", r"\\").replace("{", r"\{").replace("}", r"\}")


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
