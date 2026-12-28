"""Production models and manuscript interpretation."""

from __future__ import annotations

import html
import re
from dataclasses import dataclass, field
from pathlib import Path


@dataclass(frozen=True)
class Beat:
    direction: str
    words: str
    visual_type: str = "auto"
    source_offset: int | None = None


@dataclass
class ProductionPlan:
    title: str
    beats: list[Beat]
    source: str = ""


def interpret_manuscript(source: str) -> ProductionPlan:
    original_source = source
    source = source.lstrip("\ufeff")
    source_offset_base = len(original_source) - len(source)
    title_match = re.search(
        r"^\s*(?:#+\s*)?TITLE\s*:\s*(.+?)\s*$",
        source,
        re.IGNORECASE | re.MULTILINE,
    )
    title = title_match.group(1).strip() if title_match else "Untitled"
    if title_match:
        source_offset_base += title_match.end()
        source = source[title_match.end():]

    marker_pattern = re.compile(
        r"\[(?:SHOT|VISUAL)\s*:\s*(.*?)\]",
        re.IGNORECASE | re.DOTALL,
    )
    markers = list(marker_pattern.finditer(source))
    chunks = marker_pattern.split(source)
    beats: list[Beat] = []
    introduction = clean_words(chunks[0])
    if introduction:
        beats.append(Beat(title, introduction))
    for index, marker in enumerate(markers):
        direction, visual_type = parse_visual_directive(
            chunks[index * 2 + 1], title)
        words = clean_words(chunks[index * 2 + 2])
        if words:
            beats.append(Beat(
                direction,
                words,
                visual_type,
                source_offset=source_offset_base + marker.start(),
            ))
    return ProductionPlan(title=title, beats=beats, source=source)


def parse_visual_directive(value: str, fallback: str) -> tuple[str, str]:
    value = value.strip()
    directive = re.match(
        r"^type\s*=\s*(image|auto)\s*;\s*(.*)$",
        value,
        re.IGNORECASE | re.DOTALL,
    )
    if directive:
        visual_type = directive.group(1).casefold()
        direction = directive.group(2).strip()
        return direction or fallback, visual_type
    unknown = re.match(r"^type\s*=\s*([^;\s]+)\s*;", value, re.IGNORECASE)
    if unknown:
        if unknown.group(1).casefold() == "manim":
            raise ValueError(
                "Manim support has been removed. Use type=image or leave the "
                "shot untagged to use the selected visual provider."
            )
        raise ValueError(f"Unsupported shot visual type: {unknown.group(1)}.")
    return value or fallback, "auto"


def clean_words(text: str) -> str:
    lines = []
    for line in text.splitlines():
        if re.match(
            r"^(TITLE OPTION|THUMBNAIL|DESCRIPTION|TAGS?|CHAPTER|RUNTIME)\b",
            line.strip(),
            re.IGNORECASE,
        ):
            continue
        lines.append(line)
    text = "\n".join(lines)
    text = re.sub(r"\*\*(.*?)\*\*", r"\1", text)
    text = re.sub(r"[#*_`>]", "", text)
    text = re.sub(r"\(\s*[A-Z ]{3,}\s*\)", "", text)
    return re.sub(r"\n{2,}", "\n", text).strip()


def project_name(title: str) -> str:
    name = re.sub(r"[^a-zA-Z0-9]+", "-", title).strip("-")
    name = (name or "sceneweaver-production")[:70].rstrip("-")
    if name.upper().split(".", 1)[0] in {
        "CON", "PRN", "AUX", "NUL",
        *(f"COM{index}" for index in range(1, 10)),
        *(f"LPT{index}" for index in range(1, 10)),
    }:
        name = f"_{name}"
    return name


def write_overview(plan: ProductionPlan, destination: Path) -> Path:
    cards = []
    for number, beat in enumerate(plan.beats, 1):
        pause_count = len(re.findall(r"\[PAUSE\]", beat.words, re.I))
        speech = re.sub(r"\[PAUSE\]", " ", beat.words)
        word_count = len(re.findall(r"\b[\w'-]+\b", speech))
        cards.append(
            "<article>"
            f"<h2>{number:02d}. {html.escape(beat.direction)}</h2>"
            f"<p>{html.escape(beat.words).replace(chr(10), '<br>')}</p>"
            f"<small>{word_count} words · {pause_count} pauses</small>"
            "</article>"
        )
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        "<!doctype html><html><head><meta charset='utf-8'>"
        "<meta name='viewport' content='width=device-width'>"
        f"<title>{html.escape(plan.title)} · SceneWeaver</title>"
        "<style>body{background:#f4f1ea;color:#20231f;font:17px Georgia,serif;"
        "margin:0}main{max-width:820px;margin:auto;padding:32px 20px}"
        "article{border-left:4px solid #bc6c25;margin:20px 0;padding:10px 18px;"
        "background:#fff;border-radius:4px}h1,h2{font-family:system-ui,sans-serif}"
        "small{color:#657165}</style></head><body><main>"
        f"<h1>{html.escape(plan.title)}</h1>"
        f"<p>{len(plan.beats)} production beats</p>"
        + "".join(cards)
        + "</main></body></html>",
        encoding="utf-8",
    )
    return destination
