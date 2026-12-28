"""SceneWeaver command-line entry point."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

from .core import interpret_manuscript, project_name, write_overview
from .film import (
    RENDER_QUALITY_PRESETS,
    SUPPORTED_FRAME_RATES,
    FilmBuilder,
    cleanup_intermediate_files,
    safe_video_name,
)
from .captions import SubtitleWriter
from .progress import report_progress
from .media import VisualProviderError
from .speech import (
    DEFAULT_KOKORO_VOICES,
    KOKORO_VOICES,
    Narrator,
    VoiceAssetDownloadError,
)
from .voice_conversion import RVCConverter


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="sceneweaver",
        description="Build a local video production from a text manuscript.",
    )
    parser.add_argument("manuscript")
    parser.add_argument("--output", "--outdir", default="productions")
    parser.add_argument("--cache", "--cache-dir", default=".sceneweaver-cache")
    parser.add_argument(
        "--no-cache",
        action="store_true",
        help="regenerate the voice track instead of reusing its cached WAV",
    )
    parser.add_argument("--voice")
    parser.add_argument(
        "--language", choices=("en", "hi", "ne"), default="en",
        help="narration language: English, Hindi, or Nepali with --voiceover",
    )
    parser.add_argument("--pace", "--speed", type=float, default=1.0)
    parser.add_argument("--vertical", "--shorts", action="store_true")
    parser.add_argument("--preview", action="store_true")
    parser.add_argument(
        "--quality",
        choices=tuple(RENDER_QUALITY_PRESETS),
        default="medium",
        help="render quality preset: preview, low, medium, or high",
    )
    parser.add_argument(
        "--fps", type=int, choices=SUPPORTED_FRAME_RATES, default=30,
        help="output frame rate",
    )
    parser.add_argument(
        "--threads", type=int, default=0,
        help="FFmpeg CPU workers; zero lets FFmpeg choose automatically",
    )
    parser.add_argument(
        "--narration-only", "--voiceover-only",
        action="store_true",
        help="create the Kokoro WAV for external voice conversion, then stop",
    )
    parser.add_argument("--no-captions", action="store_true")
    parser.add_argument("--burn-captions", action="store_true")
    parser.add_argument(
        "--caption-style", choices=("clean", "compact"), default="clean",
        help="caption layout preset for exported ASS and burned captions",
    )
    parser.add_argument(
        "--no-caption-highlight", action="store_true",
        help="disable active-word emphasis in the ASS subtitle track",
    )
    parser.add_argument("--music", type=Path)
    parser.add_argument("--music-volume", type=float, default=0.12)
    parser.add_argument(
        "--visuals-dir", type=Path,
        help="use ordered local images/videos for scenes before stock or generated visuals",
    )
    parser.add_argument("--voiceover", "--finish-audio", type=Path,
                        help="use an existing WAV (for example, converted in Applio)")
    parser.add_argument("--rvc-model", help="convert Kokoro narration with this rvc_models/*.pth")
    parser.add_argument("--rvc-pitch", type=int, default=0)
    parser.add_argument(
        "--rvc-index-rate",
        type=float,
        default=0.66,
        help="RVC index influence from 0 (mild) to 1 (strong); requires a matching .index file",
    )
    parser.add_argument(
        "--provider", "--media-provider",
        choices=(
            "auto", "pixabay", "pexels", "pollinations", "huggingface",
            "local", "none",
        ), default="auto")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument(
        "--whisper-model",
        "--whisper-size",
        choices=("tiny", "base", "small", "medium", "large-v3"),
        default=None,
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="backslashreplace")
    args = build_parser().parse_args(argv)
    voice = args.voice or DEFAULT_KOKORO_VOICES.get(args.language, "af_heart")
    if not 0.5 <= args.pace <= 2.0:
        raise SystemExit("--pace must be between 0.5 and 2.0.")
    if not 0 <= args.music_volume <= 1:
        raise SystemExit("--music-volume must be between 0 and 1.")
    if args.threads < 0:
        raise SystemExit("--threads must be zero (automatic) or a positive integer.")
    if args.no_captions and args.burn_captions:
        raise SystemExit("--burn-captions cannot be used with --no-captions.")
    if args.voiceover and args.rvc_model:
        raise SystemExit("--voiceover and --rvc-model cannot be combined.")
    if args.narration_only and (args.voiceover or args.rvc_model or args.preview):
        raise SystemExit(
            "--narration-only cannot be combined with --voiceover, --rvc-model, or --preview."
        )
    if not args.preview and not args.voiceover:
        if args.language == "ne":
            raise SystemExit(
                "Local Kokoro narration does not support Nepali. "
                "Provide a Nepali WAV with --voiceover."
            )
        if voice not in KOKORO_VOICES[args.language]:
            raise SystemExit(
                f"Voice '{voice}' is not available for language '{args.language}'."
            )
    if not -24 <= args.rvc_pitch <= 24:
        raise SystemExit("--rvc-pitch must be between -24 and 24.")
    if not 0 <= args.rvc_index_rate <= 1:
        raise SystemExit("--rvc-index-rate must be between 0 and 1.")
    source = Path(args.manuscript).resolve()
    try:
        plan = interpret_manuscript(source.read_text(encoding="utf-8"))
    except ValueError as error:
        raise SystemExit(str(error)) from None
    if not plan.beats:
        raise SystemExit("The manuscript contains no narration.")

    root = Path(__file__).resolve().parent.parent
    destination = Path(args.output).resolve() / project_name(plan.title)
    destination.mkdir(parents=True, exist_ok=True)
    overview = write_overview(plan, destination / "production-plan.html")
    print(f"Preview: {overview}")
    if args.preview:
        return 0
    cache = Path(args.cache).resolve()
    builder = FilmBuilder(root)
    generated_narration = None
    converted_narration = None
    if args.voiceover:
        narration = args.voiceover.expanduser().resolve()
        if not narration.is_file():
            raise SystemExit(f"Voiceover WAV does not exist: {narration}")
        scene_durations = None
    else:
        narration = destination / "narration.wav"
        generated_narration = narration
        print("[narration] Preparing voice track.", flush=True)
        try:
            _, scene_durations = Narrator(root).narrate_segments(
                [beat.words for beat in plan.beats],
                narration,
                voice,
                args.pace,
                cache=None if args.no_cache else cache,
                language=args.language,
            )
        except VoiceAssetDownloadError as error:
            raise SystemExit(str(error)) from None
    if args.rvc_model:
        conversion_started = time.monotonic()
        report_progress("converting", 0, 1, phase="started",
                        started_at=conversion_started)
        converted_narration = destination / "converted-narration.wav"
        narration = RVCConverter(root / "rvc_models").convert(
            narration,
            converted_narration,
            args.rvc_model,
            args.rvc_pitch,
            args.device,
            args.rvc_index_rate,
        )
        report_progress("converting", 1, 1, phase="complete",
                        started_at=conversion_started)
    if args.narration_only:
        print(f"Narration WAV: {narration}")
        return 0
    subtitle_path = None
    if not args.no_captions:
        print("[captions] Transcribing timed words with Whisper.", flush=True)
        subtitle_path = SubtitleWriter(args.whisper_model).create(
            narration,
            destination / "captions",
            device=args.device,
            language=args.language,
            vertical=args.vertical,
            caption_style=args.caption_style,
            highlight_active_word=not args.no_caption_highlight,
        )
        if subtitle_path is None:
            print(
                "[captions] Continuing without subtitles or burned captions.",
                flush=True,
            )
    if subtitle_path is None:
        stale_captions = (
            destination / "captions" / f"{narration.stem}.srt",
            destination / "captions" / f"{narration.stem}.ass",
            destination / f"{safe_video_name(plan.title)}.srt",
            destination / f"{safe_video_name(plan.title)}.ass",
        )
        for stale_caption in stale_captions:
            try:
                stale_caption.unlink(missing_ok=True)
            except OSError as error:
                print(
                    f"[captions] Could not remove stale {stale_caption.name}: "
                    f"{error}",
                    file=sys.stderr,
                )
    print("[render] Building the scene timeline and MP4.", flush=True)
    quality_settings = RENDER_QUALITY_PRESETS[args.quality]
    width, height = quality_settings["width"], quality_settings["height"]
    if args.vertical:
        width, height = height, width
    print(
        f"[render] Configuration: {args.quality.title()} · "
        f"{width}x{height} · {args.fps} fps · "
        f"{'automatic' if args.threads == 0 else args.threads} CPU workers.",
        flush=True,
    )
    try:
        film = builder.build(
            plan,
            destination,
            cache,
            voice=voice,
            pace=args.pace,
            vertical=args.vertical,
            provider=args.provider,
            voice_track=narration,
            scene_durations=scene_durations,
            visuals_dir=args.visuals_dir,
            music=args.music,
            music_volume=args.music_volume,
            subtitles=subtitle_path,
            burn_subtitles=args.burn_captions and subtitle_path is not None,
            caption_style=args.caption_style,
            quality=args.quality,
            fps=args.fps,
            threads=args.threads,
        )
    except VisualProviderError as error:
        raise SystemExit(str(error)) from None
    cleanup_intermediate_files([
        path for path in (generated_narration, converted_narration)
        if path is not None
    ])
    print(f"Production: {film}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
