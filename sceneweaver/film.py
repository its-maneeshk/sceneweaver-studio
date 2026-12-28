"""Timeline assembly, audio finishing, and delivery encoding."""

from __future__ import annotations

import json
import math
import os
import re
import shutil
import subprocess
import sys
import time
import wave
from pathlib import Path
from typing import Sequence

from .captions import caption_style_values
from .core import ProductionPlan
from .media import VisualProviderError, search_stock_cue
from .progress import report_progress
from .speech import Narrator


IMAGE_EXTENSIONS = {".bmp", ".jpeg", ".jpg", ".png", ".tif", ".tiff", ".webp"}
VIDEO_EXTENSIONS = {".avi", ".m4v", ".mkv", ".mov", ".mp4", ".webm"}
LOCAL_VISUAL_EXTENSIONS = IMAGE_EXTENSIONS | VIDEO_EXTENSIONS
RENDER_QUALITY_PRESETS = {
    "preview": {
        "width": 854,
        "height": 480,
        "preset": "veryfast",
        "crf": 28,
    },
    "low": {
        "width": 1280,
        "height": 720,
        "preset": "fast",
        "crf": 24,
    },
    "medium": {
        "width": 1920,
        "height": 1080,
        "preset": "medium",
        "crf": 20,
    },
    "high": {
        "width": 3840,
        "height": 2160,
        "preset": "slow",
        "crf": 18,
    },
}
SUPPORTED_FRAME_RATES = (24, 30, 60)


def list_local_visuals(directory: Path | str | None) -> list[Path]:
    if directory is None or not str(directory).strip():
        return []
    root = Path(directory).expanduser().resolve()
    if not root.is_dir():
        raise ValueError(f"Local visuals folder does not exist: {root}")
    files = [
        path for path in root.iterdir()
        if path.is_file() and path.suffix.casefold() in LOCAL_VISUAL_EXTENSIONS
    ]
    files.sort(key=lambda path: [
        (1, int(part)) if part.isdigit() else (0, part.casefold())
        for part in re.split(r"(\d+)", path.name)
    ])
    if not files:
        raise ValueError(
            f"No supported images or videos were found in: {root}")
    return files


def assign_local_visuals(
    directory: Path | str | None,
    scene_count: int,
) -> list[Path | None]:
    if scene_count < 0:
        raise ValueError("Scene count cannot be negative.")
    files = list_local_visuals(directory)
    assignments: list[Path | None] = [None] * scene_count
    if not files:
        return assignments

    numbered = [
        (path, re.fullmatch(r"scene-(\d+)", path.stem, re.IGNORECASE))
        for path in files
    ]
    numbered_files = [(path, match) for path, match in numbered if match]
    if numbered_files:
        if len(numbered_files) != len(files):
            raise ValueError(
                "Do not mix numbered scene files with other local media. "
                "Name every file scene-<shot-number>.<extension>, or use "
                "unnumbered filenames for sequential assignment."
            )
        for path, match in numbered_files:
            scene_number = int(match.group(1))
            if scene_number < 1:
                raise ValueError(
                    f"Local visual {path.name} must use a scene number of 1 or higher."
                )
            if scene_number > scene_count:
                raise ValueError(
                    f"Local visual {path.name} targets shot {scene_number}, "
                    f"but the manuscript has only {scene_count} shots."
                )
            if assignments[scene_number - 1] is not None:
                raise ValueError(
                    f"More than one local visual targets shot {scene_number}."
                )
            assignments[scene_number - 1] = path
        return assignments

    for index, path in enumerate(files[:scene_count]):
        assignments[index] = path
    return assignments


def visual_duration(source: Path) -> float | None:
    if source.suffix.casefold() in IMAGE_EXTENSIONS:
        return None
    import av

    try:
        with av.open(str(source)) as container:
            if container.duration:
                duration = container.duration / av.time_base
                if duration > 0:
                    return float(duration)
            for stream in container.streams.video:
                if stream.duration and stream.time_base:
                    duration = float(stream.duration * stream.time_base)
                    if duration > 0:
                        return duration
    except av.error.FFmpegError as error:
        raise ValueError(f"Could not inspect local visual {source.name}: {error}") from error
    return None


def visual_fit_mode(source_duration: float | None, target_duration: float,
                    is_image: bool = False) -> str:
    if is_image:
        return "held"
    if source_duration is None:
        return "fit-to-voice"
    if source_duration < target_duration - 0.05:
        return "looped"
    if source_duration > target_duration + 0.05:
        return "trimmed"
    return "matched"


def stretch_filter(source_duration: float | None, target_duration: float,
                   fps: int = 30) -> str:
    """Build a smooth FFmpeg timing filter without tight short-clip repetition."""
    if source_duration is None or source_duration <= 0:
        return (
            f"fps={fps},"
            f"tpad=stop_mode=clone:stop_duration={target_duration:.4f},"
            f"trim=duration={target_duration:.4f},setpts=PTS-STARTPTS"
        )
    if source_duration < target_duration - 0.05:
        speed_down = max(1.05, target_duration / source_duration)
        return (
            f"setpts=PTS-STARTPTS,setpts=(PTS-STARTPTS)*{speed_down:.4f},"
            f"fps={fps},tpad=stop_mode=clone:stop_duration={target_duration:.4f},"
            f"trim=duration={target_duration:.4f},setpts=PTS-STARTPTS"
        )
    if source_duration > target_duration + 0.05:
        return f"fps={fps},trim=duration={target_duration:.4f},setpts=PTS-STARTPTS"
    return f"fps={fps}"


def scene_frame_counts(durations: Sequence[float], fps: int = 30) -> list[int]:
    counts = []
    elapsed = 0.0
    boundary = 0
    for duration in durations:
        elapsed += duration
        next_boundary = math.floor(elapsed * fps + 0.5)
        count = max(1, next_boundary - boundary)
        counts.append(count)
        boundary += count
    return counts


def safe_video_name(title: str) -> str:
    name = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "", title).strip().rstrip(".")
    return name[:120] or "SceneWeaver"


def cleanup_intermediate_files(paths: Sequence[Path]) -> None:
    for path in paths:
        try:
            path.unlink(missing_ok=True)
        except OSError as error:
            print(
                f"[cleanup] Could not remove intermediate file {path}: {error}",
                file=sys.stderr,
            )


class FilmBuilder:
    def __init__(self, project_root: Path, ffmpeg: str | None = None):
        self.project_root = project_root
        self.ffmpeg = ffmpeg or shutil.which("ffmpeg") or self._bundled_ffmpeg()

    @staticmethod
    def _bundled_ffmpeg() -> str:
        try:
            import imageio_ffmpeg
            return imageio_ffmpeg.get_ffmpeg_exe()
        except (ImportError, RuntimeError):
            return "ffmpeg"

    def build(
        self,
        plan: ProductionPlan,
        destination: Path,
        cache: Path,
        *,
        voice: str = "af_heart",
        pace: float = 1.0,
        vertical: bool = False,
        provider: str = "auto",
        voice_track: Path | None = None,
        scene_durations: Sequence[float] | None = None,
        visuals_dir: Path | None = None,
        music: Path | None = None,
        music_volume: float = 0.12,
        subtitles: Path | None = None,
        burn_subtitles: bool = False,
        caption_style: str = "clean",
        quality: str = "medium",
        fps: int = 30,
        threads: int = 0,
    ) -> Path:
        if not isinstance(quality, str) or quality not in RENDER_QUALITY_PRESETS:
            raise ValueError("Choose preview, low, medium, or high render quality.")
        if type(fps) is not int or fps not in SUPPORTED_FRAME_RATES:
            raise ValueError("Frame rate must be 24, 30, or 60 fps.")
        if type(threads) is not int or threads < 0:
            raise ValueError("CPU workers must be zero (automatic) or a positive integer.")
        quality_settings = RENDER_QUALITY_PRESETS[quality]
        width, height = quality_settings["width"], quality_settings["height"]
        if vertical:
            width, height = height, width
        visuals = assign_local_visuals(visuals_dir, len(plan.beats))
        if any(beat.visual_type not in {"auto", "image"}
               for beat in plan.beats):
            raise ValueError("Each shot visual type must be auto or image.")
        destination.mkdir(parents=True, exist_ok=True)
        cache.mkdir(parents=True, exist_ok=True)
        voice_track = voice_track or destination / "narration.wav"
        if not voice_track.is_file():
            _, generated_durations = Narrator(self.project_root).narrate_segments(
                [beat.words for beat in plan.beats],
                voice_track,
                voice,
                pace,
                cache=cache,
            )
            if scene_durations is None:
                scene_durations = generated_durations
        with wave.open(str(voice_track), "rb") as source:
            duration = source.getnframes() / source.getframerate()
        if duration <= 0:
            raise ValueError("Narration audio has no duration.")

        durations_measured = scene_durations is not None
        weights = [
            max(1, len(re.findall(r"\b[\w'-]+\b", re.sub(
                r"\[PAUSE\]", " ", beat.words, flags=re.I))))
            for beat in plan.beats
        ]
        if scene_durations is None:
            total_weight = max(1, sum(weights))
            scene_durations = [
                duration * weight / total_weight for weight in weights
            ]
            if scene_durations:
                scene_durations[-1] = duration - sum(scene_durations[:-1])
        elif (
            len(scene_durations) != len(plan.beats)
            or any(not math.isfinite(item) or item <= 0 for item in scene_durations)
            or sum(scene_durations) <= 0
        ):
            raise ValueError(
                "Scene durations must be positive and match the scene count."
            )
        else:
            ratio = duration / sum(scene_durations)
            scene_durations = [item * ratio for item in scene_durations]
            scene_durations[-1] = duration - sum(scene_durations[:-1])
        frame_counts = scene_frame_counts(scene_durations, fps)
        visual_metadata = [
            {
                "scene": index + 1,
                "path": str(path),
                "size": path.stat().st_size,
                "modified": path.stat().st_mtime_ns,
            }
            for index, path in enumerate(visuals)
            if path is not None
        ]

        mix_started = time.monotonic()
        report_progress("mixing", 0, 1, phase="started", started_at=mix_started)
        final_audio = self._mix_audio(
            voice_track,
            destination,
            music=music,
            volume=music_volume,
            duration=duration,
        )
        report_progress("mixing", 1, 1, phase="complete", started_at=mix_started)
        cache_key = self._render_key(
            plan, vertical, provider, duration,
            bool(
                os.environ.get("PIXABAY_API_KEY") or
                os.environ.get("PEXELS_API_KEY")
            ),
            scene_durations=scene_durations,
            visual_metadata=visual_metadata,
            quality=quality,
            fps=fps,
        )
        work = destination / "scenes" / cache_key
        work.mkdir(parents=True, exist_ok=True)
        timeline: list[Path] = []
        manifest = []
        prior_manifest = []
        try:
            prior_manifest = json.loads(
                (work / "manifest.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            pass
        footage_started = time.monotonic()
        report_progress(
            "footage", 0, len(plan.beats), phase="started",
            started_at=footage_started,
        )
        for number, (beat, shot_duration, frame_count) in enumerate(
            zip(plan.beats, scene_durations, frame_counts), 1
        ):
            segment_started = time.monotonic()
            clip = work / f"beat-{number:03d}.mp4"
            local = visuals[number - 1] if number <= len(visuals) else None
            source_duration = visual_duration(local) if local else None
            local_fit = (
                visual_fit_mode(
                    source_duration, shot_duration,
                    is_image=local.suffix.casefold() in IMAGE_EXTENSIONS,
                )
                if local else None
            )
            rendered_visual = local.name if local else None
            rendered_visual_duration = source_duration
            rendered_visual_fit = local_fit
            report_progress(
                "footage", number, len(plan.beats), phase="segment-start",
                started_at=footage_started, segment=number,
                audio_seconds=round(shot_duration, 3),
                visual=local.name if local else None,
                visual_duration=source_duration,
                visual_fit=local_fit,
                duration_source="measured" if durations_measured else "estimated",
            )
            if not clip.is_file() or clip.stat().st_size == 0:
                if local:
                    self._make_local_clip(
                        local, clip, width, height, frame_count,
                        source_duration=source_duration,
                        target_duration=shot_duration, fps=fps,
                        threads=threads, quality_settings=quality_settings)
                    manifest_entry = {
                        "beat": number,
                        "direction": beat.direction,
                        "words": beat.words,
                        "visual_type": beat.visual_type,
                        "provider": "local",
                        "local_visual": local.name,
                        "source_duration": source_duration,
                        "voice_duration": shot_duration,
                        "stretch_mode": (
                            "slow-motion-and-frame-extension"
                            if source_duration is None
                            or source_duration < shot_duration - 0.05
                            else "trim-or-match"
                        ),
                        "duration_source": (
                            "measured" if durations_measured else "estimated"
                        ),
                        "fit_mode": local_fit,
                    }
                else:
                    stock = search_stock_cue(
                        beat.direction, cache, provider=provider, vertical=vertical)
                    if stock and stock.is_file():
                        stock_duration = visual_duration(stock)
                        stock_fit = visual_fit_mode(stock_duration, shot_duration)
                        self._make_stock_clip(
                            stock, clip, width, height, frame_count,
                            source_duration=stock_duration,
                            target_duration=shot_duration, fps=fps,
                            threads=threads, quality_settings=quality_settings)
                        manifest_entry = {
                            "beat": number,
                            "direction": beat.direction,
                            "words": beat.words,
                            "visual_type": beat.visual_type,
                            "provider": stock.parent.name,
                            "cached_file": str(stock),
                            "source_duration": stock_duration,
                            "voice_duration": shot_duration,
                            "stretch_mode": (
                                "slow-motion-and-frame-extension"
                                if stock_duration is None
                                or stock_duration < shot_duration - 0.05
                                else "trim-or-match"
                            ),
                            "duration_source": (
                                "measured" if durations_measured else "estimated"
                            ),
                            "fit_mode": "looped-or-trimmed",
                        }
                        rendered_visual = stock.name
                        rendered_visual_duration = stock_duration
                        rendered_visual_fit = stock_fit
                        try:
                            manifest_entry.update(json.loads(
                                stock.with_suffix(".json").read_text(encoding="utf-8")))
                        except (OSError, ValueError):
                            pass
                    else:
                        self._make_generated_clip(
                            clip, width, height, frame_count, number, beat.direction,
                            fps=fps, threads=threads,
                            quality_settings=quality_settings)
                        manifest_entry = {
                            "beat": number,
                            "direction": beat.direction,
                            "words": beat.words,
                            "visual_type": beat.visual_type,
                            "provider": "generated",
                            "voice_duration": shot_duration,
                            "duration_source": (
                                "measured" if durations_measured else "estimated"
                            ),
                            "fit_mode": "matched",
                        }
            else:
                manifest_entry = (
                    prior_manifest[number - 1]
                    if len(prior_manifest) >= number
                    else {
                        "beat": number,
                        "direction": beat.direction,
                        "provider": "cached-render",
                    }
                )
            manifest.append(manifest_entry)
            timeline.append(clip)
            report_progress(
                "footage", number, len(plan.beats), phase="segment",
                started_at=footage_started,
                segment_seconds=round(time.monotonic() - segment_started, 2),
                audio_seconds=round(shot_duration, 3),
                visual=rendered_visual,
                visual_duration=rendered_visual_duration,
                visual_fit=rendered_visual_fit,
                duration_source="measured" if durations_measured else "estimated",
                provider=manifest_entry.get("provider"),
            )

        (work / "manifest.json").write_text(
            json.dumps(manifest, indent=2), encoding="utf-8")
        (destination / "media_manifest.json").write_text(
            json.dumps(manifest, indent=2), encoding="utf-8")
        assembly_started = time.monotonic()
        report_progress("assembly", 0, 1, phase="started",
                        started_at=assembly_started)
        picture = self._join_clips(timeline, destination)
        report_progress("assembly", 1, 1, phase="complete",
                        started_at=assembly_started)
        output = destination / f"{self.safe_name(plan.title)}.mp4"
        command = [
            self.ffmpeg, "-hide_banner", "-loglevel", "error", "-nostats",
            "-progress", "pipe:1", "-y",
            "-i", str(picture), "-i", str(final_audio),
            "-map", "0:v:0", "-map", "1:a:0", "-c:v", "libx264",
            "-preset", quality_settings["preset"],
            "-crf", str(quality_settings["crf"]),
            "-threads", str(threads), "-r", str(fps),
            "-c:a", "aac", "-b:a", "192k",
            "-pix_fmt", "yuv420p", "-movflags", "+faststart", "-shortest",
        ]
        if burn_subtitles:
            if not subtitles or not subtitles.is_file():
                raise ValueError("Burned captions requested but no SRT was generated.")
            ass_file = subtitles.with_suffix(".ass")
            burn_file = ass_file if ass_file.is_file() else subtitles
            subtitle_filter_path = (
                burn_file.resolve().as_posix()
                .replace("\\", "/")
                .replace(":", r"\:")
                .replace("'", r"\'")
            )
            subtitle_filter = f"subtitles=filename='{subtitle_filter_path}'"
            if burn_file.suffix.casefold() != ".ass":
                style = caption_style_values(vertical, caption_style)
                force_style = ",".join([
                    "FontName=Arial",
                    f"FontSize={style['font_size']}",
                    "BorderStyle=1",
                    f"Outline={style['outline']}",
                    f"Shadow={style['shadow']}",
                    f"OutlineColour={style['outline_color']}",
                    f"BackColour={style['shadow_color']}",
                    "Alignment=2",
                    f"MarginL={style['margin_x']}",
                    f"MarginR={style['margin_x']}",
                    f"MarginV={style['margin_v']}",
                    "WrapStyle=0",
                ])
                subtitle_filter += f":force_style='{force_style}'"
            command.extend([
                "-vf",
                subtitle_filter,
            ])
        command.append(str(output))
        mux_started = time.monotonic()
        report_progress(
            "muxing", 0, duration, phase="started",
            started_at=mux_started, unit="s",
        )
        process = subprocess.Popen(
            command,
            stdout=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        if process.stdout is not None:
            with process.stdout:
                for line in process.stdout:
                    if line.startswith("out_time_us="):
                        try:
                            current = float(line.partition("=")[2].strip()) / 1_000_000
                        except ValueError:
                            continue
                        report_progress(
                            "muxing", min(current, duration), duration,
                            phase="progress", started_at=mux_started, unit="s",
                        )
        code = process.wait()
        if code:
            raise subprocess.CalledProcessError(code, command)
        report_progress(
            "muxing", duration, duration, phase="complete",
            started_at=mux_started, unit="s",
        )
        if subtitles and subtitles.is_file():
            shutil.copyfile(subtitles, destination / f"{self.safe_name(plan.title)}.srt")
            ass_file = subtitles.with_suffix(".ass")
            if burn_subtitles and ass_file.is_file():
                shutil.copyfile(
                    ass_file, destination / f"{self.safe_name(plan.title)}.ass")
        intermediates = [picture, destination / "timeline.txt"]
        if final_audio != voice_track:
            intermediates.append(final_audio)
        cleanup_intermediate_files(intermediates)
        return output

    def _mix_audio(self, voice: Path, destination: Path, *,
                   music: Path | None, volume: float, duration: float) -> Path:
        if not 0 <= volume <= 1:
            raise ValueError("Music volume must be between 0 and 1.")
        if not music:
            return voice
        music = music.expanduser().resolve()
        if not music.is_file():
            raise FileNotFoundError(f"Music bed does not exist: {music}")
        mixed = destination / "mixed-audio.wav"
        fade = min(1.5, duration / 2)
        fade_out = max(0, duration - fade)
        graph = (
            "[0:a]acompressor=threshold=-18dB:ratio=3:attack=12:release=120,"
            "highpass=f=70,loudnorm=I=-15:TP=-1.5:LRA=11[voice];"
            f"[1:a]volume={volume},atrim=duration={duration:.3f},"
            f"afade=t=in:st=0:d={fade:.3f},"
            f"afade=t=out:st={fade_out:.3f}:d={fade:.3f}[bed];"
            "[bed][0:a]sidechaincompress=threshold=0.03:ratio=8:"
            "attack=20:release=350[ducked];"
            "[voice][ducked]amix=inputs=2:duration=first:dropout_transition=2[out]"
        )
        subprocess.run([
            self.ffmpeg, "-hide_banner", "-loglevel", "error", "-y",
            "-i", str(voice), "-stream_loop", "-1", "-i",
            str(music), "-filter_complex", graph, "-map", "[out]",
            "-c:a", "pcm_s16le", str(mixed),
        ], check=True)
        return mixed

    def _make_stock_clip(self, source: Path, target: Path, width: int,
                         height: int, frame_count: int,
                         source_duration: float | None = None,
                         target_duration: float | None = None,
                         fps: int = 30, threads: int = 0,
                         quality_settings: dict | None = None) -> None:
        quality_settings = quality_settings or RENDER_QUALITY_PRESETS["medium"]
        timing = stretch_filter(
            source_duration,
            target_duration or frame_count / fps,
            fps,
        )
        subprocess.run([
            self.ffmpeg, "-hide_banner", "-loglevel", "error", "-y",
            "-i", str(source),
            "-vf", (
                f"scale={width}:{height}:force_original_aspect_ratio=increase,"
                f"crop={width}:{height},setsar=1,"
                "zoompan=z='min(zoom+0.0004,1.08)':d=1:s="
                f"{width}x{height}:fps={fps},"
                f"{timing}"
            ),
            "-frames:v", str(frame_count), "-an", "-r", str(fps),
            "-c:v", "libx264", "-preset", quality_settings["preset"],
            "-crf", str(quality_settings["crf"]), "-threads", str(threads),
            "-pix_fmt", "yuv420p", str(target),
        ], check=True)

    def _make_local_clip(self, source: Path, target: Path, width: int,
                         height: int, frame_count: int,
                         source_duration: float | None = None,
                         target_duration: float | None = None,
                         fps: int = 30, threads: int = 0,
                         quality_settings: dict | None = None) -> None:
        quality_settings = quality_settings or RENDER_QUALITY_PRESETS["medium"]
        is_image = source.suffix.casefold() in IMAGE_EXTENSIONS
        input_options = (
            ["-loop", "1", "-framerate", str(fps), "-i", str(source)]
            if is_image else ["-i", str(source)]
        )
        timing = (
            f"fps={fps}"
            if is_image
            else stretch_filter(
                source_duration,
                target_duration or frame_count / fps,
                fps,
            )
        )
        subprocess.run([
            self.ffmpeg, "-hide_banner", "-loglevel", "error", "-y",
            *input_options,
            "-vf", (
                f"scale={width}:{height}:force_original_aspect_ratio=increase,"
                f"crop={width}:{height},setsar=1,{timing}"
            ),
            "-frames:v", str(frame_count),
            "-an", "-r", str(fps),
            "-c:v", "libx264", "-preset", quality_settings["preset"],
            "-crf", str(quality_settings["crf"]), "-threads", str(threads),
            "-pix_fmt", "yuv420p", str(target),
        ], check=True)

    def _make_generated_clip(self, target: Path, width: int, height: int,
                             frame_count: int, number: int, direction: str,
                             fps: int = 30, threads: int = 0,
                             quality_settings: dict | None = None) -> None:
        quality_settings = quality_settings or RENDER_QUALITY_PRESETS["medium"]
        palette = ("0x1f3657", "0x5a2f3d", "0x31584a", "0x4b3f61")
        color = palette[(number - 1) % len(palette)]
        filters = (
            "noise=alls=4:allf=t+u,"
            "drawbox=x='mod(t*90,w)':y=0:w=180:h=ih:"
            "color=white@0.05:t=fill"
        )
        font = self._system_font()
        if font:
            label_file = target.with_suffix(".txt")
            label_file.write_text(direction[:180], encoding="utf-8")
            label_path = self._escape_filter_path(label_file)
            font_path = self._escape_filter_path(font)
            filters += (
                f",drawtext=fontfile='{font_path}':textfile='{label_path}':"
                "fontcolor=white:fontsize=48:x=72:y=h-160:"
                "box=1:boxcolor=black@0.35:boxborderw=18"
            )
        subprocess.run([
            self.ffmpeg, "-hide_banner", "-loglevel", "error", "-y",
            "-f", "lavfi", "-i",
            f"color=c={color}:s={width}x{height}:r={fps}",
            "-vf", filters,
            "-frames:v", str(frame_count),
            "-an", "-r", str(fps),
            "-c:v", "libx264", "-preset", quality_settings["preset"],
            "-crf", str(quality_settings["crf"]), "-threads", str(threads),
            "-pix_fmt", "yuv420p", str(target),
        ], check=True)

    @staticmethod
    def _system_font() -> Path | None:
        candidates = [
            Path(os.environ.get("WINDIR", r"C:\Windows")) / "Fonts" / "arial.ttf",
            Path("/System/Library/Fonts/Supplemental/Arial.ttf"),
            Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
            Path("/usr/share/fonts/truetype/liberation2/LiberationSans-Regular.ttf"),
        ]
        return next((font for font in candidates if font.is_file()), None)

    @staticmethod
    def _escape_filter_path(path: Path) -> str:
        return (
            path.resolve().as_posix().replace("\\", "/")
            .replace(":", r"\:").replace("'", r"\'")
        )

    def _join_clips(self, clips: list[Path], destination: Path) -> Path:
        list_file = destination / "timeline.txt"

        def quote(path: Path) -> str:
            return path.resolve().as_posix().replace("'", "'\\''")

        list_file.write_text(
            "".join(f"file '{quote(clip)}'\n" for clip in clips),
            encoding="utf-8",
        )
        picture = destination / "picture-track.mp4"
        subprocess.run([
            self.ffmpeg, "-hide_banner", "-loglevel", "error", "-y",
            "-f", "concat", "-safe", "0", "-i",
            str(list_file), "-c", "copy", str(picture),
        ], check=True)
        return picture

    @staticmethod
    def _render_key(
        plan: ProductionPlan, vertical: bool, provider: str, duration: float,
        stock_enabled: bool, *,
        scene_durations: Sequence[float] | None = None,
        visual_metadata: list[dict] | None = None,
        quality: str = "medium",
        fps: int = 30,
    ) -> str:
        import hashlib
        payload = "scene-render-v5\0" + "\n".join(
            f"{beat.direction}\0{beat.words}\0{beat.visual_type}"
            for beat in plan.beats
        ) + (
            f"\0{vertical}\0{provider}\0{duration:.3f}\0{stock_enabled}"
            f"\0{quality}\0{fps}"
        )
        payload += "\0" + json.dumps(
            list(scene_durations or []), separators=(",", ":"))
        payload += "\0" + json.dumps(
            visual_metadata or [], sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]

    @staticmethod
    def safe_name(title: str) -> str:
        return safe_video_name(title)
