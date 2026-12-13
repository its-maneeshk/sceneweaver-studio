"""Timeline assembly, audio finishing, and delivery encoding."""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import wave
from pathlib import Path

from .core import ProductionPlan
from .media import search_stock_cue
from .speech import Narrator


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
        music: Path | None = None,
        music_volume: float = 0.12,
        subtitles: Path | None = None,
        burn_subtitles: bool = False,
    ) -> Path:
        destination.mkdir(parents=True, exist_ok=True)
        cache.mkdir(parents=True, exist_ok=True)
        voice_track = voice_track or destination / "narration.wav"
        if not voice_track.is_file():
            Narrator(self.project_root).narrate(
                "\n".join(beat.words for beat in plan.beats),
                voice_track,
                voice,
                pace,
                cache=cache,
            )
        with wave.open(str(voice_track), "rb") as source:
            duration = source.getnframes() / source.getframerate()
        if duration <= 0:
            raise ValueError("Narration audio has no duration.")

        final_audio = self._mix_audio(
            voice_track,
            destination,
            music=music,
            volume=music_volume,
            duration=duration,
        )
        width, height = (1080, 1920) if vertical else (1920, 1080)
        cache_key = self._render_key(
            plan, vertical, provider, duration,
            bool(
                os.environ.get("PIXABAY_API_KEY") or
                os.environ.get("PEXELS_API_KEY")
            ),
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
        weights = [
            max(1, len(re.findall(r"\b[\w'-]+\b", beat.words.replace("[PAUSE]", " "))))
            for beat in plan.beats
        ]
        total_weight = max(1, sum(weights))
        elapsed = 0.0
        for number, (beat, weight) in enumerate(zip(plan.beats, weights), 1):
            shot_duration = duration * weight / total_weight
            if number == len(plan.beats):
                shot_duration = duration - elapsed
            elapsed += shot_duration
            clip = work / f"beat-{number:03d}.mp4"
            if not clip.is_file() or clip.stat().st_size == 0:
                stock = search_stock_cue(
                    beat.direction, cache, provider=provider, vertical=vertical)
                if stock and stock.is_file():
                    self._make_stock_clip(stock, clip, width, height, shot_duration)
                    manifest_entry = {
                        "beat": number,
                        "direction": beat.direction,
                        "provider": stock.parent.name,
                        "cached_file": str(stock),
                    }
                    try:
                        manifest_entry.update(json.loads(
                            stock.with_suffix(".json").read_text(encoding="utf-8")))
                    except (OSError, ValueError):
                        pass
                else:
                    self._make_generated_clip(
                        clip, width, height, shot_duration, number, beat.direction)
                    manifest_entry = {
                        "beat": number,
                        "direction": beat.direction,
                        "provider": "generated",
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

        (work / "manifest.json").write_text(
            json.dumps(manifest, indent=2), encoding="utf-8")
        (destination / "media_manifest.json").write_text(
            json.dumps(manifest, indent=2), encoding="utf-8")
        picture = self._join_clips(timeline, destination)
        output = destination / f"{self.safe_name(plan.title)}.mp4"
        command = [
            self.ffmpeg, "-hide_banner", "-loglevel", "error", "-y",
            "-i", str(picture), "-i", str(final_audio),
            "-map", "0:v:0", "-map", "1:a:0", "-c:v", "libx264",
            "-preset", "medium", "-crf", "20", "-c:a", "aac", "-b:a", "192k",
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
            command.extend([
                "-vf",
                "subtitles=filename='" + subtitle_filter_path +
                "':force_style='FontName=Arial,FontSize=46,Outline=3,Shadow=1,Alignment=2,MarginV=70'",
            ])
        command.append(str(output))
        subprocess.run(command, check=True)
        if subtitles and subtitles.is_file():
            shutil.copyfile(subtitles, destination / f"{self.safe_name(plan.title)}.srt")
            ass_file = subtitles.with_suffix(".ass")
            if ass_file.is_file():
                shutil.copyfile(
                    ass_file, destination / f"{self.safe_name(plan.title)}.ass")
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
                         height: int, duration: float) -> None:
        subprocess.run([
            self.ffmpeg, "-hide_banner", "-loglevel", "error", "-y",
            "-stream_loop", "-1", "-i", str(source),
            "-vf", (
                f"scale={width}:{height}:force_original_aspect_ratio=increase,"
                f"crop={width}:{height},setsar=1,"
                "zoompan=z='min(zoom+0.0004,1.08)':d=1:s="
                f"{width}x{height}:fps=30"
            ),
            "-t", f"{duration:.3f}", "-an", "-r", "30",
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "22",
            "-pix_fmt", "yuv420p", str(target),
        ], check=True)

    def _make_generated_clip(self, target: Path, width: int, height: int,
                             duration: float, number: int, direction: str) -> None:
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
            f"color=c={color}:s={width}x{height}:r=30",
            "-vf", filters, "-t", f"{duration:.3f}",
            "-an", "-c:v", "libx264", "-preset", "veryfast", "-crf", "22",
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
        stock_enabled: bool,
    ) -> str:
        import hashlib
        payload = "\n".join(
            f"{beat.direction}\0{beat.words}" for beat in plan.beats
        ) + f"\0{vertical}\0{provider}\0{duration:.3f}\0{stock_enabled}"
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]

    @staticmethod
    def safe_name(title: str) -> str:
        name = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "", title).strip().rstrip(".")
        return name[:120] or "SceneWeaver"
