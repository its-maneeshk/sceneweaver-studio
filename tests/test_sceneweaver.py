import io
import tempfile
import unittest
import json
import socket
import sys
import struct
import subprocess
import threading
import time
import wave
from pathlib import Path
from http.client import HTTPConnection
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock, patch
from urllib.error import HTTPError, URLError

from sceneweaver import speech
from sceneweaver.core import (
    Beat,
    ProductionPlan,
    interpret_manuscript,
    project_name,
    write_overview,
)
from sceneweaver.captions import (
    SubtitleWriter,
    caption_style_values,
    stamp,
    write_karaoke_ass,
)
from sceneweaver.film import (
    RENDER_QUALITY_PRESETS,
    FilmBuilder,
    assign_local_visuals,
    scene_frame_counts,
    stretch_filter,
)
from sceneweaver import media
from sceneweaver import studio_server
from sceneweaver.studio_server import StudioHandler, StudioServer
from sceneweaver.cli import main as cli_main
from sceneweaver.voice_conversion import RVCConverter


class SceneWeaverCoreTests(unittest.TestCase):
    def test_numbered_local_visuals_map_to_explicit_shot_numbers(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "scene-009.mp4").write_bytes(b"video")
            (root / "scene-007.png").write_bytes(b"image")

            visuals = assign_local_visuals(root, 10)

            self.assertEqual(len(visuals), 10)
            self.assertIsNone(visuals[0])
            self.assertEqual(visuals[6].name, "scene-007.png")
            self.assertEqual(visuals[8].name, "scene-009.mp4")
            self.assertIsNone(visuals[9])

    def test_unnumbered_local_visuals_keep_natural_order_assignment(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "wide shot.mp4").write_bytes(b"video")
            (root / "close-up.png").write_bytes(b"image")

            visuals = assign_local_visuals(root, 3)

            self.assertEqual(
                [path.name if path else None for path in visuals],
                ["close-up.png", "wide shot.mp4", None],
            )

    def test_numbered_local_visuals_reject_ambiguous_mappings(self):
        cases = (
            (("scene-007.mp4", "other.mp4"), 10, "Do not mix numbered"),
            (("scene-007.mp4", "scene-7.png"), 10, "More than one"),
            (("scene-000.mp4",), 10, "1 or higher"),
            (("scene-011.mp4",), 10, "only 10 shots"),
        )
        for filenames, scene_count, message in cases:
            with self.subTest(filenames=filenames), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                for filename in filenames:
                    (root / filename).write_bytes(b"visual")
                with self.assertRaisesRegex(ValueError, message):
                    assign_local_visuals(root, scene_count)

    def test_hardware_status_reports_a_stable_preflight_shape(self):
        status = studio_server.hardware_status()
        self.assertIn(status["classification"], {
            "Capable",
            "Moderate / Slower",
            "Weak - May Slow & Heat Up",
        })
        self.assertGreaterEqual(status["cpu_threads"], 1)
        self.assertIn("impact", status)

    def test_scene_frames_round_cumulative_boundaries_without_drift(self):
        counts = scene_frame_counts([0.3, 0.3, 0.4])
        self.assertEqual(counts, [9, 9, 12])
        self.assertEqual(sum(counts), 30)

    def test_short_clip_stretch_filter_uses_slowdown_and_frame_extension(self):
        filter_text = stretch_filter(0.15, 0.45)
        self.assertIn("setpts=", filter_text)
        self.assertIn("tpad=stop_mode=clone", filter_text)
        self.assertNotIn("stream_loop", filter_text)
        self.assertIn("3.0000", filter_text)
        self.assertIn("tpad=stop_mode=clone", stretch_filter(None, 0.45))

    def test_quality_fps_and_worker_settings_reach_ffmpeg_encode(self):
        builder = FilmBuilder(Path("."), ffmpeg="ffmpeg")
        with patch("sceneweaver.film.subprocess.run") as run:
            builder._make_generated_clip(
                Path("output.mp4"), 1280, 720, 24, 1, "test",
                fps=24, threads=3, quality_settings=RENDER_QUALITY_PRESETS["low"],
            )
        command = run.call_args.args[0]
        self.assertIn("color=c=0x1f3657:s=1280x720:r=24", command)
        self.assertEqual(command[command.index("-r") + 1], "24")
        self.assertEqual(command[command.index("-threads") + 1], "3")
        self.assertEqual(command[command.index("-preset") + 1], "fast")
        self.assertEqual(command[command.index("-crf") + 1], "24")

    def test_render_settings_are_validated_before_work_starts(self):
        builder = FilmBuilder(Path("."), ffmpeg="ffmpeg")
        plan = ProductionPlan("Validation", [Beat("scene", "words")])
        for kwargs, message in (
            ({"quality": "ultra"}, "render quality"),
            ({"fps": 25}, "Frame rate"),
            ({"threads": -1}, "CPU workers"),
        ):
            with self.subTest(kwargs=kwargs), self.assertRaisesRegex(ValueError, message):
                builder.build(plan, Path("output"), Path("cache"), **kwargs)

    def test_stock_clip_render_does_not_repeat_short_source(self):
        builder = FilmBuilder(Path("."), ffmpeg="ffmpeg")
        with patch("sceneweaver.film.subprocess.run") as run:
            builder._make_stock_clip(
                Path("short-stock.mp4"),
                Path("output.mp4"),
                64,
                64,
                14,
                source_duration=0.15,
                target_duration=0.45,
            )
        command = run.call_args.args[0]
        self.assertNotIn("-stream_loop", command)
        filter_text = command[command.index("-vf") + 1]
        self.assertIn("setpts=", filter_text)
        self.assertIn("tpad=stop_mode=clone", filter_text)

    def test_caption_cuda_failure_falls_back_to_cpu(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            voice = root / "narration.wav"
            with wave.open(str(voice), "wb") as stream:
                stream.setnchannels(1)
                stream.setsampwidth(2)
                stream.setframerate(24000)
                stream.writeframes(b"\0\0" * 2400)
            timed_words = [
                SimpleNamespace(
                    word=" Hello",
                    start=0.0,
                    end=0.1,
                )
            ]
            cpu_model = SimpleNamespace(transcribe=Mock(return_value=(
                [SimpleNamespace(words=timed_words)],
                None,
            )))

            def failed_cuda_segments():
                yield SimpleNamespace(words=[])
                raise RuntimeError(
                    "libcublas.so.12: cannot open shared object file")

            cuda_model = SimpleNamespace(transcribe=Mock(return_value=(
                failed_cuda_segments(),
                None,
            )))

            def whisper_model_factory(*args, **kwargs):
                if kwargs.get("device") == "cuda":
                    return cuda_model
                return cpu_model

            whisper = ModuleType("faster_whisper")
            whisper.WhisperModel = Mock(side_effect=whisper_model_factory)
            with patch.dict(sys.modules, {"faster_whisper": whisper}):
                subtitle = SubtitleWriter("tiny").create(
                    voice,
                    root / "captions",
                    device="cuda",
                )
            self.assertIsNotNone(subtitle)
            calls = whisper.WhisperModel.call_args_list
            self.assertEqual(calls[0].kwargs["device"], "cuda")
            self.assertEqual(calls[1].kwargs["device"], "cpu")

    def test_caption_cpu_failure_disables_captions_cleanly(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            voice = root / "narration.wav"
            with wave.open(str(voice), "wb") as stream:
                stream.setnchannels(1)
                stream.setsampwidth(2)
                stream.setframerate(24000)
                stream.writeframes(b"\0\0" * 2400)
            whisper = ModuleType("faster_whisper")
            whisper.WhisperModel = Mock(
                side_effect=RuntimeError("insufficient memory"))
            with patch.dict(sys.modules, {"faster_whisper": whisper}):
                subtitle = SubtitleWriter("base").create(
                    voice,
                    root / "captions",
                    device="cpu",
                )
            self.assertIsNone(subtitle)

    def test_rvc_cuda_failure_retries_conversion_on_cpu(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            models = root / "models"
            models.mkdir()
            (models / "voice.pth").touch()
            source = root / "input.wav"
            source.write_bytes(b"input")
            devices = []
            index_rates = []

            class FakeRVCInference:
                def __init__(self, models_dir, device):
                    devices.append(device)
                    self.device = device

                def load_model(self, model):
                    pass

                def set_params(self, **kwargs):
                    index_rates.append(kwargs["index_rate"])

                def infer_file(self, input_path, output_path):
                    if self.device == "cuda":
                        raise RuntimeError("CUDA out of memory")
                    Path(output_path).write_bytes(b"converted")

            infer = ModuleType("rvc_python.infer")
            infer.RVCInference = FakeRVCInference
            package = ModuleType("rvc_python")
            package.__path__ = []
            with patch.dict(sys.modules, {
                "rvc_python": package,
                "rvc_python.infer": infer,
            }):
                result = RVCConverter(models).convert(
                    source, root / "converted.wav", "voice", 0, "cuda",
                    index_rate=0.35)
            self.assertEqual(devices, ["cuda", "cpu"])
            self.assertEqual(index_rates, [0.35, 0.35])
            self.assertEqual(result.read_bytes(), b"converted")

    def test_rvc_index_rate_must_be_between_zero_and_one(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            models = root / "models"
            models.mkdir()
            (models / "voice.pth").touch()
            with self.assertRaisesRegex(ValueError, "between 0 and 1"):
                RVCConverter(models).convert(
                    root / "input.wav", root / "output.wav", "voice", 0,
                    index_rate=1.1)

    def test_cache_cleanup_removes_cache_only_and_reports_size(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            cache = root / ".sceneweaver-cache"
            (cache / "voice").mkdir(parents=True)
            (cache / "voice" / "small.wav").write_bytes(b"x" * 128)
            outside = root / "keep.txt"
            outside.write_bytes(b"keep")
            self.assertEqual(studio_server.directory_size(cache), 128)
            removed = studio_server.cleanup_cache(cache)
            self.assertEqual(removed, 128)
            self.assertTrue(cache.is_dir())
            self.assertEqual(studio_server.directory_size(cache), 0)
            self.assertTrue(outside.is_file())

    def test_cache_cleanup_rejects_a_symlink_root(self):
        with tempfile.TemporaryDirectory() as directory:
            with patch.object(Path, "is_symlink", return_value=True):
                with self.assertRaisesRegex(ValueError, "symbolic-link"):
                    studio_server.cleanup_cache(Path(directory) / "cache")

    def test_manuscript_has_distinct_shot_beats(self):
        plan = interpret_manuscript(
            "TITLE: A Bright Idea\n"
            "[SHOT: northern lights over snow]\n"
            "A small idea can grow. [PAUSE] Watch it change."
        )
        self.assertEqual(plan.title, "A Bright Idea")
        self.assertEqual(len(plan.beats), 1)
        self.assertEqual(plan.beats[0].direction, "northern lights over snow")
        self.assertIn("[PAUSE]", plan.beats[0].words)

    def test_parser_offsets_match_numbered_shot_markers(self):
        source = (
            "\ufeffTITLE: Editor Index\n\n"
            "Opening narration.\n\n"
            "[SHOT: first visual]\nFirst narration.\n\n"
            "[SHOT: unfinished visual]\n\n"
            "[SHOT: final visual]\nFinal narration."
        )

        plan = interpret_manuscript(source)

        self.assertEqual(len(plan.beats), 3)
        self.assertIsNone(plan.beats[0].source_offset)
        self.assertEqual(
            plan.beats[1].source_offset,
            source.index("[SHOT: first visual]"),
        )
        self.assertEqual(
            plan.beats[2].source_offset,
            source.index("[SHOT: final visual]"),
        )

    def test_existing_visual_marker_remains_compatible(self):
        plan = interpret_manuscript(
            "TITLE: Legacy Script\n[VISUAL: old visual cue]\nNarration."
        )
        self.assertEqual(plan.beats[0].direction, "old visual cue")

    def test_shot_visual_type_directives_are_parsed_as_metadata(self):
        plan = interpret_manuscript(
            "TITLE: Typed Visuals\n"
            "[SHOT: a three-step process diagram]\n"
            "Explain the process.\n"
            "[SHOT: type=image; a close-up of a seedling]\n"
            "The seedling grows."
        )
        self.assertEqual(plan.beats[0].visual_type, "auto")
        self.assertEqual(plan.beats[0].direction, "a three-step process diagram")
        self.assertEqual(plan.beats[0].words, "Explain the process.")
        self.assertEqual(plan.beats[1].visual_type, "image")
        self.assertEqual(plan.beats[1].direction, "a close-up of a seedling")

    def test_unknown_shot_visual_type_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "Unsupported shot visual type"):
            interpret_manuscript(
                "[SHOT: type=alien; something]\nNarration."
            )

    def test_manim_directive_reports_removed_support(self):
        with self.assertRaisesRegex(ValueError, "Manim support has been removed"):
            interpret_manuscript(
                "[SHOT: type=manim; a timeline]\nExplain the timeline."
            )

    def test_film_builder_routes_sparse_numbered_video_to_exact_shot(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            audio = root / "voice.wav"
            with wave.open(str(audio), "wb") as stream:
                stream.setnchannels(1)
                stream.setsampwidth(2)
                stream.setframerate(24000)
                stream.writeframes(b"\0\0" * 24000)
            visuals = root / "visuals"
            visuals.mkdir()
            local_video = visuals / "scene-002.mp4"
            local_video.write_bytes(b"test video")
            plan = ProductionPlan("Sparse Local Route", [
                Beat("a sunrise", "First scene.", "image"),
                Beat("a spacecraft over Earth", "Second scene.", "image"),
                Beat("a quiet forest", "Third scene.", "image"),
            ])

            def write_clip(_source, target, *_args, **_kwargs):
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(b"rendered clip")

            def write_generated(target, *_args, **_kwargs):
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(b"generated clip")

            process = SimpleNamespace(stdout=io.StringIO(), wait=Mock(return_value=0))
            with patch.object(FilmBuilder, "_mix_audio", return_value=audio), \
                    patch("sceneweaver.film.visual_duration", return_value=1.0), \
                    patch.object(
                        FilmBuilder, "_make_local_clip", side_effect=write_clip,
                    ) as make_local, patch.object(
                        FilmBuilder, "_make_generated_clip",
                        side_effect=write_generated,
                    ) as make_generated, patch.object(
                        FilmBuilder, "_join_clips",
                        return_value=root / "picture-track.mp4",
                    ), patch(
                        "sceneweaver.film.subprocess.Popen", return_value=process,
                    ), patch("sceneweaver.film.search_stock_cue", return_value=None), \
                    patch("sceneweaver.film.report_progress"):
                FilmBuilder(root).build(
                    plan,
                    root / "render",
                    root / "cache",
                    provider="none",
                    voice_track=audio,
                    scene_durations=[1 / 3, 1 / 3, 1 / 3],
                    visuals_dir=visuals,
                )

            self.assertEqual(make_local.call_args.args[0], local_video)
            self.assertEqual(make_generated.call_count, 2)
            manifest = json.loads(
                (root / "render" / "media_manifest.json").read_text(
                    encoding="utf-8"))
            self.assertEqual(
                [item["provider"] for item in manifest],
                ["generated", "local", "generated"],
            )
            self.assertEqual(manifest[1]["local_visual"], "scene-002.mp4")

    def test_project_name_is_safe(self):
        self.assertEqual(project_name("  Why: The / Ocean? "), "Why-The-Ocean")
        self.assertEqual(project_name(""), "sceneweaver-production")

    def test_overview_escapes_content(self):
        plan = interpret_manuscript(
            "TITLE: <Unsafe>\n[SHOT: <b>red</b>]\nPlain text."
        )
        with tempfile.TemporaryDirectory() as directory:
            target = write_overview(plan, Path(directory) / "overview.html")
            content = target.read_text(encoding="utf-8")
            self.assertIn("&lt;Unsafe&gt;", content)
            self.assertIn("&lt;b&gt;red&lt;/b&gt;", content)
            self.assertNotIn("<b>red</b>", content)

    def test_voice_asset_dns_failure_is_actionable_and_cleans_partial_file(self):
        with tempfile.TemporaryDirectory() as directory:
            model_dir = Path(directory)
            partial = model_dir / "kokoro-v1.0.onnx.part"
            partial.write_bytes(b"partial")
            with patch.object(
                speech.urllib.request,
                "urlopen",
                side_effect=URLError(socket.gaierror(11002, "getaddrinfo failed")),
            ):
                with self.assertRaises(speech.VoiceAssetDownloadError) as raised:
                    speech.ensure_voice_assets(model_dir)
            self.assertIn("DNS settings", str(raised.exception))
            self.assertIn("github.com", str(raised.exception))
            self.assertFalse(partial.exists())

    def test_narrator_returns_measured_duration_for_each_scene(self):
        narrator = speech.Narrator(Path("."))
        engine = Mock()
        engine.has_timings = True
        engine.create.side_effect = [
            (speech.np.ones(240, dtype=speech.np.float32), 24000),
            (speech.np.ones(480, dtype=speech.np.float32), 24000),
        ]
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / "narration.wav"
            with patch.object(narrator, "load", return_value=engine):
                duration, segment_durations = narrator.narrate_segments(
                    ["First scene.", "Second scene."],
                    target,
                    "af_heart",
                    1.0,
                )
            self.assertEqual(len(segment_durations), 2)
            self.assertAlmostEqual(sum(segment_durations), duration, places=6)
            self.assertAlmostEqual(segment_durations[0], 0.01, places=2)
            self.assertAlmostEqual(segment_durations[1], 0.44, places=2)
            self.assertTrue(all(
                call.kwargs["continuous"] is True
                for call in engine.create.call_args_list
            ))

    def test_narrator_uses_hindi_voice_and_language(self):
        narrator = speech.Narrator(Path("."))
        engine = Mock()
        engine.has_timings = True
        engine.create.return_value = (
            speech.np.ones(240, dtype=speech.np.float32), 24000)
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / "hindi.wav"
            with patch.object(narrator, "load", return_value=engine):
                narrator.narrate_segments(
                    ["नमस्ते। आप कैसे हैं?"], target, "hf_alpha", 1.0,
                    language="hi")
            self.assertEqual(engine.create.call_count, 2)
            self.assertEqual(
                [call.args[0] for call in engine.create.call_args_list],
                ["नमस्ते।", "आप कैसे हैं?"],
            )
            self.assertTrue(all(
                call.kwargs["lang"] == "hi" and
                call.kwargs["continuous"] is False
                for call in engine.create.call_args_list
            ))
            self.assertTrue(target.is_file())

    def test_narrator_rejects_languages_without_local_tts(self):
        narrator = speech.Narrator(Path("."))
        with self.assertRaisesRegex(ValueError, "provide a narration WAV"):
            narrator.narrate_segments(
                ["नमस्ते"], Path("unused.wav"), "af_heart", 1.0,
                language="ne")

    def test_cli_reports_voice_asset_download_failure_without_traceback(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            script = root / "story.txt"
            script.write_text("TITLE: Test\nA short story.", encoding="utf-8")
            error = speech.VoiceAssetDownloadError(
                "Could not download speech model. Check DNS settings."
            )
            with patch("sceneweaver.cli.Narrator.narrate_segments", side_effect=error):
                with self.assertRaises(SystemExit) as raised:
                    cli_main([
                        str(script),
                        "--output", str(root / "output"),
                        "--cache", str(root / "cache"),
                    ])
            self.assertEqual(str(raised.exception), str(error))

    def test_cli_requires_voiceover_for_nepali(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            script = root / "story.txt"
            script.write_text("TITLE: Test\nA short story.", encoding="utf-8")
            with self.assertRaisesRegex(SystemExit, "Nepali WAV"):
                cli_main([str(script), "--language", "ne"])

    def test_cli_handles_non_cp1252_production_path(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            script = root / "story.txt"
            script.write_text("TITLE: नमस्ते\nA short story.", encoding="utf-8")
            voiceover = root / "voiceover.wav"
            voiceover.write_bytes(b"wav")
            output_path = root / "output" / "नमस्ते.mp4"
            captured = io.BytesIO()
            console = io.TextIOWrapper(captured, encoding="cp1252")
            with patch("sys.stdout", console), \
                    patch("sceneweaver.cli.FilmBuilder") as film_builder:
                film_builder.return_value.build.return_value = output_path
                result = cli_main([
                    str(script),
                    "--output", str(root / "productions"),
                    "--cache", str(root / "cache"),
                    "--voiceover", str(voiceover),
                    "--no-captions",
                    "--provider", "none",
                    "--quality", "high",
                    "--fps", "60",
                    "--threads", "4",
                ])
                console.flush()
                output = captured.getvalue().decode("utf-8")
                render_kwargs = film_builder.return_value.build.call_args.kwargs
            console.close()
            self.assertEqual(result, 0)
            self.assertEqual(render_kwargs["quality"], "high")
            self.assertEqual(render_kwargs["fps"], 60)
            self.assertEqual(render_kwargs["threads"], 4)
            self.assertIn("Production:", output)
            self.assertIn("नमस्ते.mp4", output)

    def test_cli_removes_generated_narration_after_successful_render(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            script = root / "story.txt"
            script.write_text("TITLE: Cleanup Smoke\nA short story.", encoding="utf-8")
            output = root / "output" / "Cleanup-Smoke" / "Cleanup Smoke.mp4"
            output.parent.mkdir(parents=True)
            output.write_bytes(b"rendered video")

            def create_narration(_segments, target, *_args, **_kwargs):
                target.write_bytes(b"generated narration")
                return 1.0, [1.0]

            with patch(
                "sceneweaver.cli.Narrator.narrate_segments",
                side_effect=create_narration,
            ), patch("sceneweaver.cli.FilmBuilder") as film_builder:
                film_builder.return_value.build.return_value = output
                result = cli_main([
                    str(script),
                    "--output", str(root / "output"),
                    "--cache", str(root / "cache"),
                    "--no-captions",
                    "--provider", "none",
                ])

            self.assertEqual(result, 0)
            self.assertTrue(output.is_file())
            self.assertFalse((output.parent / "narration.wav").exists())

    def test_subtitle_timestamp(self):
        self.assertEqual(stamp(3661.234), "01:01:01,234")

    def test_ass_captions_highlight_active_word_within_two_line_cues(self):
        with tempfile.TemporaryDirectory() as directory:
            words = [
                (index * 0.25, index * 0.25 + 0.2, f"word{index}")
                for index in range(14)
            ]
            target = write_karaoke_ass(
                words,
                Path(directory) / "words.ass",
            )
            content = target.read_text(encoding="utf-8")
            events = [line for line in content.splitlines()
                      if line.startswith("Dialogue:")]
            self.assertEqual(len(events), len(words))
            self.assertTrue(all(event.count(r"\N") <= 1 for event in events))
            self.assertTrue(all(
                event.count(r"{\c&H0000D4FF&\b1}") == 1
                for event in events
            ))
            self.assertIn("0:00:00.00,0:00:00.25", events[0])
            self.assertIn(r"{\c&H0000D4FF&\b1}word0", events[0])
            self.assertIn(r"{\c&H0000D4FF&\b1}word1", events[1])
            self.assertNotIn(r"{\c&H0000D4FF&\b1}word1", events[0])
            self.assertNotIn(r"{\k", content)
            self.assertIn("PrimaryColour,SecondaryColour", content)
            self.assertIn("&H00F8F5EE&,&H00F8F5EE&", content)
            self.assertIn(",1,1.3,1.3,2,", content)
            self.assertIn("&H990B1017,&H7D111820", content)
            self.assertIn("WrapStyle: 0", content)
            self.assertIn("PlayResX: 1920", content)
            self.assertIn("PlayResY: 1080", content)

    def test_caption_style_uses_orientation_specific_safe_margins(self):
        landscape = caption_style_values(False)
        vertical = caption_style_values(True)
        self.assertEqual(landscape["play_res"], (1920, 1080))
        self.assertEqual(vertical["play_res"], (1080, 1920))
        self.assertGreater(vertical["margin_v"], landscape["margin_v"])
        self.assertGreater(landscape["margin_x"], 0)
        self.assertGreater(vertical["margin_x"], 0)
        compact_landscape = caption_style_values(False, "compact")
        compact_vertical = caption_style_values(True, "compact")
        self.assertEqual(landscape["font_size"], 62)
        self.assertEqual(vertical["font_size"], 76)
        self.assertEqual(compact_landscape["font_size"], 58)
        self.assertEqual(compact_vertical["font_size"], 68)

    def test_srt_phrase_cues_keep_whisper_times_and_remove_manuscript_tags(self):
        whisper = ModuleType("faster_whisper")
        words = [
            SimpleNamespace(word=" [SHOT:", start=0.0, end=0.1),
            SimpleNamespace(word=" quiet", start=0.1, end=0.2),
            SimpleNamespace(word=" lake]", start=0.2, end=0.3),
            SimpleNamespace(word=" [PAUSE]", start=0.3, end=0.4),
            SimpleNamespace(word=" Hello", start=0.5, end=0.7),
            SimpleNamespace(word=" there.", start=0.7, end=0.9),
        ]
        whisper.WhisperModel = Mock(return_value=SimpleNamespace(
            transcribe=Mock(return_value=([SimpleNamespace(words=words)], None)),
        ))
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            voice_track = root / "narration.wav"
            with wave.open(str(voice_track), "wb") as stream:
                stream.setnchannels(1)
                stream.setsampwidth(2)
                stream.setframerate(24000)
                stream.writeframes(b"\0\0" * 24000)
            with patch.dict(sys.modules, {"faster_whisper": whisper}):
                result = SubtitleWriter().create(
                    voice_track, root / "captions")
            content = result.read_text(encoding="utf-8")
            self.assertIn("00:00:00,500 --> 00:00:00,900", content)
            self.assertIn("Hello there.", content)
            self.assertNotIn("[SHOT:", content)
            self.assertNotIn("[PAUSE]", content)

    def test_srt_chunks_cap_at_six_words_and_active_highlight_can_be_disabled(self):
        whisper = ModuleType("faster_whisper")
        words = [
            SimpleNamespace(
                word=f" word{index}",
                start=index * 0.25,
                end=index * 0.25 + 0.2,
            )
            for index in range(8)
        ]
        whisper.WhisperModel = Mock(return_value=SimpleNamespace(
            transcribe=Mock(return_value=([SimpleNamespace(words=words)], None)),
        ))
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            voice_track = root / "narration.wav"
            with wave.open(str(voice_track), "wb") as stream:
                stream.setnchannels(1)
                stream.setsampwidth(2)
                stream.setframerate(24000)
                stream.writeframes(b"\0\0" * 24000)
            with patch.dict(sys.modules, {"faster_whisper": whisper}):
                result = SubtitleWriter().create(
                    voice_track,
                    root / "captions",
                    highlight_active_word=False,
                )
            cues = [
                cue for cue in result.read_text(encoding="utf-8").strip().split("\n\n")
            ]
            self.assertEqual(len(cues), 2)
            self.assertIn("word5", cues[0])
            self.assertNotIn("word6", cues[0])
            self.assertIn("word6", cues[1])
            ass = result.with_suffix(".ass").read_text(encoding="utf-8")
            events = [line for line in ass.splitlines()
                      if line.startswith("Dialogue:")]
            self.assertEqual(len(events), 2)
            self.assertNotIn(r"{\c&H0000D4FF&", ass)

    def test_subtitle_writer_creates_new_destination_directory(self):
        whisper = ModuleType("faster_whisper")
        words = [SimpleNamespace(word=" नमस्ते।", start=0.0, end=0.5)]
        transcribe = Mock(return_value=(
            [SimpleNamespace(words=words)],
            None,
        ))
        model = SimpleNamespace(transcribe=transcribe)
        whisper.WhisperModel = Mock(return_value=model)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            voice_track = root / "narration.wav"
            with wave.open(str(voice_track), "wb") as stream:
                stream.setnchannels(1)
                stream.setsampwidth(2)
                stream.setframerate(24000)
                stream.writeframes(b"\0\0" * 12000)
            destination = root / "captions"
            with patch.dict(sys.modules, {"faster_whisper": whisper}):
                result = SubtitleWriter().create(
                    voice_track, destination, language="hi")
            self.assertTrue(result.is_file())
            self.assertTrue(result.with_suffix(".ass").is_file())
            self.assertIn("नमस्ते", result.read_text(encoding="utf-8"))
            transcribe.assert_called_once_with(
                str(voice_track),
                word_timestamps=True,
                language="hi",
                initial_prompt=(
                    "Transcribe in Hindi. Write Hindi words in Devanagari "
                    "script. Keep English names and acronyms in Latin script."
                ),
            )


class MediaProviderTests(unittest.TestCase):
    def test_cloud_providers_are_supported_by_provider_dispatch(self):
        with tempfile.TemporaryDirectory() as directory:
            with patch.object(media, "_cloud_image", return_value=None):
                for provider in ("pollinations", "huggingface"):
                    with self.subTest(provider=provider):
                        with self.assertRaisesRegex(
                            media.VisualProviderError, "did not return an image"
                        ):
                            media.search_stock_cue(
                                "mountain", Path(directory), provider=provider)

    def test_selected_cloud_image_failure_is_actionable(self):
        with tempfile.TemporaryDirectory() as directory:
            with patch.object(
                media, "_download", side_effect=OSError("network unavailable")
            ):
                with self.assertRaisesRegex(
                    media.VisualProviderError, "Pollinations.ai could not generate"
                ):
                    media._cloud_image(
                        "mountain", Path(directory), "pollinations")

    def test_pollinations_payment_required_error_explains_next_steps(self):
        error = HTTPError(
            "https://image.pollinations.ai/prompt/test",
            402,
            "Payment Required",
            hdrs=None,
            fp=None,
        )
        with tempfile.TemporaryDirectory() as directory:
            with patch.object(media, "_download", side_effect=error):
                with self.assertRaises(media.VisualProviderError) as raised:
                    media._cloud_image(
                        "mountain", Path(directory), "pollinations")
        self.assertIn("HTTP 402 (Payment Required)", str(raised.exception))
        self.assertIn("credits, or billing", str(raised.exception))
        self.assertIn("Simple visuals, stock, or local visuals", str(raised.exception))
        self.assertNotIn("temporarily unavailable", str(raised.exception))

    @patch.dict("os.environ", {"PIXABAY_API_KEY": "", "PEXELS_API_KEY": ""})
    def test_auto_provider_uses_generated_fallback_without_keys(self):
        with tempfile.TemporaryDirectory() as directory:
            self.assertIsNone(media.search_stock_cue(
                "quiet ocean", Path(directory), provider="auto"))

    def test_search_response_is_cached_for_a_day(self):
        payload = {"hits": []}
        with tempfile.TemporaryDirectory() as directory:
            with patch.object(media, "_request_json", return_value=payload) as fetch:
                first = media._search_cache(
                    Path(directory), "pixabay", "ocean", lambda: fetch("url"))
                second = media._search_cache(
                    Path(directory), "pixabay", "ocean", lambda: fetch("url"))
            self.assertEqual(first, second)
            fetch.assert_called_once_with("url")

    def test_provider_argument_is_validated(self):
        with self.assertRaises(ValueError):
            media.search_stock_cue("tree", Path("."), provider="unknown")

    @patch.dict("os.environ", {"PEXELS_API_KEY": "test-key"})
    def test_pexels_uses_portrait_search_and_writes_attribution(self):
        payload = {
            "videos": [{
                "video_files": [{"width": 720, "height": 1280, "link": "https://cdn.invalid/v.mp4"}],
                "url": "https://pexels.com/video/1",
                "user": {"name": "Creator", "url": "https://pexels.com/@creator"},
            }]
        }
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            asset = root / "cached.mp4"
            asset.touch()
            with patch.object(media, "_request_json", return_value=payload) as fetch, \
                    patch.object(media, "_download", return_value=asset):
                result = media._pexels("forest", root, vertical=True)
            self.assertEqual(result, asset)
            request = fetch.call_args.args[0]
            self.assertIn("orientation=portrait", request)
            self.assertEqual(fetch.call_args.args[1]["Authorization"], "test-key")
            attribution = json.loads(asset.with_suffix(".json").read_text())
            self.assertEqual(attribution["creator"], "Creator")


class FilmRenderSmokeTests(unittest.TestCase):
    def test_short_stock_video_is_stretched_to_target_duration(self):
        try:
            import av
            import imageio_ffmpeg
        except ImportError:
            self.skipTest("PyAV and imageio-ffmpeg are required")
        ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "short.mp4"
            target = root / "stretched.mp4"
            subprocess.run([
                ffmpeg, "-hide_banner", "-loglevel", "error", "-y",
                "-f", "lavfi", "-i", "color=c=blue:s=64x64:r=30",
                "-t", "0.15", "-an", "-c:v", "libx264",
                "-pix_fmt", "yuv420p", str(source),
            ], check=True)
            with av.open(str(source)) as clip:
                source_duration = clip.duration / av.time_base
            FilmBuilder(root, ffmpeg=ffmpeg)._make_stock_clip(
                source,
                target,
                64,
                64,
                18,
                source_duration=source_duration,
                target_duration=0.6,
            )
            with av.open(str(target)) as clip:
                rendered_duration = clip.duration / av.time_base
            self.assertAlmostEqual(rendered_duration, 0.6, delta=0.08)
    def test_local_stills_and_clips_fit_the_voice_segments(self):
        try:
            import av
            import imageio_ffmpeg
        except ImportError:
            self.skipTest("PyAV and imageio-ffmpeg are required")
        ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            visuals = root / "visuals"
            visuals.mkdir()
            bmp = (
                b"BM" + struct.pack("<IHHI", 58, 0, 0, 54)
                + struct.pack("<IiiHHIIiiII", 40, 1, 1, 1, 24, 0, 4,
                              2835, 2835, 0, 0)
                + bytes((0, 0, 255, 0))
            )
            (visuals / "scene-1.bmp").write_bytes(bmp)
            for name, duration in (("scene-2.mp4", 0.15), ("scene-3.mp4", 0.8)):
                subprocess.run([
                    ffmpeg, "-hide_banner", "-loglevel", "error", "-y",
                    "-f", "lavfi", "-i", "color=c=blue:s=64x64:r=30",
                    "-t", str(duration), "-an", "-c:v", "libx264",
                    "-pix_fmt", "yuv420p", str(visuals / name),
                ], check=True)
            audio = root / "narration.wav"
            with wave.open(str(audio), "wb") as stream:
                stream.setnchannels(1)
                stream.setsampwidth(2)
                stream.setframerate(24000)
                stream.writeframes(b"\0\0" * 24000)
            plan = ProductionPlan("Local Visual Fit", [
                Beat("still", "One."), Beat("short", "Two."),
                Beat("long", "Three."),
            ])
            output = FilmBuilder(root, ffmpeg=ffmpeg).build(
                plan,
                root / "render",
                root / "cache",
                provider="none",
                voice_track=audio,
                scene_durations=[0.3, 0.3, 0.4],
                visuals_dir=visuals,
            )
            manifest = json.loads(
                (output.parent / "media_manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(
                [scene["fit_mode"] for scene in manifest],
                ["held", "looped", "trimmed"],
            )
            with av.open(str(output)) as rendered:
                duration = rendered.duration / av.time_base
            self.assertAlmostEqual(duration, 1.0, delta=0.1)

    def test_creates_a_real_mp4_from_generated_scenery(self):
        try:
            import imageio_ffmpeg
        except ImportError:
            self.skipTest("imageio-ffmpeg is not installed")
        ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            audio = root / "narration.wav"
            with wave.open(str(audio), "wb") as stream:
                stream.setnchannels(1)
                stream.setsampwidth(2)
                stream.setframerate(24000)
                stream.writeframes(b"\0\0" * 24000)
            subtitles = root / "captions.srt"
            subtitles.write_text(
                "1\n00:00:00,000 --> 00:00:00,800\nHello.\n",
                encoding="utf-8",
            )
            subtitles.with_suffix(".ass").write_text("Styled captions", encoding="utf-8")
            plan = ProductionPlan("Render Smoke", [Beat("calm landscape", "Hello.")])
            output = FilmBuilder(root, ffmpeg=ffmpeg).build(
                plan,
                root / "render",
                root / "cache",
                provider="none",
                voice_track=audio,
                subtitles=subtitles,
            )
            self.assertTrue(output.is_file())
            self.assertGreater(output.stat().st_size, 1000)
            self.assertTrue((output.parent / "Render Smoke.srt").is_file())
            self.assertFalse((output.parent / "Render Smoke.ass").exists())
            self.assertFalse((output.parent / "picture-track.mp4").exists())
            self.assertFalse((output.parent / "timeline.txt").exists())

    def test_music_mix_and_burned_subtitle_render(self):
        try:
            import imageio_ffmpeg
        except ImportError:
            self.skipTest("imageio-ffmpeg is not installed")
        ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            voice = root / "narration.wav"
            music = root / "music.wav"
            for path, frequency in ((voice, 440), (music, 180)):
                import math
                with wave.open(str(path), "wb") as stream:
                    stream.setnchannels(1)
                    stream.setsampwidth(2)
                    stream.setframerate(24000)
                    samples = bytearray()
                    for frame in range(24000):
                        value = int(3000 * math.sin(
                            2 * math.pi * frequency * frame / 24000))
                        samples.extend(value.to_bytes(2, "little", signed=True))
                    stream.writeframes(samples)
            for vertical, title, caption_style, expected_size in (
                (False, "Caption Smoke", "clean", (1920, 1080)),
                (True, "Caption Smoke Vertical", "compact", (1080, 1920)),
            ):
                with self.subTest(vertical=vertical):
                    srt = root / f"{title}.srt"
                    srt.write_text(
                        "1\n00:00:00,000 --> 00:00:00,800\nHello.\n",
                        encoding="utf-8",
                    )
                    write_karaoke_ass(
                        [(0.0, 0.8, "Hello.")],
                        srt.with_suffix(".ass"),
                        vertical=vertical,
                        caption_style=caption_style,
                    )
                    plan = ProductionPlan(
                        title, [Beat("calm landscape", "Hello.")])
                    output = FilmBuilder(root, ffmpeg=ffmpeg).build(
                        plan,
                        root / "render" / title,
                        root / "cache",
                        provider="none",
                        voice_track=voice,
                        music=music,
                        subtitles=srt,
                        burn_subtitles=True,
                        vertical=vertical,
                        caption_style=caption_style,
                    )
                    self.assertTrue(output.is_file())
                    self.assertFalse((output.parent / "mixed-audio.wav").exists())
                    self.assertFalse((output.parent / "picture-track.mp4").exists())
                    self.assertFalse((output.parent / "timeline.txt").exists())
                    self.assertTrue((output.parent / f"{title}.srt").is_file())
                    self.assertTrue((output.parent / f"{title}.ass").is_file())
                    frames = imageio_ffmpeg.read_frames(str(output))
                    metadata = next(frames)
                    frames.close()
                    self.assertEqual(metadata["size"], expected_size)

            fallback_srt = root / "fallback.srt"
            fallback_srt.write_text(
                "1\n00:00:00,000 --> 00:00:00,800\nHello.\n",
                encoding="utf-8",
            )
            fallback_output = FilmBuilder(root, ffmpeg=ffmpeg).build(
                ProductionPlan("Caption SRT Fallback", [
                    Beat("calm landscape", "Hello."),
                ]),
                root / "render" / "Caption SRT Fallback",
                root / "cache",
                provider="none",
                voice_track=voice,
                subtitles=fallback_srt,
                burn_subtitles=True,
                caption_style="clean",
            )
            self.assertTrue(fallback_output.is_file())

    def test_cli_renders_using_external_voiceover_without_model_download(self):
        try:
            import imageio_ffmpeg
        except ImportError:
            self.skipTest("imageio-ffmpeg is not installed")
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            stale_project = root / "output" / "CLI-Smoke"
            stale_captions = stale_project / "captions"
            stale_captions.mkdir(parents=True)
            (stale_captions / "external.srt").write_text("old", encoding="utf-8")
            (stale_captions / "external.ass").write_text("old", encoding="utf-8")
            (stale_project / "CLI Smoke.srt").write_text("old", encoding="utf-8")
            (stale_project / "CLI Smoke.ass").write_text("old", encoding="utf-8")
            script = root / "story.txt"
            script.write_text(
                "TITLE: CLI Smoke\n[SHOT: quiet shoreline]\nA short test.",
                encoding="utf-8",
            )
            audio = root / "external.wav"
            with wave.open(str(audio), "wb") as stream:
                stream.setnchannels(1)
                stream.setsampwidth(2)
                stream.setframerate(24000)
                stream.writeframes(b"\0\0" * 12000)
            result = cli_main([
                str(script),
                "--output", str(root / "output"),
                "--cache", str(root / "cache"),
                "--voiceover", str(audio),
                "--no-captions",
                "--provider", "none",
            ])
            self.assertEqual(result, 0)
            self.assertTrue((root / "output" / "CLI-Smoke" / "CLI Smoke.mp4").is_file())
            self.assertTrue(audio.is_file())
            self.assertTrue((root / "output" / "CLI-Smoke" / "production-plan.html").is_file())
            self.assertFalse((root / "output" / "CLI-Smoke" / "storyboard.html").exists())
            self.assertFalse((stale_captions / "external.srt").exists())
            self.assertFalse((stale_project / "CLI Smoke.srt").exists())

    def test_cli_reports_cloud_visual_outage_without_traceback(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            script = root / "story.txt"
            script.write_text(
                "TITLE: Cloud Failure\n[SHOT: landscape]\nTest narration.",
                encoding="utf-8",
            )
            audio = root / "external.wav"
            with wave.open(str(audio), "wb") as stream:
                stream.setnchannels(1)
                stream.setsampwidth(2)
                stream.setframerate(24000)
                stream.writeframes(b"\0\0" * 2400)
            with patch(
                "sceneweaver.cli.FilmBuilder.build",
                side_effect=media.VisualProviderError(
                    "Pollinations.ai could not generate this scene image (HTTP 503)."
                ),
            ):
                with self.assertRaises(SystemExit) as raised:
                    cli_main([
                        str(script),
                        "--output", str(root / "output"),
                        "--cache", str(root / "cache"),
                        "--voiceover", str(audio),
                        "--no-captions",
                        "--provider", "pollinations",
                    ])
            self.assertIn("HTTP 503", str(raised.exception))
            self.assertNotIn("Traceback", str(raised.exception))


class LocalStudioRoutesTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = StudioServer(("127.0.0.1", 0), StudioHandler)
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()
        cls.port = cls.server.server_port

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()
        cls.thread.join(timeout=2)

    def request(self, method, path, body=None, headers=None):
        connection = HTTPConnection("127.0.0.1", self.port, timeout=5)
        connection.request(method, path, body=body, headers=headers or {})
        response = connection.getresponse()
        content = response.read()
        content_type = response.getheader("Content-Type")
        status = response.status
        connection.close()
        return status, content_type, content

    def test_home_and_custom_favicon_are_served(self):
        status, _, content = self.request("GET", "/")
        self.assertEqual(status, 200)
        self.assertIn(b"SceneWeaver", content)
        self.assertIn(b'data-tab="projects"', content)
        self.assertIn(b'data-tab="settings"', content)
        self.assertIn(b"What will you create?", content)
        self.assertIn(b"v7.6.3", content)
        self.assertIn(b'id="home-project-list"', content)
        self.assertIn(b'id="home-process-title"', content)
        self.assertIn(b"Recent videos", content)
        self.assertIn(b'id="cloud-workflow"', content)
        self.assertIn(b'value="colab-wan" selected', content)
        self.assertIn(b"Google Colab", content)
        self.assertIn(b"LTX-Video", content)
        self.assertIn(b'id="pixabay-key"', content)
        self.assertIn(b'id="pexels-key"', content)
        self.assertIn(b'id="local-visuals-config" hidden', content)
        self.assertIn(b'$("local-visuals-config").hidden=provider!=="local"', content)
        self.assertIn(b'value="none" selected>Animated scenes', content)
        self.assertIn(b'id="cancel-render" hidden', content)
        self.assertIn(b'Burn captions into video', content)
        self.assertIn(b'rel="icon"', content)
        status, content_type, content = self.request("GET", "/favicon.svg")
        self.assertEqual(status, 200)
        self.assertEqual(content_type, "image/svg+xml")
        self.assertIn(b"<svg", content)
        status, _, content = self.request("GET", "/project/example_manuscript.txt")
        self.assertEqual(status, 200)
        self.assertIn(b"[SHOT:", content)
        status, content_type, content = self.request("GET", "/docs/CLOUD_VIDEO.md")
        self.assertEqual(status, 200)
        self.assertEqual(content_type, "text/markdown; charset=utf-8")
        self.assertIn(b"scene-001.mp4", content)

    def test_preview_api_returns_parsed_beats(self):
        with tempfile.TemporaryDirectory() as directory:
            visuals = Path(directory) / "visuals"
            visuals.mkdir()
            (visuals / "scene-1.png").write_bytes(b"still-placeholder")
            body = json.dumps({
                "script": "TITLE: Local Preview\n[SHOT: blue lake]\nA quiet scene.",
                "visuals_dir": str(visuals),
                "pace": 2.0,
            })
            status, _, content = self.request(
                "POST", "/api/preview", body,
                {"Content-Type": "application/json",
                 "Host": f"127.0.0.1:{self.port}"})
        result = json.loads(content)
        self.assertEqual(status, 200)
        self.assertEqual(result["title"], "Local Preview")
        self.assertEqual(result["beats"][0]["direction"], "blue lake")
        self.assertEqual(result["beats"][0]["word_count"], 3)
        self.assertEqual(result["beats"][0]["estimated_duration"], 0.6)
        self.assertEqual(result["beats"][0]["local_visual"], "scene-1.png")
        self.assertEqual(result["beats"][0]["visual_fit"], "held")

    def test_preview_maps_sparse_numbered_visuals_to_shot_numbers(self):
        with tempfile.TemporaryDirectory() as directory:
            visuals = Path(directory) / "visuals"
            visuals.mkdir()
            (visuals / "scene-007.mp4").write_bytes(b"video")
            directions = [
                "a three-step process diagram",
                "a sunrise over a quiet lake",
                "a person walking in a city",
                "a forest after rain",
                "a close-up of a leaf",
                "a wide mountain view",
                "a spacecraft beside Earth",
            ]
            script = "TITLE: Sparse Visuals\n" + "".join(
                f"[SHOT: {'type=image; ' if index == 6 else ''}{direction}]\n"
                f"Narration for shot {index + 1}.\n"
                for index, direction in enumerate(directions)
            )
            body = json.dumps({
                "script": script,
                "visuals_dir": str(visuals),
            })
            with patch.object(studio_server, "visual_duration", return_value=1.0):
                status, _, content = self.request(
                    "POST", "/api/preview", body,
                    {"Content-Type": "application/json",
                     "Host": f"127.0.0.1:{self.port}"})

        result = json.loads(content)
        self.assertEqual(status, 200)
        self.assertIsNone(result["beats"][0]["local_visual"])
        self.assertEqual(result["beats"][6]["local_visual"], "scene-007.mp4")
        self.assertEqual(result["beats"][6]["visual_source"], "scene-007.mp4")
        self.assertEqual(
            result["beats"][6]["source_offset"],
            script.index("[SHOT: type=image; a spacecraft beside Earth]"),
        )

    def test_preview_rejects_removed_manim_directive(self):
        body = json.dumps({
            "script": (
                "TITLE: Removed Visual Provider\n"
                "[SHOT: type=manim; a three-step process diagram]\n"
                "Explain the process."
            ),
        })
        status, _, content = self.request(
            "POST", "/api/preview", body,
            {"Content-Type": "application/json",
             "Host": f"127.0.0.1:{self.port}"})
        self.assertEqual(status, 400)
        self.assertIn(b"Manim support has been removed", content)

    def test_api_config_lists_installed_local_voice_models(self):
        status, _, content = self.request("GET", "/api/config")
        self.assertEqual(status, 200)
        self.assertIn(b'"rvc_models"', content)
        config = json.loads(content)
        self.assertIn("providers", config)
        self.assertFalse(any("key" in key.casefold() for key in config))
        self.assertNotIn("api_key", content.decode("utf-8").casefold())

    def test_studio_exposes_voice_source_choices(self):
        status, _, content = self.request("GET", "/")
        self.assertEqual(status, 200)
        page = content.decode("utf-8")
        self.assertIn('id="voice-source"', page)
        self.assertIn("Installed RVC model", page)
        self.assertIn("Existing WAV", page)
        self.assertIn('id="quality"', page)
        self.assertIn('id="render-fps"', page)
        self.assertIn('id="render-threads"', page)
        self.assertIn('id="settings-quality"', page)
        self.assertIn('role="tooltip"', page)
        self.assertNotIn("manim", page.casefold())
        self.assertIn('id="manuscript-guide"', page)
        self.assertIn('id="shot-index-list"', page)
        self.assertIn('id="shot-index-search"', page)
        self.assertIn("scene-001", page)
        self.assertIn("source_offset", page)
        self.assertIn("scene-007.mp4", page)
        self.assertIn('id="music-config" hidden', page)
        self.assertIn('id="caption-config" hidden', page)
        self.assertIn('id="burn-setting"', page)
        self.assertIn('$("music-config").hidden=!$("music").value.trim()', page)
        self.assertIn('$("caption-config").hidden=!captionsEnabled', page)
        self.assertIn('id="settings-caption-config" hidden', page)

    def test_storage_cleanup_is_blocked_while_render_runs(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            cache = root / ".sceneweaver-cache"
            cache.mkdir()
            keep = cache / "keep.bin"
            keep.write_bytes(b"running-render-data")
            body = json.dumps({"target": "cache"})
            with patch.object(studio_server, "ROOT", root), patch.dict(
                studio_server.JOBS,
                {"active-test": {"status": "running"}},
            ):
                status, _, content = self.request(
                    "POST",
                    "/api/storage/cleanup",
                    body,
                    {
                        "Content-Type": "application/json",
                        "Host": f"127.0.0.1:{self.port}",
                    },
                )
            self.assertEqual(status, 409)
            self.assertTrue(keep.exists())
            self.assertIn(b"while a render is running", content)

    def test_projects_api_lists_existing_outputs_and_scoped_video(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            output = root / "productions" / "sample-project"
            output.mkdir(parents=True)
            video = output / "sample.mp4"
            video.write_bytes(b"video-data")
            (output / "picture-track.mp4").write_bytes(b"intermediate-video")
            (output / "media_manifest.json").write_text(
                json.dumps([{"beat": 1, "provider": "generated"}]),
                encoding="utf-8",
            )
            with patch.object(studio_server, "ROOT", root):
                status, _, content = self.request("GET", "/api/projects")
                self.assertEqual(status, 200)
                project = json.loads(content)["projects"][0]
                self.assertEqual(project["title"], "sample-project")
                self.assertEqual(project["providers"], {"generated": 1})
                self.assertEqual(project["videos"][0]["name"], "sample.mp4")
                self.assertEqual(len(project["videos"]), 1)
                status, content_type, content = self.request(
                    "GET", project["videos"][0]["url"])
                self.assertEqual(status, 200)
                self.assertEqual(content_type, "video/mp4")
                self.assertEqual(content, b"video-data")
                status, _, _ = self.request(
                    "GET", "/api/projects/sample-project/files/../README.md")
                self.assertNotEqual(status, 200)

    def test_delete_project_removes_only_completed_project_folder(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            productions = root / "productions"
            completed = productions / "finished"
            completed.mkdir(parents=True)
            (completed / "finished.mp4").write_bytes(b"video")
            draft = productions / "incomplete"
            draft.mkdir()
            (draft / "storyboard.html").write_text("draft", encoding="utf-8")
            with patch.object(studio_server, "ROOT", root):
                status, _, content = self.request(
                    "DELETE", "/api/projects/finished")
                self.assertEqual(status, 200, content.decode("utf-8"))
                self.assertFalse(completed.exists())
                self.assertTrue(draft.is_dir())
                status, _, content = self.request(
                    "DELETE", "/api/projects/incomplete")
                self.assertEqual(status, 409)
                self.assertIn(b"completed rendered projects", content)

    def test_delete_project_rejects_traversal_and_active_render(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            production = root / "productions" / "finished"
            production.mkdir(parents=True)
            (production / "finished.mp4").write_bytes(b"video")
            with patch.object(studio_server, "ROOT", root):
                status, _, _ = self.request(
                    "DELETE", "/api/projects/%2e%2e")
                self.assertEqual(status, 400)
                job_id = "d" * 32
                with studio_server.JOBS_LOCK:
                    studio_server.JOBS[job_id] = {"status": "running"}
                try:
                    status, _, content = self.request(
                        "DELETE", "/api/projects/finished")
                    self.assertEqual(status, 409)
                    self.assertIn(b"while a render is running", content)
                    self.assertTrue(production.is_dir())
                finally:
                    with studio_server.JOBS_LOCK:
                        studio_server.JOBS.pop(job_id, None)

    def test_cancel_render_marks_job_and_requests_process_stop(self):
        job_id = "c" * 32
        process = Mock()
        called = threading.Event()
        with studio_server.JOBS_LOCK:
            studio_server.JOBS[job_id] = {
                "status": "running",
                "cancel_requested": False,
                "process": process,
                "logs": [],
            }
        try:
            with patch.object(
                StudioHandler,
                "_stop_job_process",
                side_effect=lambda *_args: called.set(),
            ) as stop_process:
                status, _, content = self.request(
                    "POST", f"/api/jobs/{job_id}/cancel")
                self.assertEqual(status, 202)
                self.assertTrue(called.wait(timeout=2))
                stop_process.assert_called_once_with(job_id, process)
            self.assertEqual(json.loads(content)["status"], "stopping")
            with studio_server.JOBS_LOCK:
                self.assertTrue(studio_server.JOBS[job_id]["cancel_requested"])
        finally:
            with studio_server.JOBS_LOCK:
                studio_server.JOBS.pop(job_id, None)

    def test_cancelled_render_stops_child_and_marks_job_cancelled(self):
        job_id = "e" * 32
        with studio_server.JOBS_LOCK:
            studio_server.JOBS[job_id] = {
                "status": "running",
                "cancel_requested": False,
                "process": None,
                "logs": [],
                "output": None,
                "files": [],
                "error": None,
                "progress": None,
            }
        thread = threading.Thread(
            target=StudioHandler._run_job,
            args=(
                job_id,
                [sys.executable, "-u", "-c",
                 "import time; print('started', flush=True); time.sleep(60)"],
                studio_server.os.environ.copy(),
            ),
            daemon=True,
        )
        thread.start()
        process = None
        try:
            deadline = time.monotonic() + 3
            while time.monotonic() < deadline:
                with studio_server.JOBS_LOCK:
                    process = studio_server.JOBS[job_id]["process"]
                if process is not None:
                    break
                time.sleep(0.02)
            self.assertIsNotNone(process, "Render child process did not start.")
            with studio_server.JOBS_LOCK:
                studio_server.JOBS[job_id]["cancel_requested"] = True
            StudioHandler._stop_job_process(job_id, process)
            thread.join(timeout=5)
            self.assertFalse(thread.is_alive(), "Render worker did not stop.")
            with studio_server.JOBS_LOCK:
                self.assertEqual(studio_server.JOBS[job_id]["status"], "cancelled")
        finally:
            with studio_server.JOBS_LOCK:
                process = process or studio_server.JOBS[job_id].get("process")
            if process is not None and process.poll() is None:
                StudioHandler._stop_job_process(job_id, process)
            thread.join(timeout=5)
            with studio_server.JOBS_LOCK:
                studio_server.JOBS.pop(job_id, None)

    def test_file_stream_stops_cleanly_when_client_disconnects(self):
        disconnect_errors = (
            BrokenPipeError,
            ConnectionResetError,
            ConnectionAbortedError,
        )
        for error in disconnect_errors:
            with self.subTest(error=error.__name__):
                with tempfile.TemporaryDirectory() as directory:
                    output = Path(directory) / "sample.mp4"
                    output.write_bytes(b"video-data")
                    writer = Mock(side_effect=error("client disconnected"))
                    log_message = Mock()
                    handler = SimpleNamespace(
                        wfile=SimpleNamespace(write=writer),
                        log_message=log_message,
                    )

                    StudioHandler._stream_file(handler, output)

                    writer.assert_called_once_with(b"video-data")
                    log_message.assert_called_once_with(
                        "client disconnected while streaming %s", output.name)

    def test_render_requires_narration_wav_for_nepali(self):
        body = json.dumps({
            "script": "TITLE: Nepali Audio\nA short scene.",
            "language": "ne",
            "voice": "af_heart",
        })
        status, _, content = self.request(
            "POST", "/api/render", body,
            {"Content-Type": "application/json",
             "Host": f"127.0.0.1:{self.port}"})
        self.assertEqual(status, 400)
        self.assertIn(b"provide a narration WAV", content)

    def test_render_rejects_english_voice_for_hindi(self):
        body = json.dumps({
            "script": "TITLE: Hindi Audio\nA short scene.",
            "language": "hi",
            "voice": "af_heart",
        })
        status, _, content = self.request(
            "POST", "/api/render", body,
            {"Content-Type": "application/json",
             "Host": f"127.0.0.1:{self.port}"})
        self.assertEqual(status, 400)
        self.assertIn(b"supported narrator voice", content)

    def test_render_rejects_non_boolean_caption_highlight(self):
        body = json.dumps({
            "script": "TITLE: Caption Setting\nA short scene.",
            "caption_highlight": "yes",
        })
        status, _, content = self.request(
            "POST", "/api/render", body,
            {"Content-Type": "application/json",
             "Host": f"127.0.0.1:{self.port}"})
        self.assertEqual(status, 400)
        self.assertIn(b"Caption highlight must be enabled or disabled", content)

    def test_render_rejects_invalid_render_configuration(self):
        for settings, expected in (
            ({"quality": "ultra"}, b"render quality"),
            ({"fps": 25}, b"Frame rate"),
            ({"threads": -1}, b"CPU workers"),
        ):
            with self.subTest(settings=settings):
                body = json.dumps({
                    "script": "TITLE: Invalid Render Settings\nA short scene.",
                    **settings,
                })
                status, _, content = self.request(
                    "POST", "/api/render", body,
                    {"Content-Type": "application/json",
                     "Host": f"127.0.0.1:{self.port}"})
                self.assertEqual(status, 400)
                self.assertIn(expected, content)

    def test_render_rejects_removed_manim_directive(self):
        script = (
            "TITLE: Manim Render\n"
            "[SHOT: type=manim; a timeline]\n"
            "Explain the timeline."
        )
        body = json.dumps({"script": script})
        status, _, content = self.request(
            "POST", "/api/render", body,
            {"Content-Type": "application/json",
             "Host": f"127.0.0.1:{self.port}"})
        self.assertEqual(status, 400)
        self.assertIn(b"Manim support has been removed", content)

    def test_hindi_render_passes_language_and_voice_to_cli(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            captured_commands = []
            captured_environments = []
            started = threading.Event()

            def capture_command(_job_id, command, environment):
                captured_commands.append(command)
                captured_environments.append(environment)
                started.set()

            with patch.object(studio_server, "ROOT", root), \
                    patch.object(studio_server, "WORK", root / "studio-work"), \
                    patch.object(
                        StudioHandler, "_run_job",
                        side_effect=capture_command,
                    ):
                body = json.dumps({
                    "script": "TITLE: Hindi Audio\nएक छोटा दृश्य।",
                    "language": "hi",
                    "voice": "hf_alpha",
                    "quality": "low",
                    "fps": 60,
                    "threads": 3,
                    "captions": False,
                    "caption_highlight": False,
                    "no_cache": True,
                    "pexels_key": "render-only-test-key",
                })
                status, _, content = self.request(
                    "POST", "/api/render", body,
                    {"Content-Type": "application/json",
                     "Host": f"127.0.0.1:{self.port}"})
                self.assertEqual(status, 202)
                self.assertTrue(started.wait(timeout=2))
                command = captured_commands[0]
                self.assertEqual(command[command.index("--language") + 1], "hi")
                self.assertEqual(command[command.index("--voice") + 1], "hf_alpha")
                self.assertEqual(command[command.index("--quality") + 1], "low")
                self.assertEqual(command[command.index("--fps") + 1], "60")
                self.assertEqual(command[command.index("--threads") + 1], "3")
                self.assertEqual(
                    captured_environments[0]["PEXELS_API_KEY"],
                    "render-only-test-key",
                )
                self.assertNotIn(b"render-only-test-key", content)
                self.assertNotIn(
                    "render-only-test-key",
                    repr(studio_server.JOBS[json.loads(content)["id"]]),
                )
                self.assertNotIn("--burn-captions", command)
                self.assertIn("--no-caption-highlight", command)
                self.assertIn("--no-cache", command)
                job_id = json.loads(content)["id"]
                with studio_server.JOBS_LOCK:
                    studio_server.JOBS.pop(job_id, None)

    def test_download_is_scoped_to_generated_output(self):
        job_id = "b" * 32
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            output_dir = root / "productions" / "sample"
            output_dir.mkdir(parents=True)
            video = output_dir / "sample.mp4"
            video.write_bytes(b"mp4-data")
            audio = output_dir / "narration.wav"
            audio.write_bytes(b"wav-data")
            with patch.object(studio_server, "ROOT", root):
                with studio_server.JOBS_LOCK:
                    studio_server.JOBS[job_id] = {
                        "id": job_id,
                        "status": "complete",
                        "logs": [],
                        "output": str(video),
                    }
                try:
                    files = studio_server.StudioHandler._output_files(
                        str(video), job_id)
                    self.assertEqual(
                        {file["name"] for file in files},
                        {"sample.mp4", "narration.wav"},
                    )
                    status, content_type, content = self.request(
                        "GET", f"/api/jobs/{job_id}/download")
                    self.assertEqual(status, 200)
                    self.assertEqual(content_type, "video/mp4")
                    self.assertEqual(content, b"mp4-data")
                    status, content_type, content = self.request(
                        "GET", f"/api/jobs/{job_id}/files/narration.wav")
                    self.assertEqual(status, 200)
                    self.assertTrue(content_type.startswith("audio/"))
                    self.assertEqual(content, b"wav-data")
                finally:
                    with studio_server.JOBS_LOCK:
                        studio_server.JOBS.pop(job_id, None)

    def test_progress_events_include_a_weighted_overall_fraction(self):
        progress = studio_server.StudioHandler._progress_state({
            "stage": "footage",
            "current": 2,
            "total": 4,
            "phase": "segment",
            "fraction": 0.5,
        })
        self.assertEqual(progress["overall_fraction"], 0.675)

    def test_cross_origin_request_is_rejected(self):
        body = json.dumps({"script": "some script"})
        status, _, content = self.request(
            "POST", "/api/preview", body,
            {"Content-Type": "application/json",
             "Host": f"127.0.0.1:{self.port}",
             "Origin": "https://example.invalid"})
        self.assertEqual(status, 403)
        self.assertIn(b"Cross-origin", content)


if __name__ == "__main__":
    unittest.main()
