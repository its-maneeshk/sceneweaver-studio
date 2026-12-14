import io
import tempfile
import unittest
import json
import socket
import sys
import struct
import subprocess
import threading
import wave
from pathlib import Path
from http.client import HTTPConnection
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock, patch
from urllib.error import URLError

from sceneweaver import speech
from sceneweaver.core import (
    Beat,
    ProductionPlan,
    interpret_manuscript,
    project_name,
    write_overview,
)
from sceneweaver.captions import SubtitleWriter, stamp, write_karaoke_ass
from sceneweaver.film import FilmBuilder, scene_frame_counts
from sceneweaver import media
from sceneweaver import studio_server
from sceneweaver.studio_server import StudioHandler, StudioServer
from sceneweaver.cli import main as cli_main


class SceneWeaverCoreTests(unittest.TestCase):
    def test_hardware_status_reports_a_stable_preflight_shape(self):
        status = studio_server.hardware_status()
        self.assertIn(status["classification"], {
            "Capable",
            "Moderate / Slower",
            "Weak — May Slow & Heat Up",
        })
        self.assertGreaterEqual(status["cpu_threads"], 1)
        self.assertIn("impact", status)

    def test_scene_frames_round_cumulative_boundaries_without_drift(self):
        counts = scene_frame_counts([0.3, 0.3, 0.4])
        self.assertEqual(counts, [9, 9, 12])
        self.assertEqual(sum(counts), 30)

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

    def test_existing_visual_marker_remains_compatible(self):
        plan = interpret_manuscript(
            "TITLE: Legacy Script\n[VISUAL: old visual cue]\nNarration."
        )
        self.assertEqual(plan.beats[0].direction, "old visual cue")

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
                call.kwargs["continuous"] is False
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
            engine.create.assert_called_once_with(
                "नमस्ते। आप कैसे हैं?", voice="hf_alpha", speed=1.0,
                lang="hi", continuous=True)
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
                ])
                console.flush()
                output = captured.getvalue().decode("utf-8")
            console.close()
            self.assertEqual(result, 0)
            self.assertIn("Production:", output)
            self.assertIn("नमस्ते.mp4", output)

    def test_subtitle_timestamp(self):
        self.assertEqual(stamp(3661.234), "01:01:01,234")

    def test_karaoke_ass_groups_timed_words(self):
        with tempfile.TemporaryDirectory() as directory:
            target = write_karaoke_ass(
                [(0.0, 0.25, "Hello"), (0.25, 0.5, "world.")],
                Path(directory) / "words.ass",
            )
            content = target.read_text(encoding="utf-8")
            self.assertIn(r"{\k25}Hello", content)
            self.assertIn(r"{\k25}world.", content)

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
                str(voice_track), word_timestamps=True, language="hi")


class MediaProviderTests(unittest.TestCase):
    def test_cloud_providers_are_supported_by_provider_dispatch(self):
        with tempfile.TemporaryDirectory() as directory:
            with patch.object(media, "_cloud_image", return_value=None):
                self.assertIsNone(media.search_stock_cue(
                    "mountain", Path(directory), provider="pollinations"))
                self.assertIsNone(media.search_stock_cue(
                    "mountain", Path(directory), provider="huggingface"))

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
            plan = ProductionPlan("Render Smoke", [Beat("calm landscape", "Hello.")])
            output = FilmBuilder(root, ffmpeg=ffmpeg).build(
                plan,
                root / "render",
                root / "cache",
                provider="none",
                voice_track=audio,
            )
            self.assertTrue(output.is_file())
            self.assertGreater(output.stat().st_size, 1000)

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
            srt = root / "captions.srt"
            srt.write_text(
                "1\n00:00:00,000 --> 00:00:00,800\nHello.\n",
                encoding="utf-8",
            )
            write_karaoke_ass([(0.0, 0.8, "Hello.")], srt.with_suffix(".ass"))
            plan = ProductionPlan("Caption Smoke", [Beat("calm landscape", "Hello.")])
            output = FilmBuilder(root, ffmpeg=ffmpeg).build(
                plan,
                root / "render",
                root / "cache",
                provider="none",
                voice_track=voice,
                music=music,
                subtitles=srt,
                burn_subtitles=True,
            )
            self.assertTrue(output.is_file())
            self.assertTrue((output.parent / "mixed-audio.wav").is_file())
            self.assertTrue((output.parent / "Caption Smoke.srt").is_file())

    def test_cli_renders_using_external_voiceover_without_model_download(self):
        try:
            import imageio_ffmpeg
        except ImportError:
            self.skipTest("imageio-ffmpeg is not installed")
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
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
            self.assertTrue((root / "output" / "CLI-Smoke" / "storyboard.html").is_file())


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
        self.assertIn(b"Your ideas, shaped into a story worth watching.", content)
        self.assertNotIn(b'id="pixabay-key"', content)
        self.assertIn(b'rel="icon"', content)
        status, content_type, content = self.request("GET", "/favicon.svg")
        self.assertEqual(status, 200)
        self.assertEqual(content_type, "image/svg+xml")
        self.assertIn(b"<svg", content)
        status, _, content = self.request("GET", "/project/example_manuscript.txt")
        self.assertEqual(status, 200)
        self.assertIn(b"[SHOT:", content)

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

    def test_api_config_lists_installed_local_voice_models(self):
        status, _, content = self.request("GET", "/api/config")
        self.assertEqual(status, 200)
        self.assertIn(b'"rvc_models"', content)
        config = json.loads(content)
        self.assertIn("providers", config)
        self.assertFalse(any("key" in key.casefold() for key in config))
        self.assertNotIn("api_key", content.decode("utf-8").casefold())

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

    def test_hindi_render_passes_language_and_voice_to_cli(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            captured_commands = []
            started = threading.Event()

            def capture_command(_job_id, command, _environment):
                captured_commands.append(command)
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
                    "captions": False,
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
