"""Loopback-only local browser studio."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import threading
import uuid
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import math
from urllib.parse import unquote
from urllib.parse import urlparse

from .core import interpret_manuscript, write_overview


ROOT = Path(__file__).resolve().parent.parent
STATIC = Path(__file__).resolve().parent
WORK = ROOT / "studio-work"
JOBS: dict[str, dict] = {}
JOBS_LOCK = threading.Lock()


class StudioHandler(BaseHTTPRequestHandler):
    server_version = "SceneWeaverStudio/1.0"

    def log_message(self, format_string, *args):
        print(f"[studio] {self.address_string()} {format_string % args}")

    def _send(self, status: int, content: bytes, content_type: str) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(content)))
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(content)

    def _json(self, status: int, value: dict) -> None:
        self._send(status, json.dumps(value).encode("utf-8"),
                   "application/json; charset=utf-8")

    def _body(self) -> dict:
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError as error:
            raise ValueError("Invalid request length.") from error
        if length <= 0 or length > 2_000_000:
            raise ValueError("Request body must be between 1 byte and 2 MB.")
        try:
            value = json.loads(self.rfile.read(length))
        except (json.JSONDecodeError, UnicodeDecodeError) as error:
            raise ValueError("Request body must be valid JSON.") from error
        if not isinstance(value, dict):
            raise ValueError("Request JSON must be an object.")
        return value

    def do_GET(self):
        route = urlparse(self.path).path
        if route == "/":
            return self._send(
                200, (STATIC / "studio.html").read_bytes(),
                "text/html; charset=utf-8")
        if route == "/favicon.svg":
            return self._send(200, (STATIC / "static" / "favicon.svg").read_bytes(),
                              "image/svg+xml")
        if route.startswith("/docs/"):
            name = unquote(route.removeprefix("/docs/"))
            if name not in {"INSTALL.md", "FEATURES.md", "DEVELOPING.md"}:
                return self._json(404, {"error": "Document not found."})
            document = ROOT / "docs" / name
            return self._send(200, document.read_bytes(),
                              "text/markdown; charset=utf-8")
        if route.startswith("/api/jobs/"):
            parts = route.strip("/").split("/")
            if len(parts) == 4 and parts[3] == "download":
                job_id = parts[2]
                with JOBS_LOCK:
                    job = JOBS.get(job_id)
                    output_path = job.get("output") if job else None
                if not output_path:
                    return self._json(404, {"error": "Completed video not found."})
                output = Path(output_path).resolve()
                allowed_root = (ROOT / "productions").resolve()
                try:
                    output.relative_to(allowed_root)
                except ValueError:
                    return self._json(403, {"error": "Output is outside the project folder."})
                if output.suffix.casefold() != ".mp4" or not output.is_file():
                    return self._json(404, {"error": "Rendered MP4 is not available."})
                self.send_response(200)
                self.send_header("Content-Type", "video/mp4")
                self.send_header("Content-Length", str(output.stat().st_size))
                self.send_header(
                    "Content-Disposition",
                    f'attachment; filename="{output.name.replace(chr(34), "")}"',
                )
                self.send_header("X-Content-Type-Options", "nosniff")
                self.end_headers()
                with output.open("rb") as stream:
                    shutil.copyfileobj(stream, self.wfile)
                return
            if len(parts) != 3:
                return self._json(404, {"error": "Route not found."})
            job_id = parts[2]
            with JOBS_LOCK:
                job = JOBS.get(job_id)
                response = dict(job) if job else None
                if response:
                    response["logs"] = list(response.get("logs", []))
            if not response:
                return self._json(404, {"error": "Job not found."})
            response.pop("process", None)
            return self._json(200, response)
        if route == "/health":
            return self._json(200, {"ok": True, "service": "SceneWeaver"})
        if route == "/api/config":
            models = sorted(
                path.stem for path in (ROOT / "rvc_models").glob("*.pth"))
            return self._json(200, {"rvc_models": models})
        return self._json(404, {"error": "Route not found."})

    def do_POST(self):
        origin = self.headers.get("Origin")
        host = self.headers.get("Host", "")
        if origin:
            expected_hosts = {
                f"127.0.0.1:{self.server.server_port}",
                f"localhost:{self.server.server_port}",
                f"[::1]:{self.server.server_port}",
            }
            parsed_origin = urlparse(origin)
            if (parsed_origin.scheme != "http" or
                    parsed_origin.netloc not in expected_hosts):
                return self._json(403, {"error": "Cross-origin requests are not allowed."})
        if host not in {
            f"127.0.0.1:{self.server.server_port}",
            f"localhost:{self.server.server_port}",
            f"[::1]:{self.server.server_port}",
        }:
            return self._json(403, {"error": "Invalid local Host header."})
        route = urlparse(self.path).path
        try:
            data = self._body()
            text = data.get("script")
            if not isinstance(text, str) or not text.strip():
                raise ValueError("Enter a manuscript before continuing.")
            if route == "/api/preview":
                return self.preview(text)
            if route == "/api/render":
                return self.start_render(data, text)
            return self._json(404, {"error": "Route not found."})
        except (ValueError, OSError) as error:
            return self._json(400, {"error": str(error)})

    def preview(self, text: str):
        plan = interpret_manuscript(text)
        if not plan.beats:
            return self._json(400, {"error": "The manuscript has no narration."})
        words = sum(len(beat.words.split()) for beat in plan.beats)
        WORK.mkdir(parents=True, exist_ok=True)
        preview_path = WORK / f"preview-{uuid.uuid4().hex}.html"
        write_overview(plan, preview_path)
        beats = [
            {"direction": beat.direction, "words": beat.words}
            for beat in plan.beats
        ]
        preview_path.unlink(missing_ok=True)
        try:
            WORK.rmdir()
        except OSError:
            pass
        return self._json(200, {
            "title": plan.title,
            "beats": beats,
            "words": words,
            "minutes": round(words / 150, 1),
        })

    def start_render(self, data: dict, text: str):
        voice = data.get("voice", "af_heart")
        rvc_model = data.get("rvc_model")
        if isinstance(voice, str) and voice.startswith("rvc:"):
            rvc_model = voice.partition(":")[2]
            voice = "af_heart"
        if not isinstance(voice, str) or voice not in {
            "af_heart", "af_bella", "af_nicole", "af_sarah",
            "am_adam", "am_michael", "am_fenrir", "bf_emma", "bm_george",
        }:
            return self._json(400, {"error": "Choose a supported narrator voice."})
        try:
            pace = float(data.get("pace", 1.0))
            volume = float(data.get("music_volume", 0.12))
        except (TypeError, ValueError):
            return self._json(400, {"error": "Pace and music level must be numbers."})
        if not math.isfinite(pace) or not 0.5 <= pace <= 2:
            return self._json(400, {"error": "Pace must be between 0.5 and 2.0."})
        if not math.isfinite(volume) or not 0 <= volume <= 1:
            return self._json(400, {"error": "Music level must be between 0 and 1."})
        provider = data.get("provider", "auto")
        if not isinstance(provider, str) or provider not in {
            "auto", "pixabay", "pexels", "none"
        }:
            return self._json(400, {"error": "Select a supported footage provider."})
        device = data.get("device", "auto")
        if not isinstance(device, str) or device not in {"auto", "cpu", "cuda"}:
            return self._json(400, {"error": "Select auto, CPU, or CUDA."})
        whisper_model = data.get("whisper_model", "base")
        if not isinstance(whisper_model, str) or whisper_model not in {
            "tiny", "base", "small", "medium", "large-v3"
        }:
            return self._json(400, {"error": "Select a supported Whisper model."})
        music = data.get("music", "")
        if not isinstance(music, str):
            return self._json(400, {"error": "Music path must be text."})
        if music and not Path(music).expanduser().is_file():
            return self._json(400, {"error": "The selected music file does not exist."})
        voiceover = data.get("voiceover", "")
        if not isinstance(voiceover, str):
            return self._json(400, {"error": "Voiceover path must be text."})
        if voiceover and not Path(voiceover).expanduser().is_file():
            return self._json(400, {"error": "The selected voiceover WAV does not exist."})
        if rvc_model is not None and (
            not isinstance(rvc_model, str) or
            rvc_model not in {
                path.stem for path in (ROOT / "rvc_models").glob("*.pth")
            }
        ):
            return self._json(400, {"error": "The selected RVC model is not installed."})
        if rvc_model and voiceover:
            return self._json(400, {
                "error": "Choose either an RVC model or an external voiceover WAV."
            })
        try:
            rvc_pitch = int(data.get("rvc_pitch", 0))
        except (TypeError, ValueError):
            return self._json(400, {"error": "RVC pitch must be an integer."})
        if not -24 <= rvc_pitch <= 24:
            return self._json(400, {"error": "RVC pitch must be between -24 and 24."})
        for field in ("pixabay_key", "pexels_key"):
            key = data.get(field, "")
            if not isinstance(key, str) or len(key) > 512:
                return self._json(400, {"error": "Provider keys must be short text values."})
        with JOBS_LOCK:
            if any(job["status"] == "running" for job in JOBS.values()):
                return self._json(409, {"error": "A render is already running."})
        job_id = uuid.uuid4().hex
        WORK.mkdir(parents=True, exist_ok=True)
        manuscript = WORK / f"{job_id}.txt"
        manuscript.write_text(text, encoding="utf-8")
        command = [
            sys.executable, "-u", "-m", "sceneweaver.cli", str(manuscript),
            "--output", str(ROOT / "productions"),
            "--cache", str(ROOT / ".sceneweaver-cache"),
            "--voice", voice,
            "--pace", str(pace),
            "--provider", provider,
            "--device", device,
            "--whisper-model", whisper_model,
            "--music-volume", str(volume),
        ]
        if data.get("vertical"):
            command.append("--vertical")
        if music:
            command.extend(["--music", music])
        if voiceover:
            command.extend(["--voiceover", voiceover])
        if rvc_model:
            command.extend(["--rvc-model", str(rvc_model), "--rvc-pitch", str(rvc_pitch)])
        if not data.get("captions", True):
            command.append("--no-captions")
        if data.get("burn"):
            command.append("--burn-captions")

        with JOBS_LOCK:
            JOBS[job_id] = {
                "id": job_id,
                "status": "running",
                "logs": [],
                "output": None,
                "error": None,
                "process": None,
            }
        environment = os.environ.copy()
        for variable, field in (
            ("PIXABAY_API_KEY", "pixabay_key"),
            ("PEXELS_API_KEY", "pexels_key"),
        ):
            key = data.get(field)
            if isinstance(key, str) and key.strip():
                environment[variable] = key.strip()
        threading.Thread(
            target=self._run_job,
            args=(job_id, command, environment),
            daemon=True,
        ).start()
        return self._json(202, {"id": job_id, "status": "running"})

    @staticmethod
    def _run_job(job_id: str, command: list[str], environment: dict[str, str]):
        try:
            process = subprocess.Popen(
                command,
                cwd=ROOT,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
                bufsize=1,
                env=environment,
            )
            with JOBS_LOCK:
                JOBS[job_id]["process"] = process
            assert process.stdout is not None
            for line in process.stdout:
                with JOBS_LOCK:
                    JOBS[job_id]["logs"].append(line)
                    JOBS[job_id]["logs"] = JOBS[job_id]["logs"][-300:]
            code = process.wait()
            with JOBS_LOCK:
                JOBS[job_id]["status"] = "complete" if code == 0 else "failed"
                if code != 0:
                    JOBS[job_id]["error"] = f"Render exited with status {code}."
                else:
                    logs = "".join(JOBS[job_id]["logs"])
                    for line in logs.splitlines():
                        if line.startswith("Production: "):
                            JOBS[job_id]["output"] = line.removeprefix("Production: ")
        except OSError as error:
            with JOBS_LOCK:
                JOBS[job_id]["status"] = "failed"
                JOBS[job_id]["error"] = str(error)
        finally:
            with JOBS_LOCK:
                for line in JOBS[job_id]["logs"]:
                    if line.startswith("Production: "):
                        JOBS[job_id]["output"] = line.removeprefix("Production: ").strip()
            # The child has consumed its input; avoid accumulating private scripts.
            for path in WORK.glob(f"{job_id}.txt"):
                path.unlink(missing_ok=True)


class StudioServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True


def main(argv: list[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description="Run the local SceneWeaver studio.")
    parser.add_argument("--host", default="127.0.0.1",
                        help="must remain loopback unless secured (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args(argv)
    if args.host not in {"127.0.0.1", "localhost", "::1"}:
        parser.error("The studio only supports loopback binding.")
    server = StudioServer((args.host, args.port), StudioHandler)
    url = f"http://{args.host}:{server.server_port}/"
    print(f"SceneWeaver Studio running at {url}")
    print("This server is local-only. Press Ctrl+C to stop.")
    if not args.no_browser:
        threading.Timer(0.4, webbrowser.open, args=(url,)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping SceneWeaver Studio.")
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
