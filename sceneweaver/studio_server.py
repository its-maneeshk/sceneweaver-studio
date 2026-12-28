"""Loopback-only local browser studio."""

from __future__ import annotations

import json
import mimetypes
import math
import os
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
import uuid
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import quote, unquote, urlparse

from .core import interpret_manuscript
from .film import (
    IMAGE_EXTENSIONS,
    RENDER_QUALITY_PRESETS,
    SUPPORTED_FRAME_RATES,
    assign_local_visuals,
    visual_duration,
    visual_fit_mode,
)
from .speech import DEFAULT_KOKORO_VOICES, KOKORO_VOICES


ROOT = Path(__file__).resolve().parent.parent
STATIC = Path(__file__).resolve().parent
WORK = ROOT / "studio-work"
JOBS: dict[str, dict] = {}
JOBS_LOCK = threading.Lock()


def hardware_status() -> dict:
    """Return a conservative hardware pre-flight estimate."""
    cpu_threads = os.cpu_count() or 1
    ram_bytes = 0
    if sys.platform.startswith("win"):
        try:
            import ctypes

            class MemoryStatus(ctypes.Structure):
                _fields_ = [
                    ("length", ctypes.c_ulong),
                    ("memory_load", ctypes.c_ulong),
                    ("total_phys", ctypes.c_ulonglong),
                    ("avail_phys", ctypes.c_ulonglong),
                    ("total_page", ctypes.c_ulonglong),
                    ("avail_page", ctypes.c_ulonglong),
                    ("total_virtual", ctypes.c_ulonglong),
                    ("avail_virtual", ctypes.c_ulonglong),
                    ("avail_extended_virtual", ctypes.c_ulonglong),
                ]

            status = MemoryStatus()
            status.length = ctypes.sizeof(status)
            ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status))
            ram_bytes = int(status.total_phys)
        except (AttributeError, OSError):
            pass
    if not ram_bytes:
        try:
            ram_bytes = int(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES"))
        except (AttributeError, OSError, ValueError):
            ram_bytes = 0
    ram_gb = ram_bytes / (1024 ** 3) if ram_bytes else 0
    try:
        disk_bytes = shutil.disk_usage(ROOT).free
    except OSError:
        disk_bytes = 0
    disk_gb = disk_bytes / (1024 ** 3)

    gpu = "Not detected"
    vram_gb = 0.0
    if shutil.which("nvidia-smi"):
        try:
            output = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=name,memory.total",
                 "--format=csv,noheader,nounits"],
                text=True,
                timeout=8,
                stderr=subprocess.DEVNULL,
            ).strip()
            if output:
                gpu_line, _, vram = output.partition(",")
                gpu = gpu_line.strip()
                vram_gb = float(vram.strip()) / 1024 if vram.strip() else 0
        except (OSError, subprocess.SubprocessError, ValueError):
            pass

    on_battery = None
    if sys.platform.startswith("win"):
        try:
            import ctypes

            class PowerStatus(ctypes.Structure):
                _fields_ = [
                    ("ac_line_status", ctypes.c_ubyte),
                    ("battery_flag", ctypes.c_ubyte),
                    ("battery_life_percent", ctypes.c_ubyte),
                    ("system_status_flag", ctypes.c_ubyte),
                    ("battery_life_time", ctypes.c_ulong),
                    ("battery_full_life_time", ctypes.c_ulong),
                ]

            status = PowerStatus()
            if ctypes.windll.kernel32.GetSystemPowerStatus(ctypes.byref(status)):
                on_battery = (
                    status.ac_line_status == 0
                    if status.ac_line_status in {0, 1}
                    else None
                )
        except (AttributeError, OSError):
            pass
    else:
        try:
            import psutil
            battery = psutil.sensors_battery()
            on_battery = (
                battery.power_plugged is False if battery is not None else None
            )
        except (ImportError, AttributeError):
            pass

    if (
        (gpu != "Not detected" and vram_gb >= 6)
        or (ram_gb >= 16 and cpu_threads >= 8 and disk_gb >= 20)
    ):
        classification = "Capable"
        impact = "Standard local and lightweight AI renders should be practical."
    elif ram_gb >= 8 and cpu_threads >= 4 and disk_gb >= 10:
        classification = "Moderate / Slower"
        impact = "Local renders may take longer; use stock or animated fallback for shorter clips."
    else:
        classification = "Weak - May Slow & Heat Up"
        impact = "Local generation may slow the machine and heat the CPU/GPU. Cloud or lighter modes are recommended."
    if on_battery is True:
        impact += " The device appears to be running on battery."
    disk_hint = ""
    if disk_gb < 10:
        disk_hint = " Low disk: clean cache or old productions before rendering."
    elif disk_gb < 20:
        disk_hint = " Keep at least 10–20 GB free for model assets and MP4 exports."
    if ram_gb and ram_gb <= 8:
        impact += " Low-RAM setup: use tiny/base Whisper and local, stock, or remote image inference; avoid heavy local video diffusion."
    if vram_gb and vram_gb == 0:
        impact += " No usable NVIDIA VRAM detected; CPU mode is recommended."
    impact += disk_hint
    return {
        "classification": classification,
        "cpu_threads": cpu_threads,
        "ram_gb": round(ram_gb, 1),
        "disk_gb": round(disk_gb, 1),
        "gpu": gpu,
        "vram_gb": round(vram_gb, 1),
        "on_battery": on_battery,
        "impact": impact,
        "low_ram": bool(ram_gb and ram_gb <= 8),
        "low_disk": disk_gb < 20,
        "cpu_only": not bool(vram_gb),
    }


def directory_size(directory: Path) -> int:
    if not directory.is_dir():
        return 0
    total = 0
    for path in directory.rglob("*"):
        if path.is_file():
            total += path.stat().st_size
    return total


def cleanup_cache(cache: Path) -> int:
    """Delete cache contents while preserving the cache directory itself."""
    if cache.is_symlink():
        raise ValueError("Cache cleanup will not follow a symbolic-link folder.")
    cache = cache.absolute()
    if not cache.is_dir():
        return 0
    removed = 0
    failures = []
    for child in list(cache.iterdir()):
        try:
            if child.is_symlink() or child.is_file():
                size = child.lstat().st_size
                child.unlink()
                removed += size
            elif child.is_dir():
                size = directory_size(child)
                shutil.rmtree(child)
                removed += size
        except OSError:
            failures.append(str(child))
    if failures:
        raise OSError(
            "Could not remove all cache items: " + ", ".join(failures[:5])
        )
    return removed


def cleanup_old_projects(output: Path, older_than_days: int = 30) -> list[str]:
    if output.is_symlink():
        raise ValueError("Output cleanup will not follow a symbolic-link folder.")
    output = output.absolute()
    cutoff = time.time() - max(1, older_than_days) * 24 * 60 * 60
    removed = []
    failures = []
    if not output.is_dir():
        return removed
    for project in list(output.iterdir()):
        if not project.is_dir() or project.is_symlink():
            continue
        try:
            rendered = [
                path for path in project.iterdir()
                if path.is_file() and path.suffix.casefold() == ".mp4"
                and path.name.casefold() != "picture-track.mp4"
            ]
            if rendered and max(path.stat().st_mtime for path in rendered) < cutoff:
                shutil.rmtree(project)
                removed.append(project.name)
        except OSError:
            failures.append(str(project))
    if failures:
        raise OSError(
            "Could not remove all old production folders: "
            + ", ".join(failures[:5])
        )
    return removed


class StudioHandler(BaseHTTPRequestHandler):
    server_version = "SceneWeaverStudio/1.0"

    @staticmethod
    def _reusable_shot(entry: dict) -> str:
        visual_type = entry.get("visual_type", "auto")
        directive = f"type={visual_type}; " if visual_type == "image" else ""
        return (
            f"[SHOT: {directive}{entry.get('direction', 'scene visual')}]\n"
            f"{entry.get('words', '')}".strip()
        )

    @staticmethod
    def _projects() -> list[dict]:
        root = (ROOT / "productions").resolve()
        if not root.is_dir():
            return []
        projects = []
        for candidate in root.iterdir():
            directory = candidate.resolve()
            try:
                directory.relative_to(root)
            except ValueError:
                continue
            if directory.parent != root or not directory.is_dir():
                continue
            videos = sorted(
                (path for path in directory.iterdir()
                 if path.is_file() and path.suffix.casefold() == ".mp4"
                 and path.name.casefold() != "picture-track.mp4"),
                key=lambda path: path.stat().st_mtime,
                reverse=True,
            )
            manifest_path = directory / "media_manifest.json"
            manifest = []
            manifest_error = None
            if manifest_path.is_file():
                try:
                    value = json.loads(manifest_path.read_text(encoding="utf-8"))
                    if isinstance(value, list):
                        manifest = value
                    else:
                        manifest_error = "Media manifest is not a JSON list."
                except (OSError, ValueError):
                    manifest_error = "Media manifest could not be read."
            providers: dict[str, int] = {}
            for entry in manifest:
                if isinstance(entry, dict):
                    provider = str(entry.get("provider", "unknown"))
                    providers[provider] = providers.get(provider, 0) + 1
            files = sorted(
                (path for path in directory.iterdir()
                 if path.is_file() and path.suffix.casefold() in {
                     ".ass", ".html", ".json", ".mp3", ".mp4", ".srt", ".wav"
                 }),
                key=lambda path: path.name.casefold(),
            )
            modified = max(
                [path.stat().st_mtime for path in directory.iterdir()
                 if path.is_file()] or [directory.stat().st_mtime]
            )
            projects.append({
                "title": directory.name,
                "status": "complete" if videos else "draft",
                "modified": modified,
                "scene_count": len(manifest),
                "manifest_error": manifest_error,
                "providers": providers,
                "reusable_script": "\n\n".join([
                    f"TITLE: {directory.name}",
                    *[
                        StudioHandler._reusable_shot(entry)
                        for entry in manifest if isinstance(entry, dict)
                    ],
                ]),
                "videos": [
                    {
                        "name": video.name,
                        "size_bytes": video.stat().st_size,
                        "url": (
                            f"/api/projects/{quote(directory.name)}/files/"
                            f"{quote(video.name)}"
                        ),
                    }
                    for video in videos
                ],
                "files": [
                    {
                        "name": path.name,
                        "size_bytes": path.stat().st_size,
                        "url": (
                            f"/api/projects/{quote(directory.name)}/files/"
                            f"{quote(path.name)}"
                        ),
                    }
                    for path in files
                ],
            })
        return sorted(projects, key=lambda project: project["modified"], reverse=True)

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

    def _stream_file(self, output: Path) -> None:
        with output.open("rb") as stream:
            try:
                shutil.copyfileobj(stream, self.wfile)
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                self.log_message("client disconnected while streaming %s", output.name)
                return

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

    def _validate_local_request(self) -> bool:
        origin = self.headers.get("Origin")
        host = self.headers.get("Host", "")
        expected_hosts = {
            f"127.0.0.1:{self.server.server_port}",
            f"localhost:{self.server.server_port}",
            f"[::1]:{self.server.server_port}",
        }
        if origin:
            parsed_origin = urlparse(origin)
            if (parsed_origin.scheme != "http" or
                    parsed_origin.netloc not in expected_hosts):
                self._json(403, {"error": "Cross-origin requests are not allowed."})
                return False
        if host not in expected_hosts:
            self._json(403, {"error": "Invalid local Host header."})
            return False
        return True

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
            if name not in {
                "INSTALL.md", "FEATURES.md", "DEVELOPING.md", "CLOUD_VIDEO.md"
            }:
                return self._json(404, {"error": "Document not found."})
            document = ROOT / "docs" / name
            return self._send(200, document.read_bytes(),
                              "text/markdown; charset=utf-8")
        if route.startswith("/project/"):
            name = unquote(route.removeprefix("/project/"))
            if name not in {"README.md", "example_manuscript.txt", "LICENSE"}:
                return self._json(404, {"error": "Project reference not found."})
            reference = ROOT / name
            if not reference.is_file():
                return self._json(404, {"error": "Project reference not found."})
            return self._send(200, reference.read_bytes(),
                              "text/plain; charset=utf-8")
        if route == "/api/projects":
            return self._json(200, {"projects": self._projects()})
        if route.startswith("/api/projects/"):
            parts = route.strip("/").split("/")
            if len(parts) != 5 or parts[3] != "files":
                return self._json(404, {"error": "Route not found."})
            project_name = unquote(parts[2])
            filename = unquote(parts[4])
            if Path(project_name).name != project_name or Path(filename).name != filename:
                return self._json(400, {"error": "Invalid project file path."})
            project = (ROOT / "productions" / project_name).resolve()
            allowed_root = (ROOT / "productions").resolve()
            try:
                project.relative_to(allowed_root)
            except ValueError:
                return self._json(403, {"error": "Project is outside the output folder."})
            output = (project / filename).resolve()
            try:
                if output.parent != project:
                    raise ValueError
            except ValueError:
                return self._json(400, {"error": "Invalid project file path."})
            if output.suffix.casefold() not in {
                ".ass", ".html", ".json", ".mp3", ".mp4", ".srt", ".wav"
            } or not output.is_file():
                return self._json(404, {"error": "Project file not found."})
            content_type = mimetypes.guess_type(output.name)[0] or "application/octet-stream"
            self.send_response(200)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(output.stat().st_size))
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self._stream_file(output)
            return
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
                self._stream_file(output)
                return
            if len(parts) == 5 and parts[3] == "files":
                job_id = parts[2]
                filename = unquote(parts[4])
                if Path(filename).name != filename:
                    return self._json(400, {"error": "Invalid output filename."})
                with JOBS_LOCK:
                    job = JOBS.get(job_id)
                    output_path = job.get("output") if job else None
                    status = job.get("status") if job else None
                if status != "complete" or not output_path:
                    return self._json(404, {"error": "Completed output file not found."})
                output_dir = Path(output_path).resolve().parent
                allowed_root = (ROOT / "productions").resolve()
                try:
                    output_dir.relative_to(allowed_root)
                except ValueError:
                    return self._json(403, {"error": "Output is outside the project folder."})
                output = (output_dir / filename).resolve()
                try:
                    if output.parent != output_dir:
                        raise ValueError
                except ValueError:
                    return self._json(400, {"error": "Invalid output filename."})
                if output.suffix.casefold() not in {
                    ".ass", ".html", ".json", ".mp3", ".mp4", ".srt", ".wav"
                } or not output.is_file():
                    return self._json(404, {"error": "Output file is not available."})
                content_type = mimetypes.guess_type(output.name)[0] or "application/octet-stream"
                self.send_response(200)
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(output.stat().st_size))
                self.send_header(
                    "Content-Disposition",
                    f'attachment; filename="{output.name.replace(chr(34), "")}"',
                )
                self.send_header("X-Content-Type-Options", "nosniff")
                self.end_headers()
                self._stream_file(output)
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
            cache = (ROOT / ".sceneweaver-cache").resolve()
            output = (ROOT / "productions").resolve()
            return self._json(200, {
                "rvc_models": models,
                "providers": {
                    "pixabay": bool(os.environ.get("PIXABAY_API_KEY", "").strip()),
                    "pexels": bool(os.environ.get("PEXELS_API_KEY", "").strip()),
                    "huggingface": bool(os.environ.get("HUGGINGFACE_API_KEY", "").strip()),
                },
                "storage": {
                    "output": str(output),
                    "cache": str(cache),
                    "cache_bytes": directory_size(cache),
                    "output_bytes": directory_size(output),
                },
            })
        if route == "/api/system":
            return self._json(200, hardware_status())
        return self._json(404, {"error": "Route not found."})

    def do_POST(self):
        if not self._validate_local_request():
            return
        route = urlparse(self.path).path
        parts = route.strip("/").split("/")
        if len(parts) == 4 and parts[:2] == ["api", "jobs"] and parts[3] == "cancel":
            return self.cancel_job(parts[2])
        try:
            data = self._body()
            if route == "/api/storage/cleanup":
                target = data.get("target", "cache")
                if target == "cache":
                    with JOBS_LOCK:
                        if any(job["status"] == "running" for job in JOBS.values()):
                            return self._json(409, {
                                "error": "Storage cleanup is unavailable while a render is running."
                            })
                        removed = cleanup_cache(ROOT / ".sceneweaver-cache")
                    return self._json(200, {
                        "removed_bytes": removed,
                        "target": "cache",
                    })
                if target == "old-productions":
                    days = data.get("older_than_days", 30)
                    if not isinstance(days, int) or days < 1:
                        raise ValueError("Old-production cleanup requires a positive age.")
                    with JOBS_LOCK:
                        if any(job["status"] == "running" for job in JOBS.values()):
                            return self._json(409, {
                                "error": "Storage cleanup is unavailable while a render is running."
                            })
                        removed = cleanup_old_projects(ROOT / "productions", days)
                    return self._json(200, {
                        "removed_projects": removed,
                        "target": "old-productions",
                    })
                raise ValueError("Choose cache or old-productions cleanup.")
            text = data.get("script")
            if not isinstance(text, str) or not text.strip():
                raise ValueError("Enter a manuscript before continuing.")
            if route == "/api/preview":
                return self.preview(
                    text,
                    data.get("visuals_dir", ""),
                    data.get("pace", 1.0),
                )
            if route == "/api/render":
                return self.start_render(data, text)
            return self._json(404, {"error": "Route not found."})
        except (ValueError, OSError) as error:
            return self._json(400, {"error": str(error)})

    def do_DELETE(self):
        if not self._validate_local_request():
            return
        parts = urlparse(self.path).path.strip("/").split("/")
        if len(parts) != 3 or parts[:2] != ["api", "projects"]:
            return self._json(404, {"error": "Route not found."})
        project_name = unquote(parts[2])
        if (not project_name or project_name in {".", ".."} or
                Path(project_name).name != project_name):
            return self._json(400, {"error": "Invalid project name."})
        allowed_root = (ROOT / "productions").resolve()
        project = allowed_root / project_name
        if project.is_symlink():
            return self._json(403, {"error": "Project folder cannot be a symbolic link."})
        resolved_project = project.resolve()
        if resolved_project.parent != allowed_root:
            return self._json(403, {"error": "Project is outside the output folder."})
        if not resolved_project.is_dir():
            return self._json(404, {"error": "Project folder not found."})
        with JOBS_LOCK:
            if any(job["status"] == "running" for job in JOBS.values()):
                return self._json(409, {
                    "error": "Projects cannot be deleted while a render is running."
                })
            videos = [
                path for path in resolved_project.iterdir()
                if path.is_file() and path.suffix.casefold() == ".mp4"
                and path.name.casefold() != "picture-track.mp4"
            ]
            if not videos:
                return self._json(409, {
                    "error": "Only completed rendered projects can be deleted here."
                })
            try:
                shutil.rmtree(resolved_project)
            except OSError as error:
                return self._json(500, {
                    "error": f"Could not delete project: {error}"
                })
        return self._json(200, {"deleted": project_name})

    def cancel_job(self, job_id: str):
        with JOBS_LOCK:
            job = JOBS.get(job_id)
            if job is None:
                return self._json(404, {"error": "Render job not found."})
            if job["status"] != "running":
                return self._json(409, {"error": "This render is no longer running."})
            job["cancel_requested"] = True
            process = job.get("process")
        if process is not None:
            threading.Thread(
                target=self._stop_job_process,
                args=(job_id, process),
                daemon=True,
            ).start()
        return self._json(202, {"id": job_id, "status": "stopping"})

    @staticmethod
    def _stop_job_process(job_id: str, process: subprocess.Popen) -> None:
        def log_error(message: str) -> None:
            with JOBS_LOCK:
                job = JOBS.get(job_id)
                if job:
                    job["logs"].append(f"[cancel] {message}\n")
                    job["logs"] = job["logs"][-300:]

        if process.poll() is not None:
            return
        try:
            if os.name == "nt":
                process.send_signal(signal.CTRL_BREAK_EVENT)
            else:
                os.killpg(process.pid, signal.SIGTERM)
        except (OSError, ValueError) as error:
            log_error(f"Could not signal the render process group: {error}")
            try:
                process.terminate()
            except OSError as terminate_error:
                log_error(f"Could not terminate the render process: {terminate_error}")
                return
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            try:
                if os.name == "nt":
                    process.kill()
                else:
                    os.killpg(process.pid, signal.SIGKILL)
            except (OSError, ValueError) as error:
                log_error(f"Could not force-stop the render process: {error}")
                return
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                log_error("Render process did not exit after force-stop.")

    def preview(self, text: str, visuals_dir: str = "", pace: float = 1.0):
        plan = interpret_manuscript(text)
        if not plan.beats:
            return self._json(400, {"error": "The manuscript has no narration."})
        if not isinstance(visuals_dir, str):
            return self._json(400, {"error": "Local visuals path must be text."})
        try:
            pace = float(pace)
        except (TypeError, ValueError):
            return self._json(400, {"error": "Pace must be a number."})
        if not math.isfinite(pace) or not 0.5 <= pace <= 2:
            return self._json(400, {"error": "Pace must be between 0.5 and 2.0."})
        visuals = assign_local_visuals(visuals_dir, len(plan.beats))
        beats = []
        total_words = 0
        for index, beat in enumerate(plan.beats):
            speech = re.sub(r"\[PAUSE\]", " ", beat.words, flags=re.I)
            words = len(re.findall(r"\b[\w'-]+\b", speech))
            pause_count = len(re.findall(r"\[PAUSE\]", beat.words, flags=re.I))
            estimated_duration = (
                words * 60 / (150 * pace) + pause_count * 0.42
            )
            local = visuals[index]
            if local:
                visual_source = local.name
            else:
                visual_source = "Selected provider or animated fallback"
            source_duration = visual_duration(local) if local else None
            fit_mode = (
                visual_fit_mode(
                    source_duration,
                    estimated_duration,
                    is_image=local.suffix.casefold() in IMAGE_EXTENSIONS,
                )
                if local else None
            )
            total_words += words
            beats.append({
                "direction": beat.direction,
                "visual_type": beat.visual_type,
                "source_offset": beat.source_offset,
                "visual_source": visual_source,
                "words": beat.words,
                "word_count": words,
                "estimated_duration": round(estimated_duration, 2),
                "local_visual": local.name if local else None,
                "visual_duration": round(source_duration, 2)
                if source_duration is not None else None,
                "visual_fit": fit_mode,
            })
        return self._json(200, {
            "title": plan.title,
            "beats": beats,
            "words": total_words,
            "minutes": round(total_words / (150 * pace), 1),
        })

    def start_render(self, data: dict, text: str):
        try:
            plan = interpret_manuscript(text)
        except ValueError as error:
            return self._json(400, {"error": str(error)})
        language = data.get("language", "en")
        if not isinstance(language, str) or language not in {"en", "hi", "ne"}:
            return self._json(400, {"error": "Choose English, Hindi, or Nepali audio."})
        voice = data.get(
            "voice", DEFAULT_KOKORO_VOICES.get(language, "af_heart"))
        rvc_model = data.get("rvc_model")
        if isinstance(voice, str) and voice.startswith("rvc:"):
            rvc_model = voice.partition(":")[2]
            voice = DEFAULT_KOKORO_VOICES.get(language, "af_heart")
        voice_language = language if language in KOKORO_VOICES else "en"
        if not isinstance(voice, str) or voice not in KOKORO_VOICES[voice_language]:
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
        quality = data.get("quality", "medium")
        if not isinstance(quality, str) or quality not in RENDER_QUALITY_PRESETS:
            return self._json(400, {
                "error": "Choose preview, low, medium, or high render quality."
            })
        fps = data.get("fps", 30)
        if type(fps) is not int or fps not in SUPPORTED_FRAME_RATES:
            return self._json(400, {"error": "Frame rate must be 24, 30, or 60 fps."})
        threads = data.get("threads", 0)
        if type(threads) is not int or threads < 0:
            return self._json(400, {
                "error": "CPU workers must be zero (automatic) or a positive integer."
            })
        provider = data.get("provider", "auto")
        if not isinstance(provider, str) or provider not in {
            "auto", "pixabay", "pexels", "none", "local",
            "pollinations", "huggingface",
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
        caption_style = data.get("caption_style", "clean")
        if not isinstance(caption_style, str) or caption_style not in {
            "clean", "compact",
        }:
            return self._json(400, {"error": "Choose the clean or compact caption style."})
        highlight_active_word = data.get("caption_highlight", True)
        if not isinstance(highlight_active_word, bool):
            return self._json(400, {
                "error": "Caption highlight must be enabled or disabled."
            })
        music = data.get("music", "")
        if not isinstance(music, str):
            return self._json(400, {"error": "Music path must be text."})
        if music and not Path(music).expanduser().is_file():
            return self._json(400, {"error": "The selected music file does not exist."})
        visuals_dir = data.get("visuals_dir", "")
        if not isinstance(visuals_dir, str):
            return self._json(400, {"error": "Local visuals path must be text."})
        if visuals_dir:
            try:
                visuals = assign_local_visuals(visuals_dir, len(plan.beats))
            except (OSError, ValueError) as error:
                return self._json(400, {"error": str(error)})
        else:
            visuals = [None] * len(plan.beats)
        voiceover = data.get("voiceover", "")
        if not isinstance(voiceover, str):
            return self._json(400, {"error": "Voiceover path must be text."})
        if voiceover and not Path(voiceover).expanduser().is_file():
            return self._json(400, {"error": "The selected voiceover WAV does not exist."})
        if language == "ne" and not voiceover:
            return self._json(400, {
                "error": "Kokoro does not include Nepali narration. Select Nepali and provide a narration WAV."
            })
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
        for field in ("pixabay_key", "pexels_key", "huggingface_key"):
            key = data.get(field, "")
            if not isinstance(key, str) or len(key) > 512:
                return self._json(400, {"error": "Provider keys must be short text values."})
        job_id = uuid.uuid4().hex
        manuscript = WORK / f"{job_id}.txt"
        command = [
            sys.executable, "-u", "-m", "sceneweaver.cli", str(manuscript),
            "--output", str(ROOT / "productions"),
            "--cache", str(ROOT / ".sceneweaver-cache"),
            "--voice", voice,
            "--language", language,
            "--pace", str(pace),
            "--provider", provider,
            "--device", device,
            "--whisper-model", whisper_model,
            "--caption-style", caption_style,
            "--music-volume", str(volume),
            "--quality", quality,
            "--fps", str(fps),
            "--threads", str(threads),
        ]
        if visuals_dir:
            command.extend([
                "--visuals-dir",
                str(Path(visuals_dir).expanduser().resolve()),
            ])
        if data.get("vertical"):
            command.append("--vertical")
        if not highlight_active_word:
            command.append("--no-caption-highlight")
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
        if data.get("no_cache"):
            command.append("--no-cache")
        with JOBS_LOCK:
            if any(job["status"] == "running" for job in JOBS.values()):
                return self._json(409, {"error": "A render is already running."})
            JOBS[job_id] = {
                "id": job_id,
                "status": "running",
                "logs": [],
                "output": None,
                "files": [],
                "error": None,
                "process": None,
                "cancel_requested": False,
                "started_at": time.time(),
                "progress": None,
            }
        try:
            WORK.mkdir(parents=True, exist_ok=True)
            manuscript.write_text(text, encoding="utf-8")
        except OSError:
            with JOBS_LOCK:
                JOBS.pop(job_id, None)
            raise
        environment = os.environ.copy()
        environment["SCENEWEAVER_STUDIO_PROGRESS"] = "1"
        for variable, field in (
            ("PIXABAY_API_KEY", "pixabay_key"),
            ("PEXELS_API_KEY", "pexels_key"),
            ("HUGGINGFACE_API_KEY", "huggingface_key"),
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
                creationflags=(
                    subprocess.CREATE_NEW_PROCESS_GROUP if os.name == "nt" else 0
                ),
                start_new_session=os.name != "nt",
            )
            with JOBS_LOCK:
                JOBS[job_id]["process"] = process
                cancel_requested = JOBS[job_id]["cancel_requested"]
            if cancel_requested:
                threading.Thread(
                    target=StudioHandler._stop_job_process,
                    args=(job_id, process),
                    daemon=True,
                ).start()
            assert process.stdout is not None
            with process.stdout:
                for line in process.stdout:
                    if line.startswith("@@progress "):
                        try:
                            event = json.loads(line[len("@@progress "):])
                        except json.JSONDecodeError:
                            event = None
                        if isinstance(event, dict):
                            with JOBS_LOCK:
                                job = JOBS[job_id]
                                job["progress"] = StudioHandler._progress_state(event)
                                job["logs"].append(
                                    StudioHandler._progress_log(event) + "\n")
                                job["logs"] = job["logs"][-300:]
                            continue
                    with JOBS_LOCK:
                        JOBS[job_id]["logs"].append(line)
                        JOBS[job_id]["logs"] = JOBS[job_id]["logs"][-300:]
            code = process.wait()
            with JOBS_LOCK:
                cancelled = JOBS[job_id]["cancel_requested"]
                JOBS[job_id]["status"] = (
                    "cancelled" if cancelled else "complete" if code == 0 else "failed"
                )
                if code != 0 and not cancelled:
                    JOBS[job_id]["error"] = f"Render exited with status {code}."
                else:
                    logs = "".join(JOBS[job_id]["logs"])
                    for line in logs.splitlines():
                        if line.startswith("Production: "):
                            JOBS[job_id]["output"] = line.removeprefix("Production: ")
                    if JOBS[job_id]["output"]:
                        JOBS[job_id]["files"] = StudioHandler._output_files(
                            JOBS[job_id]["output"], job_id)
        except OSError as error:
            with JOBS_LOCK:
                JOBS[job_id]["status"] = "failed"
                JOBS[job_id]["error"] = str(error)
        finally:
            with JOBS_LOCK:
                for line in JOBS[job_id]["logs"]:
                    if line.startswith("Production: "):
                        JOBS[job_id]["output"] = line.removeprefix("Production: ").strip()
                if JOBS[job_id]["status"] == "complete" and JOBS[job_id]["output"]:
                    JOBS[job_id]["files"] = StudioHandler._output_files(
                        JOBS[job_id]["output"], job_id)
            # The child has consumed its input; avoid accumulating private scripts.
            for path in WORK.glob(f"{job_id}.txt"):
                path.unlink(missing_ok=True)

    @staticmethod
    def _progress_state(event: dict) -> dict:
        ranges = {
            "voicing": (0.0, 0.22),
            "converting": (0.22, 0.27),
            "whisper": (0.27, 0.48),
            "mixing": (0.48, 0.52),
            "footage": (0.52, 0.83),
            "assembly": (0.83, 0.86),
            "muxing": (0.86, 1.0),
        }
        start, end = ranges.get(event.get("stage"), (0.0, 0.0))
        fraction = event.get("fraction")
        if not isinstance(fraction, (int, float)):
            fraction = 0.5 if event.get("phase") == "segment" else 0.0
        if event.get("phase") == "segment-start" and event.get("total"):
            fraction = (float(event.get("current", 1)) - 1) / float(event["total"])
        fraction = max(0.0, min(1.0, float(fraction)))
        return {
            **event,
            "fraction": fraction,
            "overall_fraction": round(start + (end - start) * fraction, 4),
        }

    @staticmethod
    def _progress_log(event: dict) -> str:
        labels = {
            "voicing": "Voicing",
            "converting": "Voice conversion",
            "whisper": "Whisper transcription",
            "mixing": "Audio mix",
            "footage": "Footage",
            "assembly": "Timeline assembly",
            "muxing": "Final mux",
        }
        label = labels.get(event.get("stage"), str(event.get("stage", "Progress")))
        current, total = event.get("current"), event.get("total")
        if isinstance(total, (int, float)) and total > 0 and isinstance(current, (int, float)):
            unit = event.get("unit", "")
            position = f" [{current:g}/{total:g}{unit}]"
        elif isinstance(current, (int, float)) and current:
            position = f" · segment {current:g}"
        else:
            position = ""
        elapsed = event.get("elapsed_s")
        timing = f" · {elapsed:.1f}s elapsed" if isinstance(elapsed, (int, float)) else ""
        segment = event.get("segment_seconds")
        if isinstance(segment, (int, float)):
            timing += f" · {segment:.1f}s segment"
        audio_seconds = event.get("audio_seconds")
        if event.get("stage") == "voicing" and isinstance(audio_seconds, (int, float)):
            timing += f" · {audio_seconds:.2f}s audio"
        if event.get("stage") == "footage" and isinstance(audio_seconds, (int, float)):
            timing += f" · {audio_seconds:.2f}s scene"
        return f"[{label}]{position}{timing}"

    @staticmethod
    def _output_files(output_path: str, job_id: str) -> list[dict]:
        output = Path(output_path).resolve()
        allowed_root = (ROOT / "productions").resolve()
        try:
            output.parent.relative_to(allowed_root)
        except ValueError:
            return []
        extensions = {".ass", ".html", ".json", ".mp3", ".mp4", ".srt", ".wav"}
        files = []
        for path in sorted(output.parent.iterdir(), key=lambda item: item.name.casefold()):
            if path.is_file() and path.suffix.casefold() in extensions:
                files.append({
                    "name": path.name,
                    "url": f"/api/jobs/{job_id}/files/{quote(path.name)}",
                })
        return files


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
