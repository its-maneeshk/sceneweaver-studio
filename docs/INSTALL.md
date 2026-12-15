# Installation and first run

## Requirements

- Python 3.10 or later (64-bit recommended).
- Internet access for the first optional Kokoro/Whisper model downloads.
- About 1 GB of free storage for speech models; more for generated videos.
- A GPU is optional. CPU synthesis and transcription are supported.
- For roughly 8 GB RAM or integrated-GPU laptops, use `tiny`/`base` Whisper,
  local/stock visuals, and remote image inference instead of heavy local video
  diffusion. Missing CUDA libraries or GPU/VRAM errors fall back to CPU Whisper
  and can disable captions safely if CPU transcription is unavailable.

FFmpeg is supplied through `imageio-ffmpeg`; a system FFmpeg on `PATH` is also
supported.

## Windows PowerShell

From the project directory:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

If PowerShell prevents environment activation, run commands directly with
`.\\.venv\\Scripts\\python.exe` instead.

You can use `setup_windows.bat` to install dependencies and
`start_studio.bat` to launch the local browser studio.

Preview a manuscript without loading speech models:

```powershell
python -m sceneweaver.cli example_manuscript.txt --preview
```

Open the guided local browser studio:

```powershell
python -m sceneweaver.studio_server
```

Alternatively install the app as a package with `python -m pip install -e .`,
then run `sceneweaver-studio`.

## macOS and Linux

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m sceneweaver.cli example_manuscript.txt --preview
python -m sceneweaver.studio_server
```

## API keys

Stock footage is optional. Create provider keys with Pixabay and/or Pexels,
then set them in the current shell. Never commit keys to the project.

PowerShell:

```powershell
$env:PIXABAY_API_KEY = "your-key"
$env:PEXELS_API_KEY = "your-key"
$env:HUGGINGFACE_API_KEY = "your-token"
```

macOS/Linux:

```bash
export PIXABAY_API_KEY="your-key"
export PEXELS_API_KEY="your-key"
export HUGGINGFACE_API_KEY="your-token"
```

Keys can also be entered into the provider-specific password field in Create
Video. The Studio sends a key only to its local loopback server for that render;
it is not written to browser preferences or included in job status responses.
Environment variables remain available for repeat CLI runs. Without stock
credentials, auto/Pixabay/Pexels use Simple visuals (animated backgrounds).
Pollinations.ai does not require a key but does send scene prompts to its service.

## Speech models

On the first full render, Kokoro model files are downloaded into the project
root. Whisper downloads its selected model into the Hugging Face model cache
the first time captions are generated. Keep these files private if redistributing
the project; the model assets have their own licensing terms.

Set `SCENEWEAVER_MODEL_DIR` (or `MODEL_DIR`) to keep the Kokoro files in a
separate persistent folder. Whisper uses the standard Hugging Face cache and
can be redirected with `HF_HOME`.

## Google Colab

For an end-to-end Hindi video using uploaded footage and background music, or
to render several projects from Google Drive, start with the
[SceneWeaver Colab workflows](COLAB_WORKFLOWS.md). Those notebooks clone this
repository, install its dependencies, and provide optional mild/strong RVC
index-influence settings when you supply your own compatible RVC model.

For high-quality text-to-video clips from `[SHOT: ...]` directions, use the
separate [Wan 2.1 / LTX-Video Colab notebook and clip handoff guide](CLOUD_VIDEO.md).
The notebook generates scene clips only; the Studio does not dispatch cloud
jobs. Use Colab when local GPU/RAM is limited, remembering free GPU access and
runtime quotas are not guaranteed. Local narration, captions, and final MP4
assembly continue to run in SceneWeaver.

Clone your hosted repository (replace the placeholder with your repository URL)
or upload the project archive into a Colab runtime. Then install dependencies:

```python
!git clone <your-repository-url> /content/SceneWeaver-Studio
%cd /content/SceneWeaver-Studio
%pip install -r requirements.txt
```

Use Colab Secrets for stock keys (do not put keys in notebook cells):

```python
from google.colab import userdata
import os

os.environ["PIXABAY_API_KEY"] = userdata.get("PIXABAY_API_KEY")
os.environ["PEXELS_API_KEY"] = userdata.get("PEXELS_API_KEY")
```

If you only have one provider key, only set that environment variable. Avoid
calling `userdata.get` for a secret that you have not created.

Upload `example_manuscript.txt`, then run:

```python
!python -m sceneweaver.cli example_manuscript.txt --preview --output /content/output
!python -m sceneweaver.cli example_manuscript.txt --output /content/output
```

Colab storage is temporary. Mount Google Drive and point `--output` and
`--cache` into Drive if outputs and narration/stock caches should survive a
runtime restart:

```python
from google.colab import drive
drive.mount("/content/drive")
```

Optionally persist Kokoro weights as well:

```python
import os
os.environ["SCENEWEAVER_MODEL_DIR"] = "/content/drive/MyDrive/SceneWeaver/models"
os.environ["HF_HOME"] = "/content/drive/MyDrive/SceneWeaver/huggingface"
```

```python
!python -m sceneweaver.cli example_manuscript.txt \
    --output /content/drive/MyDrive/SceneWeaver/productions \
    --cache /content/drive/MyDrive/SceneWeaver/cache \
    --device cuda
```

Choose a GPU runtime in Colab before using `--device cuda`; otherwise omit that
option to use automatic CPU selection. Do not run the local web studio exposed
to a public network.

## Optional RVC

RVC libraries have stricter Python and GPU compatibility than the base project.
Follow the upstream `rvc-python` installation guidance for your OS and
interpreter, then add your own model files to `rvc_models/`. RVC is not required
for standard Kokoro video creation. A converted Applio WAV can be used without
installing RVC, with the CLI `--voiceover` option described in the feature guide.
