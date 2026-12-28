<p align="center">
  <img src="sceneweaver/static/favicon.svg" alt="SceneWeaver Studio product icon" width="96">
</p>

# SceneWeaver Studio

SceneWeaver turns a plain-text manuscript into an MP4 with local narration,
scene visuals, optional music, and Whisper-timed phrase captions. Use the
guided browser studio or CLI. Narration, captions, and final video assembly run locally.
Resource-intensive text-to-video generation can be offloaded manually to a
Colab GPU notebook; cloud sessions, free GPU access, and quotas are not
guaranteed. First use downloads model assets; optional stock searches contact
Pixabay or Pexels and send the relevant provider your search request and API key.

<p align="center">
  <img
    src="docs/assets/demo.gif"
    alt="AI Video Production Studio - Product Demo"
    width="100%"
  />
</p>

## Start here

See [installation](docs/INSTALL.md) for Windows, macOS/Linux, and Google Colab
instructions. Install dependencies, then run:

```powershell
python -m sceneweaver.studio_server
```

The studio opens at `http://127.0.0.1:8765/`. It only listens on your computer.
Enter a manuscript, preview scenes, set voice/format/provider/music, and render.
For automated workflows, use the [CLI guide](docs/FEATURES.md).

## Capabilities

- Kokoro ONNX local narration with selectable built-in voices and pace.
- A clear narration-source choice: fast Kokoro synthesis, installed RVC models,
  or an existing WAV for the highest level of naturalness and control.
- Pixabay or Pexels stock search, or generated animated fallback scenes.
- Landscape and vertical 9:16 renders, with optional music ducking.
- Optional Whisper-timed 3–6-word SRT/ASS caption chunks; ASS and burned
  captions can highlight the active spoken word.
- Optional RVC conversion and an Applio WAV handoff workflow.
- HTML scene-plan preview, media manifest, and reusable local media/audio cache.
- Local browser studio with a custom favicon and live render logs.
- Browser studio with Home, Create Video, Projects, Open Source, and Settings
  sections; includes hardware pre-flight and browser-local drafts.
- Visual providers for local animated scenes, Pixabay/Pexels stock, Pollinations.ai,
  and Hugging Face image inference. An optional [Colab notebook](notebooks/sceneweaver_cloud_video.ipynb)
  generates per-shot Wan 2.1 or LTX-Video clips for manual import; the studio
  does not dispatch cloud jobs.
- Colab notebooks for complete Hindi video renders from your own footage and
  music, including a batch workflow for multiple scenarios:
  [Colab guide](docs/COLAB_WORKFLOWS.md).

Start with [example_manuscript.txt](example_manuscript.txt). Use `[SHOT: ...]`
for visual direction and `[PAUSE]` for a narration pause. Learn all options and
output details in the [production guide](docs/FEATURES.md).

## Developer guide

See [docs/DEVELOPING.md](docs/DEVELOPING.md) for package layout, local checks,
and contribution/testing expectations.

## Visual provider and hardware guide

Open **Home** to run the hardware pre-flight check. The check reports CPU
threads, RAM, free disk, GPU/VRAM, battery state, and a practical local-render
classification. For high-quality text-to-video explainers on constrained
hardware, use the manual [Google Colab Wan/LTX workflow](docs/CLOUD_VIDEO.md);
free GPU access is limited and not guaranteed. Local mode remains available for
narration, editing, stock footage, image inference, and lightweight animation.
The studio does not start or manage remote jobs.

In **Create Video**, choose `[SHOT: ...]` directions and `[PAUSE]` markers,
preview the scene plan, select voice and pace, choose landscape or 9:16, and
optionally enable music ducking or Whisper captions. Render to
`productions/<project>/<project>.mp4`; the cache and scene manifests remain under
`.sceneweaver-cache` and `productions/<project>/scenes`.

Local clips are timed to measured or estimated narration duration. Short clips
are motion-slowed and cleanly extended with cloned frames instead of tight
repetition; storyboard cards show clip, narration, and fit timing. On low-RAM
or CPU-only machines, use the `tiny` or `base` Whisper model, local/stock/remote
image visuals, and avoid heavy local diffusion. If CUDA reports missing libraries
such as `libcublas.so.12`, CUDA/VRAM errors, or a CPU-only runtime, Whisper
retries on CPU or safely disables captions while the MP4 continues rendering.

Use **Settings → Clean cache only** to remove `.sceneweaver-cache`, or remove
completed productions older than 30 days with the confirmation-protected
output cleanup action. `--no-cache` regenerates narration for predictable
re-renders; project cache keys also invalidate scene renders for changed timing
and local visual files.

To make AI-generated scene clips in Colab, follow the
[cloud video guide](docs/CLOUD_VIDEO.md), then set **Local media folder** to the
downloaded clips directory. Missing clips continue to use the selected local,
stock, image, or animated fallback.

## License

Copyright (c) 2026 Manish Kumar Patel.

Licensed under [Creative Commons Attribution-NonCommercial 4.0 International](LICENSE)
(CC BY-NC 4.0). Non-commercial use, modification, and sharing are permitted.
Commercial use requires prior written permission or a significant contribution
to this repository.
