<p align="center">
  <img src="sceneweaver/static/favicon.svg" alt="SceneWeaver Studio product icon" width="96">
</p>

# SceneWeaver Studio

SceneWeaver turns a plain-text manuscript into an MP4 with local narration,
generated or stock footage, optional music, and word-timed subtitles. Use the
guided browser studio or CLI. Rendering and AI inference run on your machine.
First use downloads model assets; optional stock searches contact Pixabay or
Pexels and send the relevant provider your search request and API key.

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

- Kokoro ONNX local narration with selectable voice and pace.
- Pixabay or Pexels stock search, or generated animated fallback scenes.
- Landscape and vertical 9:16 renders, with optional music ducking.
- Optional Whisper word-timed SRT captions, including burned-in captions.
- Optional RVC conversion and an Applio WAV handoff workflow.
- HTML scene-plan preview, media manifest, and reusable local media/audio cache.
- Local browser studio with a custom favicon and live render logs.
- Browser studio with Home, Create Video, Projects, Open Source, and Settings
  sections; includes hardware pre-flight and browser-local drafts.
- Visual providers for local animated scenes, Pixabay/Pexels stock, Pollinations.ai,
  and Hugging Face image inference. Full Colab rendering is a separate manual
  CLI workflow; the studio does not dispatch remote render jobs.

Start with [example_manuscript.txt](example_manuscript.txt). Use `[SHOT: ...]`
for visual direction and `[PAUSE]` for a narration pause. Learn all options and
output details in the [production guide](docs/FEATURES.md).

## Developer guide

See [docs/DEVELOPING.md](docs/DEVELOPING.md) for package layout, local checks,
and contribution/testing expectations.

## Visual provider and hardware guide

Open **Home** to run the hardware pre-flight check. The check reports CPU
threads, RAM, free disk, GPU/VRAM, battery state, and a practical local-render
classification. For weak or battery-powered systems, select a stock, lightweight
animated, Pollinations.ai, or Hugging Face visual source; full Colab rendering
is a separate, manually run CLI workflow described in the installation guide.

In **Create Video**, choose `[SHOT: ...]` directions and `[PAUSE]` markers,
preview the scene plan, select voice and pace, choose landscape or 9:16, and
optionally enable music ducking or Whisper captions. Render to
`productions/<project>/<project>.mp4`; the cache and scene manifests remain under
`.sceneweaver-cache` and `productions/<project>/scenes`.

## License

Copyright (c) 2026 Manish Kumar Patel.

Licensed under [Creative Commons Attribution-NonCommercial 4.0 International](LICENSE)
(CC BY-NC 4.0). Non-commercial use, modification, and sharing are permitted.
Commercial use requires prior written permission or a significant contribution
to this repository.
