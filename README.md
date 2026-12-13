<p align="center">
  <img src="sceneweaver/static/favicon.svg" alt="SceneWeaver Studio product icon" width="96">
</p>

# SceneWeaver Studio

SceneWeaver turns a plain-text manuscript into an MP4 with local narration,
generated or stock footage, optional music, and word-timed subtitles. Use the
guided browser studio or CLI. Rendering and AI inference run on your machine.
First use downloads model assets; optional stock searches contact Pixabay or
Pexels and send the relevant provider your search request and API key.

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

Start with [example_manuscript.txt](example_manuscript.txt). Use `[SHOT: ...]`
for visual direction and `[PAUSE]` for a narration pause. Learn all options and
output details in the [production guide](docs/FEATURES.md).

## Developer guide

See [docs/DEVELOPING.md](docs/DEVELOPING.md) for package layout, local checks,
and contribution/testing expectations.

## License

Copyright (c) 2026 Manish Kumar Patel.

Licensed under [Creative Commons Attribution-NonCommercial 4.0 International](LICENSE)
(CC BY-NC 4.0). Non-commercial use, modification, and sharing are permitted.
Commercial use requires prior written permission or a significant contribution
to this repository.
