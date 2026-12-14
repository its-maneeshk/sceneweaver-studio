# Developer guide

## Layout

- `sceneweaver/core.py` parses manuscripts and creates HTML production plans.
- `sceneweaver/speech.py` creates and caches Kokoro narration WAVs.
- `sceneweaver/media.py` searches stock/image providers and caches downloaded
  media assets.
- `sceneweaver/captions.py` groups Whisper word timings into short SRT/ASS
  cues capped at six words, with clean/compact sizing and toggleable
  word-synchronous ASS highlighting.
- `sceneweaver/film.py` builds scenes, mixes music, and encodes the final MP4.
- `sceneweaver/cli.py` exposes command-line production options.
- `sceneweaver/studio_server.py` serves the loopback-only browser workspace.

## Setup for development

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e .
python -m unittest discover -s tests -v
```

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
python -m unittest discover -s tests -v
```

Run the local browser studio with `python -m sceneweaver.studio_server`.
It intentionally binds to `127.0.0.1` only. Do not change that default to
`0.0.0.0` without adding authentication and a deployment security review.

## Design and test expectations

Keep the production plan independent from UI and process concerns. Provider
clients should accept injected network responses in tests; tests must never
depend on real API keys, model downloads, GPU availability, or network access.
Use temporary directories for generated files. For renderer changes, use the
bundled FFmpeg executable and a short generated WAV in a smoke test.

Report external model, provider, and FFmpeg errors instead of claiming a
successful production with missing output.

## Adding visual providers

Add provider dispatch in `sceneweaver/media.py`, keep downloaded assets in the
existing `.sceneweaver-cache` hierarchy, and write attribution/license metadata
when an external provider supplies it. Extend provider validation in
`studio_server.py` and `cli.py`, and keep `film.py` manifests provider-aware.
Provider tests must patch network calls and use temporary cache directories.
