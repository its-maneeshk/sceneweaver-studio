# Production guide

## Workflow

1. Prepare a plain-text manuscript with a title and `[SHOT: ...]` directions
   (`[VISUAL: ...]` from existing scripts is also accepted).
2. Preview the production plan before any model download or rendering.
3. Choose narration voice and pace, landscape or vertical output, and a stock
   provider. Optionally point the studio or CLI at a folder of local scene
   visuals.
4. Optionally add background music and word-timed subtitles.
5. Render a project folder containing an MP4, SRT, scene clips, and a media
   manifest.

## Manuscript syntax

```text
TITLE: A short video title

[SHOT: close-up of a seedling by a window]
Narration for this shot. [PAUSE] Then the next sentence.
```

`[SHOT: ...]` or `[VISUAL: ...]` defines a visual beat. Text before the first
shot becomes an opening beat. `[PAUSE]` adds a short gap to the spoken
narration. Markdown formatting and common title/description metadata are
cleaned from narration. The Studio's shot index follows the same scene order;
for long manuscripts, search it by scene number or direction and click a result
to jump to that marker.

## CLI options

```text
python -m sceneweaver.cli MANUSCRIPT
  --output productions
  --cache .sceneweaver-cache
  --no-cache
  --voice af_heart
  --language en|hi|ne
  --pace 1.0
  --vertical
  --preview
  --quality preview|low|medium|high
  --fps 24|30|60
  --threads 0
  --burn-captions
  --caption-style clean|compact
  --no-caption-highlight
  --no-captions
  --narration-only
  --voiceover path/to/applio-converted.wav
  --rvc-model narrator-name
  --rvc-pitch 0
  --rvc-index-rate 0.66
  --music path/to/music.mp3
  --music-volume 0.12
  --visuals-dir path/to/scene-visuals
  --provider auto|pixabay|pexels|pollinations|huggingface|local|none
  --device auto|cpu|cuda
  --whisper-model tiny|base|small|medium|large-v3
```

Whisper word timestamps are grouped into phrase cues of up to six words,
usually 3–6 words across one or two lines. SRT stays standard plain text with
phrase timing. ASS and burned captions keep each phrase on screen while the
active spoken word highlights in yellow (`#FFD400`) over warm-white text,
using a light outline and shadow without a caption box. The Studio setting
"Highlight spoken word" is on by default;
`--no-caption-highlight` disables it. The `--caption-style compact` option
selects a smaller, denser preset; `clean` is the default.
`--no-captions` skips transcription; `--burn-captions` burns the styled ASS
into the MP4 and also retains sidecar subtitle files. Burning is off by
default. Leave it off to keep subtitles as separate SRT/ASS files.
Rendering quality maps to FFmpeg output presets: Preview (480p), Low (720p),
Medium (1080p), and High (4K). The Studio saves these settings with its local
preferences and saved drafts. Frame rate defaults to 30 fps; 24 and 60 fps are
also available. CPU workers defaults to 0, allowing FFmpeg to choose
automatically; a positive value sets the encoder worker count. Higher output
resolutions, frame rates, and worker counts can increase render time or resource
use.

### Shot visual directives

`[SHOT: ...]` describes the scene; local files map to scene numbers and the
selected provider supplies visuals for unmapped scenes. Existing
`[SHOT: type=image; ...]` markers remain accepted and use that same visual
selection behavior. Manim rendering has been removed; old `type=manim` markers
now produce an actionable error and should be changed to a regular
`[SHOT: ...]` marker or `type=image`.

If CUDA is unavailable, missing libraries such as `libcublas.so.12`, or a GPU
error occurs, Whisper retries on CPU; RVC also retries on CPU when CUDA
conversion fails. If CPU Whisper cannot complete, the render continues without
captions and logs a warning.
The stock `auto` mode tries Pixabay before Pexels. If a stock key is missing
or no clip matches, Simple visuals (animated generated scenery) is used instead.
Pollinations and Hugging Face return generated images, which are kept in the
media cache and animated into scene clips locally. These services receive the
scene prompt. If a selected image provider fails, the render stops with an
actionable error rather than silently using Simple visuals. A Pollinations
HTTP 402 is a payment/access rejection, not an ordinary temporary outage; check
the provider's current access requirements or switch to Simple visuals, stock,
or local media. In the Studio,
provider keys can be entered in password fields for one render; they are not
stored in browser preferences. Google Colab is a manual CLI workflow described in
`docs/INSTALL.md`; the local studio does not dispatch full remote render jobs.
Burned subtitles use timed ASS phrase cues with aspect-ratio-specific
resolution and safe margins; the SRT remains available as a sidecar. Shot and
pause manuscript markers are excluded from caption text. Direct RVC conversion
is optional; install the `rvc` extra in a Python environment supported by
`rvc-python`, put `.pth` and matching `.index` voice models under `rvc_models/`,
then select `--rvc-model`. `--rvc-index-rate` controls how strongly the matching
retrieval index influences the converted voice (0 is mild, 1 is strong; default
0.66). This setting has limited effect without a matching `.index` file, and
the best value depends on the voice model.
For the Applio round trip, run once with `--narration-only`, convert the
resulting narration WAV externally, then render the converted audio with
`--voiceover path/to/converted.wav`.

## Narration languages

The local Kokoro model can generate English (`--language en`) and Hindi
(`--language hi`) narration. Hindi voices include `hf_alpha`, `hf_beta`,
`hm_omega`, and `hm_psi`. Nepali (`--language ne`) is available when you provide
a Nepali narration WAV using `--voiceover`; the bundled Kokoro model does not
include a Nepali voice. The language option selects speech synthesis, not
translation, so write the manuscript in the selected language. English defaults
to `af_heart`, Kokoro's highest-rated English voice. Narration is synthesized
as complete pause-delimited phrases rather than resetting for every sentence.
Continuous prosody is enabled when the installed model export supports timing
outputs; older model files remain usable with standard phrase synthesis.
Hindi narration uses sentence-sized synthesis batches rather than continuous
windows, while retaining the Hindi voice and phonemizer settings.
The selected language is also passed to Whisper for captions, reducing Hindi
speech being auto-detected as Urdu. Hindi transcription also receives a prompt
to write Hindi in Devanagari and preserve English names in Latin script. This
guidance improves script selection but cannot guarantee perfect recognition;
review the SRT before publishing.
The bundled local Hindi Kokoro voices may sound synthetic, especially around
English names or acronyms. For polished Hindi narration, provide a clean Hindi
WAV through `--voiceover` or the Studio's existing narration WAV field. Write
acronyms phonetically in Devanagari when relying on local synthesis.

## Local visuals and timing

The studio's local media folder field and CLI `--visuals-dir` accept image and
video files. For direct shot mapping, name every supported media file
`scene-<number>.<extension>`, such as `scene-007.mp4` or `scene-009.png`.
Numbers are one-based manuscript scene positions, duplicate numbers and numbers
past the manuscript's scene count are rejected, and gaps are allowed: an
unmapped scene uses its selected visual provider or fallback. A local video or
image can therefore be assigned directly to a `type=image` shot while unmapped
scenes use the selected provider.

Do not mix numbered and unnumbered supported media in the same folder. When
there are no numbered files, unnumbered files retain legacy sequential
assignment in natural filename order starting at scene 1. Text before the
first `[SHOT: ...]` marker becomes an opening scene and counts as scene 1;
otherwise each marker starts the next scene. Local files take priority for
their assigned scene; unmapped scenes use the selected visual provider.

Still images are held for their scene's voiced duration. Short videos are
slowed/stretch-extended with clean frame cloning so they fill
the scene instead of repeating tightly; long videos are trimmed. The storyboard
preview estimates voice duration from word count and pause markers and flags
expected stretching or trimming; actual synthesized per-scene durations are used
during rendering. The media manifest records source duration, voice duration,
and fit mode.
For cloud-generated text-to-video clips, the
[Wan/LTX Colab guide](CLOUD_VIDEO.md) describes the manual process: generate
one numbered clip per `[SHOT: ...]`, download the clips, then point
`--visuals-dir` or the Studio's Local media folder at them. The studio does not
submit remote model jobs; missing local clips retain the selected provider or
Simple visuals fallback behavior. The Studio can stop an active render and
delete completed project folders without removing the shared media cache.

The studio reports elapsed time and a live, stage-weighted ETA for voicing,
Whisper transcription, footage, and muxing. Completed production files,
including the storyboard/production plan, narration WAV, subtitles, manifest,
and MP4, are available in the Finished files dock.

For complete Colab renders using your own Hindi narration script, video
backgrounds, and music, see the [Colab workflows](COLAB_WORKFLOWS.md).

## Outputs

Each title gets its own directory below the output root:

```text
productions/
└── The-Quiet-Power-of-Small-Habits/
    ├── The Quiet Power of Small Habits.mp4
    ├── The Quiet Power of Small Habits.srt
    ├── The Quiet Power of Small Habits.ass (if captions are burned)
    ├── production-plan.html
    ├── media_manifest.json
    └── scenes/
```

The SRT is created unless `--no-captions` is set. Pixabay/Pexels downloaded
clips and deterministic narration WAVs are reused from the cache directory.
The media manifest lists whether each beat used generated scenery or a
provider asset. Review stock-media attribution and provider licensing before
publishing.

After a successful render, generated narration/conversion WAVs and temporary
audio-mix, picture-track, and timeline files are removed; failed renders keep
their intermediates for diagnostics. User-supplied voiceover files are never
deleted, and `--narration-only` keeps its WAV output. Scene clips and manifests
remain available for reuse and attribution. The MP4 contains AAC audio; no
separate MP3 is generated.

The CLI also accepts the prior project's familiar option aliases, including
`--outdir`, `--speed`, `--shorts`, `--media-provider`, `--cache-dir`,
`--voiceover-only`, and `--finish-audio`. `--no-cache` specifically regenerates
the narration WAV; downloaded media and scene renders may still use their cache.
