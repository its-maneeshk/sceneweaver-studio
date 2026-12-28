# Cloud-assisted AI video clips

## What runs where

SceneWeaver does not submit or resume cloud rendering jobs. The local studio
continues to synthesize narration, transcribe captions, mix audio, apply its
scene manifest/cache, and assemble the final MP4. For text-to-video generation,
run the provided notebook separately on a Colab GPU, then import its numbered
MP4 clips as local scene media.

For a complete Hindi narration render from your own video and background music,
use the separate [Colab workflows](COLAB_WORKFLOWS.md); this notebook only
generates silent Wan/LTX visual clips.

Use Google Colab (or another GPU notebook/worker you control) when you need
high-quality animated visuals from shot directions and the local computer is
constrained. The notebook supports:

- **Wan 2.1 T2V 1.3B** as its default model. The model card reports about 8.19
  GB VRAM under its recommended configuration.
- **LTX-Video** as an alternative. The Diffusers guide estimates about 10 GB
  VRAM for its example pipeline.

These are substantial models, not guaranteed to fit every free GPU. Free
Colab GPU assignment, inference quotas, runtime duration, download speed, and
temporary storage vary. A paid tier is not required by SceneWeaver, but free
compute is not guaranteed. Read and follow each model card's license and
access terms before generating or publishing clips.

The existing **Hugging Face** and **Pollinations.ai** visual providers generate
per-scene images, not video clips. Pixabay/Pexels search for stock video.
Local animated scenes are the lightest fallback and remain available offline.

## Run the Colab notebook

1. Open [`notebooks/sceneweaver_cloud_video.ipynb`](../notebooks/sceneweaver_cloud_video.ipynb)
   in Colab using **File → Upload notebook**, or open the hosted repository
   version:
   [Open SceneWeaver cloud video notebook in Colab](https://colab.research.google.com/github/its-maneeshk/sceneweaver-studio/blob/main/notebooks/sceneweaver_cloud_video.ipynb).
2. Select **Runtime → Change runtime type → T4 GPU** (or another available
   GPU). Check the GPU information cell; stop if CUDA is unavailable.
3. Run the install/setup cells. The notebook installs Diffusers and related
   open-source packages and checks out the SceneWeaver manuscript parser.
4. Upload a UTF-8 `.txt` manuscript. Confirm the printed scene list, then keep
   `MODEL_FAMILY = "wan"` or change it to `"ltx"` in the model cell. Run the
   model-loading and generation cells. The first run downloads large model
   weights and may take a while.
5. Download and extract `sceneweaver-cloud-clips.zip` on the computer running
   SceneWeaver. If you need to keep intermediate outputs across a Colab reset,
   save `OUTPUT_DIR` to mounted Drive storage before generating; `/content` is
   temporary.

Example faceless explainer manuscript:

```text
TITLE: Why Small Gardens Matter

[SHOT: overhead view of a single seed being placed in dark soil]
A small garden can turn unused space into a source of fresh food.

[SHOT: time-lapse style close view of green shoots reaching for sunlight]
Plants capture sunlight and grow through a steady cycle of water and care.

[SHOT: neighbors sharing vegetables at a community table, no visible logos]
Shared gardens can also bring neighbors together around a practical goal.
```

The notebook applies a shared visual-style phrase and repeatable seed sequence
to help the shots feel related. Separate generations cannot guarantee exact
character, object, or scene continuity. Inspect the clips and regenerate or edit
in your preferred workflow if they do not fit.

## Import clips into the local Studio

1. Extract the generated clips into a folder, for example
   `D:\Media\Why Small Gardens Matter\`. The expected filenames are
   `scene-001.mp4`, `scene-002.mp4`, and so on. The number is the one-based
   manuscript scene number, so sparse clips such as `scene-007.mp4` map directly
   to scene 7.
2. Start SceneWeaver locally with `python -m sceneweaver.studio_server`.
3. In **Create Video**, import or enter the same manuscript. Set **Local media
   folder** to the extracted folder path. Numbered local files map directly to
   their manuscript scene numbers and take priority over other providers;
   missing scene numbers continue to the selected fallback. Keep all supported
   media in that folder numbered, and do not mix numbered and unnumbered files.
4. Preview the storyboard, choose the local fallback for any missing cloud
   clip, and render. SceneWeaver slows and stretch-extends clips that are shorter
   than the voiced scene instead of tight looping, and trims clips that are longer.
   Narration, captions, music, manifests,
   cache files, and final MP4 assembly remain local.

The notebook saves each completed clip incrementally and skips existing
scene-*.mp4 files on rerun. Mount Drive and set `OUTPUT_DIR` to a
`MyDrive/sceneweaver-cloud-clips` folder before generation if you need work to
survive Colab resets. Free-tier disconnects, session limits, and quotas may
interrupt generation; completed clips remain available for download.

If Colab generation fails or produces only some clips, leave missing scene
files out of the folder; the chosen stock/image/animated fallback continues to
cover those beats. Cloud clips are manually transferred; the studio does not
upload your manuscript or manage Colab sessions.

## Environment and storage

| Variable | Used for |
| --- | --- |
| `HF_HOME` | Optional Hugging Face model/cache location in Colab or locally. |
| `HF_TOKEN` | Optional Colab Secret for a model whose Hugging Face page requires accepted access. Do not put tokens in notebook source. |
| `HUGGINGFACE_API_KEY` | Local Studio's existing Hugging Face image-inference provider; not needed by default for the notebook's public checkpoints. |
| `PIXABAY_API_KEY`, `PEXELS_API_KEY` | Optional local stock-video search for fallback scenes. Configure them in the shell that launches the Studio. |
| `SCENEWEAVER_MODEL_DIR` | Optional local Kokoro model directory for narration. |

The Studio Settings page reports provider-key presence only; it never exposes
secret values. Pollinations image inference does not require a key but sends
scene prompts to that provider. Do not upload sensitive manuscripts to a cloud
provider unless you are comfortable with its processing and retention terms.

## Troubleshooting

- **No CUDA device:** reconnect with a GPU runtime selected. Colab may not
  allocate one; try again later or use local animated/stock/image visuals.
- **CUDA out of memory:** restart the runtime, use Wan 1.3B, reduce resolution
  and frame count in the notebook, or wait for a larger GPU. CPU offload can
  reduce VRAM pressure but may increase generation time substantially.
- **Model access or download error:** check the model page, accept any access
  terms, set `HF_TOKEN` through Colab Secrets if required, and verify available
  runtime disk space.
- **Colab disconnected or reset:** files in `/content` are temporary. Mount
  Drive and place `OUTPUT_DIR` there before generating, or download completed
  clips before ending the session.
- **Wrong clip assigned to a scene:** make sure each file uses the correct
  one-based name such as `scene-007.mp4` for scene 7. Remove duplicate numbered
  files and unnumbered supported media from a numbered folder.
- **One or more shots have no generated clip:** keep those clips absent so the
  selected fallback can fill the unmatched scenes.

For local installation, narration, stock keys, and CLI options, see
[`INSTALL.md`](INSTALL.md) and [`FEATURES.md`](FEATURES.md).
