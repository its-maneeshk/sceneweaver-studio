# SceneWeaver on Google Colab

These notebooks clone the repository and run the complete SceneWeaver CLI in a
Colab runtime. They are separate from the Wan/LTX notebook, which generates
silent visual clips only.

| Workflow | Notebook |
| --- | --- |
| One Hindi video using uploaded background footage and optional music | [Open the single-video notebook in Colab](https://colab.research.google.com/github/its-maneeshk/sceneweaver-studio/blob/main/notebooks/sceneweaver_colab_hindi_video.ipynb) |
| Several Hindi videos, each with its own script, footage, and music | [Open the batch notebook in Colab](https://colab.research.google.com/github/its-maneeshk/sceneweaver-studio/blob/main/notebooks/sceneweaver_colab_batch_hindi.ipynb) |
| Generate Wan/LTX scene clips for manual import | [Cloud video guide](CLOUD_VIDEO.md) |

## What the notebooks do

The workflows install the project, synthesize Hindi narration with a selected
Kokoro Hindi voice, optionally convert that narration with an RVC voice model,
fit uploaded video clips to the narration scenes, mix optional background
music, create Hindi captions, and render the final MP4. The video files are
visuals only: their original audio is not retained. Upload a separate music
file if you want a background audio bed.

The single-video notebook accepts one background video and reuses it for every
scene, or accepts one video per `[SHOT: ...]` beat. The batch notebook reads
one scenario per Google Drive folder and writes finished videos to Drive.
Google Colab storage is temporary, so the batch workflow uses Drive for inputs
and outputs.

## Mild and strong RVC settings

RVC conversion is optional. The notebooks do not download or bundle voice
models; supply a `.pth` model you are authorized to use and, when available,
its matching `.index` file. Choose **mild** or **strong** to set the RVC index
influence to 0.35 or 0.80. These are starting points, not a guarantee of
perceived conversion strength: the effect depends on the model, and the index
setting has little or no effect if no matching `.index` file is available.
Choose `none` to keep the Kokoro voice without RVC conversion.

Colab GPU assignment, RAM, session duration, storage, and package compatibility
vary. RVC installation is optional and its upstream package may not support
every Colab runtime. The notebooks report errors rather than silently skipping
requested conversion. Keep valuable uploads and outputs in Drive.

## Batch folder layout

Create a folder such as `MyDrive/SceneWeaver/scenarios/` and add a subfolder
for every video. Each scenario folder needs a UTF-8 `script.txt` and either a
single `background.mp4` or a `scenes/` folder containing one video per
`[SHOT: ...]` beat. An optional `music` file can be named `music.mp3`,
`music.wav`, or another supported audio format.

```text
MyDrive/SceneWeaver/
├── scenarios/
│   ├── travel/
│   │   ├── script.txt
│   │   ├── background.mp4
│   │   └── music.mp3
│   └── garden/
│       ├── script.txt
│       ├── scenes/
│       │   ├── scene-001.mp4
│       │   └── scene-002.mp4
│       └── music.wav
├── rvc-models/
│   ├── hindi-voice.pth
│   └── hindi-voice.index
└── output/
```

In the batch notebook, set `DRIVE_ROOT`, the RVC profile, and (if needed) the
RVC model name in its configuration cell. To choose different conversion
profiles per project, edit `SCENARIO_RVC_PROFILES`, for example:

```python
SCENARIO_RVC_PROFILES = {"travel": "mild", "garden": "strong"}
```

For general CLI setup and model notes, see [INSTALL.md](INSTALL.md) and
[FEATURES.md](FEATURES.md).
