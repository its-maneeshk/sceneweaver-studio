# Product demo recording

The README demo is a 1280x720 recording of the running local SceneWeaver
Studio. It shows the Home page, script and voice/visual controls, a real
two-scene storyboard preview, the local/cloud comparison, and the Open Source
section. Pollinations is selected but no remote image request is made. No video
render is started, so the UI's real pre-render state remains visible.

The browser capture was made with the VS Code Integrated Browser Playwright
`page.screencast` API. Its complete script and original WebM capture are retained
in the session storage folder. The MP4 is accelerated to 1.5x to fit
the requested 15–20 second runtime; the GIF is encoded at 12 FPS.
The MP4 is 19.92 seconds long, and the 1280x720 GIF is about 7.2 MB.
The Integrated Browser capture includes unused canvas margins; conversion crops
the app viewport and scales it to fill the final 16:9 frame.

The recording script is available at `docs/assets/record-demo.js` and in the
session storage folder. To regenerate from a copy of the session WebM named
`demo.webm` in the repository root:

Start the studio on the script's local URL with
`python -m sceneweaver.studio_server --port 8766 --no-browser`, then run the
script in the VS Code Integrated Browser Playwright session.

```powershell
ffmpeg -i demo.webm -vf "crop=1036:583:0:0,setpts=0.6667*PTS,fps=12,scale=1280:720:flags=lanczos,setsar=1" -c:v libx264 -preset slow -crf 22 -pix_fmt yuv420p -movflags +faststart -an docs/assets/demo.mp4
```

Generate the optimized, looping GIF:

```powershell
ffmpeg -i docs/assets/demo.mp4 -filter_complex "[0:v]fps=12,scale=1280:720:flags=lanczos,split[v0][v1];[v0]palettegen=max_colors=32:stats_mode=diff[p];[v1][p]paletteuse=dither=none:diff_mode=rectangle" -loop 0 docs/assets/demo.gif
```
