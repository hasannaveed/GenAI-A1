# Demo video (HyperFrames)

The 5-6 minute demo is generated reproducibly from the *real running app*:

1. `script.json` - narration text per scene (spoken by the local Kokoro TTS shipped with HyperFrames).
2. `node make_audio.mjs` - one WAV per sentence + measured durations.
3. `node timeline.mjs` - absolute scene/sentence timings (`timeline.json`).
4. `node record.mjs universal hard soft sketch tracking` - drives the Docker app (http://localhost:8080) and the MLflow UI
   (http://127.0.0.1:5000) in headless Chrome with a visible cursor and records only the browser page (DevTools screencast -> ffmpeg).
   Actions are scheduled to the start of each narrated sentence. Input images are in `assets/` (unseen test images).
5. `node build_composition.mjs` - writes `demo/index.html` (HyperFrames composition: footage, narration, captions, slides, terminal
   replay of real `docker compose` output, results table built from the measured numbers).
6. `cd demo && npx hyperframes lint && npx hyperframes render --fps 30 -o ../demo_video.mp4`

Prerequisites: Node 22, Chrome, ffmpeg, `npm i` in this folder, the app running (`docker compose up -d`), an MLflow UI on port 5000
(`mlflow ui --backend-store-uri sqlite:///results/tasks123/mlflow.db --port 5000`), and `pip install kokoro-onnx soundfile`
with `HYPERFRAMES_PYTHON` pointing at that Python.
The voice is synthetic; replace `audio/*.wav` or mute and add your own voice-over if you prefer.
