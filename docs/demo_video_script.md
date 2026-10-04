# Demo video script (target 6 min; upload to YouTube, put only the link in the report)

Record the screen + voice. Everything below is required by the assignment.

| Time | Show | Say |
|---|---|---|
| 0:00-0:30 | Terminal in the repo: `docker compose down` then `docker compose up --build` (cut the wait with a title card). Open http://localhost:8080. Show `/api/health` = status ok with 7 models. | What the project is, 4 tasks, one app. |
| 0:30-1:30 | **Universal Restoration**: upload a *new* image (not a sample). Run Salt&pepper high, Blur medium, Occlusion high. Point at clean / input / restored / error map, corruption settings, inference ms. Click **Download** on the restored image. Tick "already corrupted" and upload a corrupted image. | Runtime corruption, one shared autoencoder, honest limits (blur gets worse in PSNR). |
| 1:30-2:30 | **Hard-Routed Restoration**: run the three corruptions + None(clean). Show the four classifier probabilities, predicted corruption, selected expert, identity bypass for clean. | Classifier 98.9 %, oracle vs predicted routing. |
| 2:30-3:30 | **Soft MoE**: same image at Low and High severity; show the weights moving (identity share on low severity). Mention the heatmap figure from the report. | Soft weights, no collapse, hedging on mild corruption. |
| 3:30-4:40 | **Face-to-Sketch**: upload a photo, then **webcam capture**; generate Style 1/2/3 for the same photo; show side-by-side and click **Download**. | cGAN, style embedding in G and D. |
| 4:40-5:40 | **Experiment tracking**: `mlflow ui --backend-store-uri sqlite:///results/tasks123/mlflow.db` (and the Task 4 db) at http://localhost:5000: show experiments, an Optuna trial list, a final run's curves and artifacts (figures, ONNX). Quickly show `results/` ONNX parity JSONs. | Optuna + MLflow records. |
| 5:40-6:00 | GitHub repo page / README, close. | Wrap-up. |

Tips: use a fresh unseen image for every task, keep the browser at 100 % zoom, and keep cursor movement slow.
