# GenAI Assignment 1 — Image Restoration (Tasks 1–3) & Style-Conditioned Face-to-Sketch cGAN (Task 4)

| Task | System | Workspace in the app |
|---|---|---|
| 1 | Universal multi-corruption denoising autoencoder (bottleneck, no skips) | Universal Restoration |
| 2 | 4-class corruption classifier + 3 specialist autoencoders (hard routing, identity bypass for clean) | Hard-Routed Restoration |
| 3 | Jointly fine-tuned soft mixture-of-experts (gate initialised from the Task-2 classifier, experts from the specialists) | Soft Mixture-of-Experts Restoration |
| 4 | U-Net + PatchGAN cGAN with learned style embedding on FS2K | Face-to-Sketch Generator |

All models were **trained from scratch by the code in this repository** (no downloaded or hand-written weights). Hyper-parameters were
chosen with Optuna; runs/metrics/figures are tracked with MLflow.

## Repository layout
```
src/common.py                  data prep, runtime corruptions, deterministic manifests, models, SSIM, ONNX helper
src/restoration_pipeline.py    Tasks 1-3: Optuna -> final training -> test evaluation -> figures -> ONNX (stages t1,t2cls,t2spec,t3)
src/task4_gan.py               Task 4: Optuna -> final training -> ONNX
scripts/prepare_fs2k.py        packs FS2K pairs (128x128) into one npz
scripts/make_kaggle_nb*.py     builds the Kaggle notebooks in kaggle/
app/backend                    FastAPI + onnxruntime        (Dockerfile, tests)
app/frontend                   React + Tailwind (Vite)      (Dockerfile, nginx.conf)
docker-compose.yml             starts the whole application
models/                        put the trained *.onnx files here (not committed - see below)
results/                       exported metrics, manifests, figures, Optuna tables, MLflow DBs
```

## 1. Run the application (Docker)
Requirements: Docker Desktop / Docker Engine with Compose v2.
```bash
git clone <repo-url> && cd <repo>
# put the 8 ONNX files into ./models  (download link: see MODELS section below)
docker compose up --build
# open http://localhost:8080
```
Expected files in `models/`: `universal_dae.onnx classifier.onnx expert_salt_pepper.onnx expert_blur.onnx expert_occlusion.onnx soft_moe.onnx generator.onnx`.
`GET http://localhost:8080/api/health` lists which model files were found.

### API
`GET /api/health` · `POST /api/restore/universal|hard|soft` (multipart: `file`, `corruption` = none|salt_pepper|blur|occlusion, `severity` = low|medium|high, optional `seed`, `pre_corrupted`) · `POST /api/sketch` (`file`, `style` 0-2).

## 2. Re-create the models (training)
Data: Oxford-IIIT Pet (https://www.robots.ox.ac.uk/~vgg/data/pets/) and FS2K (https://github.com/DengQ-AIGC/FS2K) — datasets are **not** in the repo.
```bash
python -m venv .venv && . .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt                       # CUDA build of torch recommended
# Tasks 1-3
python -c "import sys; sys.path.insert(0,'src'); from common import prepare_pets; prepare_pets('data','data/pets_128.npz')"
python src/restoration_pipeline.py --pets data/pets_128.npz --out out --budget std --stages t1,t2cls,t2spec,t3
# Task 4
python scripts/prepare_fs2k.py docs/FS2K/FS2K data/fs2k_128.npz
python src/task4_gan.py --data data/fs2k_128.npz --out out_gan --trials 12 --trial_epochs 15 --final_epochs 150
```
Our training was executed on Kaggle (GPU T4) using the notebooks in `kaggle/`; ONNX files are written to `out/onnx` and `out_gan/generator.onnx`.
Browse experiment tracking: `mlflow ui --backend-store-uri sqlite:///out/mlflow.db`.

## 3. Local development without Docker
```bash
MODELS_DIR=models uvicorn app.main:app --app-dir app/backend --port 8000
cd app/frontend && npm install && npm run dev      # http://localhost:5173 (proxies /api to :8000)
cd app/backend && MODELS_DIR=../../models pytest -q
```
