# GenAI Assignment #1 — Plan & Checklist

Source: `docs/GenAI_Assignment#1.pdf`. Status legend: [ ] todo, [x] done, [?] blocked on user answer.
All weights come from real training runs. No fabricated/placeholder weights.

## Environment facts (checked 2026-10-04)
- CPU i5-12500H, 31.7 GB RAM, RTX 3050 Laptop GPU (4 GB), 209 GB free disk
- Python 3.14.0; torch 2.11.0 is the CPU-only build; node 22.17; git 2.52
- Docker NOT installed; optuna/mlflow/onnx/onnxruntime/pytorch-msssim not installed
- Data: Oxford-IIIT Pet as .tar.gz (not extracted); FS2K extracted (1058 train + 1046 test = 2104 pairs;
  sketch1=1529, sketch2=98, sketch3=477 files, `style` in anno JSON is 0-indexed)

## Phase 0 — Setup
- [x] git init (local; remote added later)
- [ ] .gitignore (datasets, checkpoints, mlruns, node_modules)
- [?] Python env (venv, CUDA torch for RTX 3050?) + requirements.txt
- [?] Install Docker Desktop (needed for compose deliverable)
- [ ] Repo layout: `src/`, `configs/`, `scripts/`, `notebooks?`, `app/backend`, `app/frontend`, `report/`, `models/`
- [ ] Experiment tracking choice (MLflow vs W&B) [?]

## Phase 1 — Data (Tasks 1–3)
- [ ] Extract Oxford-IIIT Pet; use official trainval.txt as dev set, test.txt as untouched test
- [ ] 80/20 split of trainval, seed 42, saved to a split file reused by Tasks 1–3
- [ ] RGB, resize 128x128
- [ ] Runtime corruption in Dataset (equal prob clean/S&P/blur/occlusion, spec ranges, returns label)
  - S&P p~U(0.02,0.15), black/white 50/50
  - Blur k∈{3,5,7}, sigma~U(0.5,2.5)
  - Occlusion 1–3 black rects, joint area 10–35%
- [ ] Deterministic val manifest + test manifest (type, severity, mask coords, blur settings, seed) as JSON
- [ ] Test manifest: 3 fixed severities per corruption (S&P .03/.08/.15; blur (3,.7)/(5,1.5)/(7,2.5); occlusion 10/20/35% with 1/2/3 rects)
- [ ] Unit tests for corruption ranges, determinism, split disjointness

## Phase 2 — Task 1: Universal DAE
- [ ] Conv encoder → genuine bottleneck → conv decoder (no unrestricted skips; any skip justified/ablated)
- [ ] Loss α·L1 + (1−α)(1−SSIM)
- [ ] Optuna: lr, batch size, bottleneck dim, encoder channels, dropout, α (objective = recon + SSIM on val)
- [ ] Final training, tracking, checkpoints
- [ ] Eval: per-corruption × low/med/high severity (PSNR/SSIM/L1); ≥12 examples (clean/input/output/abs-error), ≥4 failure cases
- [ ] ONNX export + PyTorch parity check

## Phase 3 — Task 2: Classifier + hard routing
- [ ] 4-class CNN, balanced batches, CE loss
- [ ] Optuna: lr, batch size, channel config, dropout, weight decay
- [ ] Metrics: accuracy, macro P/R/F1, per-class, normalized confusion matrix
- [ ] Shared Optuna for specialist arch (lr, bottleneck, channels, batch, L1/SSIM weight)
- [ ] Train 3 specialists independently (S&P, blur, occlusion)
- [ ] Hard-routed inference w/ identity bypass for clean
- [ ] Oracle vs predicted routing eval; discuss classifier-error failures
- [ ] ONNX: classifier + 3 specialists, parity checks

## Phase 4 — Task 3: Soft MoE
- [ ] Gate init from Task 2 classifier; experts from specialists; identity branch; softmax(G/τ)
- [ ] Warm-up (experts frozen, gate only) then joint fine-tune at smaller LR
- [ ] Loss: λ_rec L1 + λ_ssim(1−SSIM) + λ_ce CE + λ_bal balance reg (justify w/ research)
- [ ] Optuna: lr, τ, CE weight, balance weight, recon weighting; pruning for routing collapse
- [ ] Gate analysis: mean weights per corruption×severity, heatmap, dominated/distributed examples, inactive-expert check
- [ ] Whole pipeline → single ONNX + parity check

## Phase 5 — Task 4: Style-conditioned cGAN (FS2K)
- [ ] Official train/test; 15% val of train, stratified by style, seed 42; 128x128 pairs
- [ ] Paired augmentation (identical on photo+sketch)
- [ ] U-Net generator w/ style embedding; PatchGAN discriminator w/ style embedding; BCE-logits + λ_L1·L1
- [ ] Optuna: G/D lr, batch size, base channels, dropout, embed dim, λ_L1 (short trials) → full retrain
- [ ] Log D-real, D-fake, G-adv, G-L1, val metrics separately; fixed val sample grids over time
- [ ] ONNX generator + parity check

## Phase 6 — Application
- [ ] Google Stitch design (USER produces; evidence screenshots for report) [?]
- [ ] FastAPI: /health, /restore/universal, /restore/hard, /restore/soft, /sketch (validation, preprocess, onnxruntime, timing)
- [ ] React + Tailwind: 4 workspaces (Universal Restoration, Hard-Routed Restoration, Soft Mixture-of-Experts Restoration, Face-to-Sketch Generator); upload, corruption selector, webcam, download
- [ ] Dockerfiles + docker-compose.yml (one command start)
- [ ] README with full run instructions, model download notes

## Phase 7 — Deliverables
- [ ] MLflow records of all experiments (+ screenshots for video)
- [ ] IEEE LaTeX report (all required figures/tables/failure cases, AI-use appendix, repo + YouTube links)
- [ ] 5–7 min demo video (USER records, uploads to YouTube)
- [ ] GitHub push (USER supplies remote), Git LFS or download links for models
