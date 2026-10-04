# GenAI Assignment #1 — Plan & Checklist (final status)

Source: `docs/GenAI_Assignment#1.pdf`. [x] done, [ ] open (owner in brackets). All weights come from real training runs.

## Decisions taken with the user
- Training on Kaggle (T4 GPU): the local RTX 3050 crashed with CUDA illegal-memory errors under torch 2.11/Python 3.14 even for a trivial autoencoder.
- MLflow (SQLite) for tracking; Optuna for every task; PyTorch; Docker Desktop + MiKTeX installed on the PC.
- Task 1 was run twice (run A: K in {8..64}; run B: K in {16..128}, 60 epochs); run B is deployed.

## Checklist
- [x] Data prep, runtime corruptions, deterministic val/test manifests, 80/20 split (seed 42)
- [x] Task 1 universal DAE (Optuna, MLflow, test eval by corruption x severity, 12 examples, 4 failures, ONNX)
- [x] Task 2 classifier (balanced batches, Optuna, P/R/F1, confusion) + 3 specialists + oracle/predicted routing + ONNX
- [x] Task 3 soft MoE (gate/experts from Task 2, warm-up + joint, balance loss, Optuna, gate analysis, ONNX)
- [x] Task 4 style-conditioned cGAN (FS2K split, paired aug, Optuna, separate loss logging, fixed-sample grids, ONNX; both checkpoints evaluated)
- [x] FastAPI backend (health, universal, hard, soft, sketch) + tests (15 pass); data-pipeline tests (10 pass)
- [x] React + Tailwind frontend, Dockerfiles, docker-compose; verified with real models (all endpoints HTTP 200)
- [x] Stitch design (user) + UI aligned to it
- [x] IEEE LaTeX report (`report/main.tex`, compiles with MiKTeX) with generated tables, figures, failure cases, AI-use appendix
- [x] ONNX models tracked with Git LFS; README with run instructions; local git history
- [ ] Push to GitHub and put the URL in the report [user: provide remote]
- [ ] Record the 5-7 min demo and upload to YouTube; put the link in the report [user; script in docs/demo_video_script.md]
- [ ] Final read-through of the report; confirm extra AI tools used; verify the FS2K reference details [user]
