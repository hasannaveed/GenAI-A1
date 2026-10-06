# Rubric self-assessment (415 marks)

Prepared against `GenAI_Assignment1_Rubric(New).xlsx`. Scores are **my estimates** from the artefacts in the repository and report, not the TA's. Legend: **Full** = evidence present and I would expect full marks; **Mostly** = present with a small weakness; **Partial** = a real gap. Evidence paths are relative to the repo.

## Summary

| Section | Max | Estimate | Main reason for any loss |
|---|---|---|---|
| Dataset preparation and corruption pipeline | 30 | 29 | none significant |
| Task 1 | 55 | 52 | no skip-connection or fixed-α ablation; discussion limited to what was tested |
| Task 2 | 55 | 54 | — |
| Task 3 | 55 | 53 | mixed corruptions not evaluated |
| Task 4 | 50 | 48 | no LPIPS/FID (optional); GAN quality is modest |
| Application, ONNX, Docker | 55 | 54 | webcam only tested with a fake camera device |
| GitHub and experiment tracking | 25 | 22 | MLflow artefacts (figures/checkpoints) for Tasks 1–3 are not shipped in the repo |
| Technical report | 55 | 51 | related-work depth, a few claims are modest |
| Video | 10 | 10 | — |
| Live evaluation | 20 | depends on you | 5 marks for starting from the repo are covered (tested); 15 marks are your explanation and live change |
| AI-use disclosure | 5 | 5 | — |
| **Total** | **415** | **≈ 378 of the 400 that can be judged from artefacts** (+ up to 15 live) | |

## 1. Dataset preparation and runtime corruption pipeline (30)

| Criterion | Status | Evidence |
|---|---|---|
| Loaded, RGB, 128×128, statistics + samples shown | Full | `src/common.py: prepare_pets, load_pets`; report Fig. "Ten random Oxford-IIIT Pet images" with counts (`report/figs/dataset_pets.png`) |
| 80/20 split seed 42, test untouched, same split across tasks, no overlap shown | Full | `results/tasks123/manifests/split_seed42.json`; `results/split_check.json` (overlap 0, stored split regenerates identically); unit test `tests/test_pipeline.py` |
| Runtime corruption in the data loader, equal-probability conditions, label returned | Full | `RestorationDataset.__getitem__`, `sample_spec`; test `test_equal_probability_of_conditions` |
| Training corruption definitions exact | Full | test `test_training_specs_within_ranges`, `test_occlusion_area_matches_levels` |
| Val/test manifests with type, severity, coordinates, blur settings, seed | Full | `results/tasks123/manifests/{val,test}_manifest.json` (736 and 36,690 entries) |
| Fixed test severities + visual examples of every corruption and severity | Full | `corruption_gallery.png` drawn from the stored test manifest; test `test_manifests_are_deterministic_and_complete` |

## 2. Task 1 (55)

| Criterion | Status | Evidence / gap |
|---|---|---|
| Conv encoder, true bottleneck, conv decoder, not told the corruption | Full | `DAE`; `arch_task1.png` |
| No unrestricted skips; limited skips investigated if used; architecture summary with latent size and parameter count | Mostly | No skips used by design (stated). Parameter table `tables/params.tex` (4.24 M, latent 1,024 values). The *effect of skips* was not measured |
| Loss α·L1 + (1−α)(1−SSIM) | Full | `l1_ssim_loss` |
| Training documented, best checkpoint, curves, convergence/overfitting discussed | Full | Table of settings, `curves_task1_v2.png`, paragraph "Training behaviour…" |
| Optuna covers lr, batch, bottleneck, channels, dropout, α; objective = recon + SSIM; space documented | Full | Sec. V, `stage_t1` |
| Trials, best trial, config, Optuna plots | Full | `tables/optuna.tex`, `optuna_*` figures |
| Results per corruption and per severity (L1, PSNR, SSIM) | Full | `tables/task1_results_v2.tex` |
| ≥ 12 examples with clean/input/output/error map; ≥ 4 failures explained | Full | `task1_v2_examples.png`, `task1_v2_failures.png`, black-background explanation |
| Discussion (hardest corruption, bottleneck, skips, α, limits of one model) | **Partial** | Hardest corruption, α (Optuna importance), bottleneck (confounded) discussed; **skips and fixed-α not ablated** — stated honestly |

## 3. Task 2 (55)

| Criterion | Status | Evidence / gap |
|---|---|---|
| CNN classifier, cross-entropy, auto labels, balanced batches | Full | `Classifier`, balanced via `i % 4`; test `test_balanced_training_classes` |
| Classifier Optuna (lr, batch, channels, dropout, weight decay) | Full | `stage_t2cls`; Sec. V; 10 trials |
| Accuracy, macro P/R/F1, per class | Full | `tables/classifier.tex` |
| Normalised confusion matrix with interpretation | Full | `task2_confusion.png`; low-severity occlusion → clean |
| Three independently trained specialists, architecture + parameter count | Full | `tables/params.tex` (1.91 M each) |
| Shared Optuna search for the specialists | Full | `stage_t2spec`; 8 trials |
| Curves per specialist; per-specialist performance by severity | Full | `curves_spec_*.png`; `tables/hard_oracle.tex` by severity |
| Hard routing correct with identity bypass | Full | `HardRouted` |
| Oracle vs predicted, table by corruption and severity | Full | `hard_oracle.tex`, `hard_predicted.tex` |
| Classifier-error failures with visuals | Full | `task2_misrouting_failures.png` (387 mis-routed, 13.6 dB drop) |
| Comparison with Task 1; when specialists help/fail | Full | text + `comparison_psnr.tex` (routing ≈ universal run B) |

## 4. Task 3 (55)

| Criterion | Status | Evidence / gap |
|---|---|---|
| Gate → four weights with temperature softmax | Full | `SoftMoE` |
| Weighted sum, differentiable, diagram | Full | `arch_task3.png` |
| Initialised from Task 2 (not random) | Full | `fit_moe` copies classifier and specialists |
| Warm-up with frozen experts then unfreeze at smaller lr | Full | `fit_moe` (3 warm-up epochs at 10× lr, then joint) |
| Joint loss; balance loss justified; curves | Full | Sec. IV-C; `curves_task3.png` |
| Optuna covers lr, τ, CE weight, balance weight, reconstruction weighting; pruning/collapse handling | Full | `stage_t3` (prune if a mean weight < 0.03) |
| Trials, best, plots | Full | `optuna.tex`, `optuna_moe_*` |
| Results by type/severity vs Task 1 and Task 2 (oracle, predicted) | Full | `comparison_psnr.tex`, `task3_results.tex` |
| Average weights per type and severity | Full | `tables/moe_weights.tex` |
| Heatmap; dominated and distributed examples | Full | `task3_routing_heatmap.png`, `task3_dominant_examples.png`, `task3_distributed_examples.png` |
| Inactive/dominant experts check; failures and limitations | Mostly | checks reported; failures discussed; **mixed corruptions not evaluated** (stated) |

## 5. Task 4 (50)

| Criterion | Status | Evidence / gap |
|---|---|---|
| FS2K official split; 15 % val stratified, seed 42; test untouched | Full | `results/split_check.json` (54/52/53) |
| 128×128 pairs, identical augmentation, sample pairs | Full | `paired_augment`; `dataset_fs2k.png` |
| U-Net generator with learned style embedding inside the generator | Full | `UNetGenerator` (input + bottleneck concatenation) |
| PatchGAN with photo, style, sketch | Full | `PatchDiscriminator` |
| Losses; summaries with parameter counts | Full | G 29.5 M, D 2.8 M |
| Separate loss logging; fixed validation photos at intervals | Full | `curves_task4.png`, `task4_samples_ep*.png` (16 grids in `results/task4/mlartifacts`) |
| Optuna over G/D lr, batch, base, dropout, embedding dim, λ_L1; shortened trials | Full | `task4_gan.py main`; 12 trials |
| Best trial; retrained full schedule; curves | Full | `optuna_best.json`, 150 epochs |
| Test evaluation overall and per style | Full | `tables/task4_test_both.tex` (L1/SSIM/PSNR; LPIPS/FID optional, not done) |
| Grids for all three styles; failures (artefacts, style confusion, mode collapse) | Mostly | grids and failure cases present; style confusion not quantified |

## 6. Application, ONNX, Docker (55)

| Criterion | Status | Evidence / gap |
|---|---|---|
| Original Stitch design in report; UI follows it; responsive | Mostly | `stitch_1..4.png`; layout, tabs, cards, result panels follow it; Stitch's fake claims (GPU, 1024 px) intentionally not copied; responsive layout verified at 390 px and 768 px |
| One React/Tailwind app with four workspaces | Full | `app/frontend` |
| Universal: upload/sample, corruption, input/restored/settings/time | Full | tested in browser |
| Hard-routed: four probabilities, prediction, expert, image, time | Full | tested |
| Soft MoE: four weights, image, time, strongest contributors highlighted | Full | tested |
| Face-to-sketch: upload or webcam, styles, side-by-side, download | Mostly | webcam path verified only with Chrome's fake camera device, not a physical one |
| FastAPI: validation, preprocessing, ONNX, endpoints returning routing and timing | Full | `app/backend/app/main.py`; 15 tests |
| All models exported to ONNX and used by the backend; files/links | Full | `models/*.onnx` via Git LFS |
| ONNX verified vs PyTorch with differences reported | Full | 1e-7 … 7e-6 in report |
| Dockerfiles + compose, one command | Full | `docker-compose.yml` |
| Clone → models → containers → browser, no VS Code | Full | **tested from a fresh GitHub clone** (stack up in ≈75 s, all endpoints 200) |

## 7. GitHub and experiment tracking (25)

| Criterion | Status | Evidence / gap |
|---|---|---|
| Source, config files, dependency file, prep/train/eval scripts, ONNX export, app, Docker | Full | `src/`, `configs/final_hyperparameters.json`, `requirements.txt`, `scripts/`, `app/` |
| README with instructions; LFS; no datasets/very large models; URL in report | Full | README; LFS for 7 ONNX + 1 checkpoint; datasets git-ignored |
| Optuna studies for all four tasks (scripts and stored results) | Full | `results/*/…_trials.csv`, `…_best.json` |
| MLflow records hyper-parameters, losses, evaluation, **checkpoints and visual outputs** in all tasks | **Partial** | parameters/losses/evaluation are in the three MLflow databases. Figures and ONNX files were logged as MLflow artefacts on Kaggle, but the artefact folders for Tasks 1–3 were not downloaded (only for Task 4's sample grids), and checkpoints were not logged as MLflow artefacts |
| Code quality: organised, seeded, config, incremental commits | Mostly | seeds fixed; ≈40 incremental commits; training scripts embedded into Kaggle notebooks by generators |

## 8. Technical report (55)

| Criterion | Status | Evidence / gap |
|---|---|---|
| Abstract covers objective, data, methods, results of all four tasks | Full | `report/main.tex` abstract |
| Introduction and related research; alternatives investigated, credible references | Mostly | 11 references; alternatives table added; related work is concise rather than extensive |
| Methodology reproducible for each task (data, corruption, architecture, losses, training, application) | Mostly | all present with diagrams and parameter/settings table (10 marks) |
| Optuna search design for each task | Full | Sec. V + table + plots |
| Decisions justified; difficulties and how they were resolved | Full | "Difficulties…" section |
| Tables, curves, confusion, routing, grids, error maps, screenshots | Full | 17 pages |
| Every table/figure interpreted; failure cases linked to conclusions | Mostly | interpreted in text; some figures (e.g. Optuna plots) interpreted briefly |
| Conclusions, limitations, future work **per task** | Mostly | per-task future work paragraph and limitations list |
| IEEE format, LaTeX, clear, referenced | Full | `IEEEtran` conference class |

## 9. Video, live evaluation, AI-use (35)

| Criterion | Status | Evidence / gap |
|---|---|---|
| 5–7 min YouTube video, link only in the report | Full | 5:34, https://youtu.be/1x1cN1sYOV8 |
| Shows startup, upload, runtime corruption, universal, hard, soft weights, sketch, download, tracking | Full | all shown (webcam is not on the rubric's list) |
| App starts from the submitted repo and processes unseen images in all four workspaces | Full | fresh-clone test; unseen test images used in the video |
| Justify architecture and decisions; interpret results | **You** (10) | `docs/EXPLAINER.md` Parts C–D, I |
| Modify implementation/settings live and explain | **You** (5) | `docs/EXPLAINER.md` Part H3 — τ re-export tool, severity dict, model path |
| AI-use appendix: tools, tasks, verification, reused material | Full | report appendix |

## Remaining gaps, ranked by marks at stake (and cost to close)

1. **MLflow visual outputs/checkpoints for Tasks 1–3 (≈ 1–2 marks).** Fix: re-bundle `out/mlartifacts` from the finished Kaggle notebook outputs and place them in `results/`; or log checkpoints to MLflow in a rerun. ≈ 20 min.
2. **Skip-connection and fixed-α ablations (≈ 1–2 marks).** Fix: two short Kaggle runs (≈ 20 min each) and a paragraph. Only worth it if time allows.
3. **Style-confusion quantification / LPIPS (≈ 1 mark).** Optional per the rubric.
4. **Webcam on a real camera (≈ 0.5 mark).** Test it yourself once in the browser.
5. **Related-work depth (≈ 1–2 marks).** More references on restoration, MoE and pix2pix variants.
6. **Operational risk:** GitHub LFS free bandwidth (~1 GB/month) allows only a handful of full clones (≈ 215 MB each). Keep a local copy of `models/` as a backup, or publish the ONNX files as a GitHub Release.
