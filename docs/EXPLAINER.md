# GenAI Assignment 1 — Explainer & Live-Evaluation Guide

Muhammad Hasan Naveed · 23I-0797 · Repo: https://github.com/hasannaveed/GenAI-A1 · Demo: https://youtu.be/1x1cN1sYOV8

How to use this document: **Part 0 explains everything in plain English** and **Part 0b lists every technology used**; **Part K is the step-by-step guide to running the project and seeing MLflow and all results**. Part A is what to say in 2 minutes. Parts B–F explain every component well enough to defend it. Part G is the number cheat-sheet. Part H is the live-evaluation playbook (start-up, unseen images, live modifications). Part I lists likely questions with accurate answers. Part J lists what **not** to claim. Everything here is taken from the code and results in the repo — if a number is not in Part G, look it up in `results/` before quoting it.

---

# Part 0 — The whole project in plain English

## 0.1 The problem
Pictures get damaged. In this assignment we invented three kinds of damage:

* **Speckles** ("salt-and-pepper noise"): random black and white dots, like TV static.
* **Blur**: the picture is smeared and out of focus.
* **Holes** ("occlusion"): black rectangles cover part of the picture.

The task: build computer programs ("models") that look at a damaged picture and produce a repaired one. The programs are **neural networks** — large collections of numbers that are adjusted ("trained") until they do the job well. A second, separate task teaches a network to **draw a pencil sketch from a photo of a face**, in three different drawing styles.

## 0.2 The four systems, with analogies
1. **Task 1 – the all-round repairer (universal autoencoder).** One repair shop that gets any damaged picture and is *not told* what is wrong with it. Inside, the picture is squeezed through a narrow tube (the "bottleneck") that holds only 1,024 numbers instead of 49,152 pixels, and then rebuilt. Squeezing forces the network to keep only what matters. The tube is the reason it also loses fine texture — the repaired pictures are smooth.
2. **Task 2 – triage nurse plus three specialists (hard routing).** A small "nurse" network looks at the picture and says "this is speckles / blur / holes / clean". The picture is then sent to *one* specialist repairer that was trained only on that kind of damage. Clean pictures skip the specialists entirely and come out unchanged.
3. **Task 3 – nurse who blends advice (soft mixture of experts).** Instead of choosing one specialist, the nurse gives each of four helpers (the three specialists plus "leave it alone") a *share*, for example 70 % blur specialist and 30 % leave-alone, and the output is the blend. The nurse and the specialists were first trained separately (Task 2) and then fine-tuned together, so the blending is learned.
4. **Task 4 – the sketch artist (conditional GAN).** Two networks play a game. The **artist** (generator) draws a sketch from a photo and a chosen style. The **critic** (discriminator) is shown photo-and-sketch pairs and has to say "real drawing" or "fake from the artist". The artist improves by fooling the critic *and* by staying close to the real sketch (the L1 term). "Conditional" means the artist and the critic both also know which of the three styles is wanted.

## 0.3 How training works, simply
1. Take a clean picture from the dataset.
2. **Damage it on the fly** (a fresh random damage every single time, so the network can never memorise — nothing damaged is saved on disk).
3. Ask the network to repair it and compare the result with the original; the difference is the **loss** (the error).
4. Nudge all the network's numbers slightly to reduce the error. Repeat tens of thousands of times.

We never typed in any network numbers by hand: every file in `models/` is the result of this training loop.

## 0.4 Fair testing
* **Train / validation / test.** Pictures are split so that the network is trained on one part, tuned on another (validation) and finally judged on a part it has never seen (test).
* **Fixed test damage.** For validation and test the damage is generated once and stored in a "manifest" (a list that says exactly which damage went on which picture). Every model is judged on exactly the same damaged pictures. The test list has 36,690 damaged pictures (3,669 test images × 10 conditions: clean plus 3 strengths of each of 3 damages).
* **Scores.** **PSNR** (in dB; higher = closer to the original, about 20 dB is rough, 30 dB is good), **SSIM** (0 to 1; do structures and edges match), **L1** (average pixel error; lower is better). Clean images have an "infinite" PSNR, so they are reported separately.

## 0.5 Tuning with Optuna and recording with MLflow
A model has many settings ("hyper-parameters": learning speed, size, how strongly to weight each loss…). Instead of guessing, **Optuna** tries many combinations automatically, learns which look promising, and **stops hopeless trials early** ("pruning"). **MLflow** is the lab notebook: every trial and final run stores its settings and its numbers per epoch so they can be compared later.

## 0.6 From model to web app
* **ONNX** is a neutral file format for trained networks, so the web app can run them without the training software. After every export we check that ONNX and the original give the same numbers (differences around one ten-millionth).
* **FastAPI** (the "kitchen"): receives an uploaded picture, checks it, applies the chosen damage, runs the right model and returns the pictures and numbers.
* **React + Tailwind** (the "dining room"): the web page with four tabs where you click and see results. The look was first designed in **Google Stitch**.
* **Docker Compose** (the "shipping box"): one command starts both parts together on any computer that has Docker, with the models mounted in.

## 0.7 What we actually found
* **Repair quality.** On damaged test pictures the average quality rose from 19.3 dB (damaged) to 21.2 dB (all-round repairer), 21.3 dB (nurse + specialists) and 22.2 dB (blended). The nurse is right 98.9 % of the time.
* **Surprise 1.** The nurse-plus-specialists design is *not* clearly better than one well-trained all-round repairer. Its real benefit is that clean pictures are returned exactly unchanged.
* **Surprise 2.** For blur, all squeezed-tube repairers produce a picture that scores *lower* than the blurry input, because rebuilding loses texture. The blended system does better here because "leave it alone" is one of its choices.
* **Weak spot.** Pictures with black backgrounds: a black hole cannot be told apart from genuine black, so every model invents a grey-beige background.
* **Sketches.** Recognisable faces whose strokes change with the style; dense hair is under-drawn; the model starts overfitting early because only 899 training pairs exist.
* **First attempt was worse.** Our first Task 1 run chose the smallest tube and scored only 20.6 dB, so we widened the search and trained longer (21.3 dB). We report both.

## 0.8 What we did, in order
1. Read the assignment and planned (`PLAN.md`).
2. Wrote the data and damage code and tested it (10 unit tests).
3. Wrote all training code and tested it end-to-end on a tiny CPU run.
4. Found our laptop GPU crashes; moved training to Kaggle's free T4 GPUs (about 2.3 hours in total).
5. Evaluated every model on the fixed test list; produced tables, figures and failure analyses.
6. Built the web app (backend, frontend, Docker) and tested it with the real models (15 API tests).
7. Wrote the IEEE report in LaTeX, recorded the demo video, pushed everything to GitHub.
8. Audited ourselves against the rubric and filled the gaps.

## 0.9 Mini glossary
**Autoencoder**: network that squeezes and rebuilds a picture. **Bottleneck / latent**: the narrow middle. **Skip connection**: a shortcut around the middle (not used). **Classifier**: network that picks a label. **Gate**: the nurse in Task 3. **Temperature τ**: dial that makes the blend more even (high) or more decisive (low). **Epoch**: one pass through the training pictures. **Checkpoint**: saved network state. **GAN**: artist-versus-critic training. **U-Net**: network with shortcuts that suits image-to-image tasks. **PatchGAN**: critic that judges small patches. **Embedding**: learned vector that represents a choice such as a style. **Overfitting**: learning the training pictures instead of the general rule.

---

# Part 0b — Technologies used

| Area | Technology | What it was used for |
|---|---|---|
| Language / ML | **Python** (3.14 locally, 3.11 in the backend container), **PyTorch 2.11** + torchvision | all models, training loops, losses (SSIM written by us) |
| Data / metrics | NumPy, Pillow, **scikit-learn** (splits, classification report), OpenCV (backend blur and error heat-map), matplotlib, seaborn | datasets, corruption, metrics, figures |
| Tuning | **Optuna** (TPE sampler, median pruner) | all four hyper-parameter searches |
| Tracking | **MLflow 3.16** with SQLite stores | runs, parameters, per-epoch metrics, artefacts |
| Deployment format | **ONNX** (opset 17) + **ONNX Runtime 1.20** | export, parity check, backend inference |
| Backend | **FastAPI 0.115**, Uvicorn, python-multipart | REST API, validation, inference service |
| Frontend | **React 18**, **Vite 5**, **Tailwind CSS 3.4**, Node 22 | browser application; webcam via `getUserMedia` |
| Packaging | **Docker** + **Docker Compose**, **nginx 1.27** | one-command deployment, static hosting and `/api` proxy |
| Design | **Google Stitch** | original interface design |
| Training hardware | **Kaggle** notebooks on NVIDIA **T4** GPUs (local RTX 3050 crashed) | all training |
| Code hosting | **Git**, **Git LFS 3.7**, **GitHub** | version history, large model files |
| Report | **LaTeX** (`IEEEtran`), **MiKTeX** | IEEE-format paper |
| Testing | **pytest**, FastAPI TestClient | 10 pipeline tests, 15 API tests |
| Demo video | **HyperFrames 0.8** (HTML → MP4), **Puppeteer-core** + headless Chrome (page recording), **ffmpeg**, **Kokoro-82M** text-to-speech | the 5:34 video |
| AI assistance | **Claude Code** (Anthropic) | coding, debugging, running experiments, writing (disclosed in the report) |

Key papers behind the design choices: denoising autoencoders (Vincent et al. 2008), L1+SSIM loss (Zhao et al. 2017), SSIM (Wang et al. 2004), sparsely-gated MoE (Shazeer et al. 2017), Switch Transformer (Fedus et al. 2022), conditional GAN (Mirza & Osindero 2014), pix2pix (Isola et al. 2017), U-Net (Ronneberger et al. 2015), Optuna (Akiba et al. 2019), Oxford-IIIT Pet (Parkhi et al. 2012), FS2K (Fan et al. 2022).

---

# Part A — The project in two minutes

**What it is.** Four trained generative systems behind one web app.

1. **Task 1 – Universal denoising autoencoder.** One model restores an image that may be clean, salt-and-pepper noisy, blurred or partly masked. It is not told which. Convolutional encoder → small spatial latent (16 channels × 8 × 8 = 1,024 numbers) → convolutional decoder. No skip connections, so the latent is a true bottleneck.
2. **Task 2 – Hard routing.** A 4-class CNN classifier recognises the corruption (clean / salt-and-pepper / blur / occlusion). A routing rule (`argmax`) then sends the image to one of three specialist autoencoders, each trained only on its own corruption. Clean images skip every model (identity bypass).
3. **Task 3 – Soft mixture of experts.** Instead of picking one expert, a gate outputs four weights (identity, three experts) through a temperature softmax, and the output is the weighted sum. The gate is initialised from the Task 2 classifier and the experts from the Task 2 specialists, then everything is fine-tuned jointly with a reconstruction + SSIM + cross-entropy + balance loss.
4. **Task 4 – Face-to-sketch cGAN.** A U-Net generator takes a face photo and a learned style embedding (3 styles) and produces a sketch. A PatchGAN discriminator judges (photo, sketch, style) triples. Trained on FS2K.

**How it is built.** PyTorch for training; Optuna for every hyper-parameter search; MLflow for tracking; everything exported to ONNX and checked against PyTorch; a FastAPI backend runs the ONNX models; a React + Tailwind frontend (designed first in Google Stitch) talks to it; Docker Compose starts everything with one command.

**The honest headline results** (test set, 36,690 corrupted samples = 3,669 test images × 10 conditions): corrupted-image mean PSNR goes from 19.3 dB (input) to 21.2 dB (universal), 21.3 dB (hard routing) and 22.2 dB (soft MoE). The classifier is 98.9 % accurate. The most important scientific finding is that **specialisation added almost nothing over a well-trained universal model**; the soft mixture helped most on blur because its identity branch avoids the quality ceiling of a compressed latent. The cGAN makes recognisable, style-dependent sketches but under-draws dense hair.

---

# Part B — Data and the corruption pipeline (shared by Tasks 1–3)

**Files:** `src/common.py` (`prepare_pets`, `load_pets`, `sample_spec`, `fixed_spec`, `apply_spec`, `make_manifest`, `RestorationDataset`), tests in `tests/test_pipeline.py`.

**Oxford-IIIT Pet.** 3,680 official *trainval* images and 3,669 official *test* images. All are converted to RGB and resized (bicubic, no cropping) to 128×128. The trainval images are split 80/20 with `train_test_split(random_state=42)` into 2,944 train and 736 validation images. The *same* split is used by all three tasks (stored in `results/tasks123/manifests/split_seed42.json`; the check `results/split_check.json` shows zero overlap). The test set is not used until final evaluation.

**Runtime corruption (training).** `RestorationDataset.__getitem__` picks a random training image and calls `sample_spec(random, cond)`. Nothing is saved to disk. Each of the four conditions is chosen with equal probability and fresh parameters are drawn on every load:

| Condition | Training sampling (exactly as the assignment) |
|---|---|
| clean | unchanged |
| salt-and-pepper | p ~ U(0.02, 0.15); chosen pixels become black or white with equal probability (`apply_spec`, a per-pixel mask from a seeded generator) |
| Gaussian blur | kernel k ∈ {3, 5, 7}, σ ~ U(0.5, 2.5) (`torchvision.transforms.functional.gaussian_blur`) |
| occlusion | 1–3 black rectangles with joint area U(10 %, 35 %); rectangles are placed at random and by rejection sampling so they do not overlap (`sample_rects`) |

The dataset returns `(corrupted, clean, class_label, severity)`; the class label is what trains the classifier and the gate. For the classifier the dataset is "balanced": the class is `i % 4` and the batch size is a multiple of four, so **every batch contains exactly the same number of each class**.

**Deterministic validation and test manifests.** `make_manifest` stores, for every entry, the image index, the condition, the severity bin and the full spec (blur settings, rectangle coordinates, random seed). The validation manifest has one random corruption per validation image (736 entries). The test manifest has, for each of the 3,669 test images, the clean image plus three fixed severities of each corruption = 10 entries, so **36,690 entries** (`results/tasks123/manifests/test_manifest.json`). Fixed test levels are exactly: salt-and-pepper 0.03 / 0.08 / 0.15; blur (3, 0.7) / (5, 1.5) / (7, 2.5); occlusion 1 / 2 / 3 rectangles covering 10 / 20 / 35 %. For the continuous validation severities, "low/medium/high" are the three equal parts of the training range.

**Why a manifest?** Results must be repeatable and comparable between models, so every model is evaluated on the identical corrupted images.

---

# Part C — Tasks 1–3 in detail

## C1. Task 1 — Universal denoising autoencoder

**Code:** `DAE` in `src/common.py`; training in `fit_dae` and `stage_t1` in `src/restoration_pipeline.py`.

**Architecture.** Encoder: four stages, each a stride-2 3×3 convolution + BatchNorm + ReLU followed by a stride-1 3×3 convolution + BatchNorm + ReLU, with channels b, 2b, 4b, 8b (b = 48 for the deployed model), so the image shrinks 128 → 64 → 32 → 16 → 8 while channels grow. A 1×1 convolution maps to **K = 16 latent channels** at 8×8 (= 1,024 numbers, 48× fewer than the 49,152 pixel values) followed by `Dropout2d`. The decoder is a 1×1 convolution + BN + ReLU and four transposed convolutions (stride 2) back to 128×128, then a 3×3 convolution and a sigmoid. **There are no skip connections**; the only path from input to output is the latent. 4,238,323 parameters.

**Loss.** `L = α·L1(x, x̂) + (1 − α)·(1 − SSIM(x, x̂))`, with SSIM computed by my own implementation (11×11 Gaussian window, σ = 1.5). α is tuned by Optuna (selected α = 0.73).

**Training.** AdamW (weight decay 1e-5), cosine learning-rate schedule, batch size 16, lr 1.9e-4, 60 epochs for the deployed run. The best checkpoint is stored by the validation objective.

**Optuna.** Search space: lr 1e-4–3e-3 (log), batch ∈ {16, 32, 64}, latent channels ∈ {16, 32, 64, 128}, base channels ∈ {16, 32, 48}, dropout 0–0.3, α 0.5–0.95. The objective is `0.5·L1 + 0.5·(1 − SSIM)` on the validation manifest — deliberately *independent of α* so trials with different α are comparable. 12 trials, 7 completed, 5 pruned (median pruner). Best objective 0.196.

**Two runs (be ready to explain this).** Run A searched latent ∈ {8, 16, 32, 64} with 6 epochs per trial and 40 final epochs; Optuna chose the smallest latent (8) and the result was only 20.55 dB — below the input quality for mild corruptions. I widened the range to {16…128}, used 10 epochs per trial and 60 final epochs (run B): 21.28 dB, SSIM 0.717. Run B is deployed. **The improvement is confounded** (larger latent *and* longer training), so do not claim the bottleneck size alone caused it.

**Results (test).** Clean 21.96 dB; salt-and-pepper 21.89; blur 21.92; occlusion 19.78 (hardest; 18.63 dB at 35 % coverage). Quality is nearly constant across severities because the restored image is limited by the lossy code, not by the corruption.

**Failure cases.** The four worst test cases are images with black or letterboxed backgrounds: a black mask is indistinguishable from a genuinely black region, so the model hallucinates a smooth beige background. A direct consequence of using black masks with a lossy code.

## C2. Task 2 — Classifier, specialists, hard routing

**Classifier (`Classifier`).** Four blocks of (conv-BN-ReLU ×2 + max-pool) with channels c, 2c, 4c, 8c (c = 32), global average pooling, dropout 0.447, linear layer to 4 logits; 1,174,244 parameters. Trained with multiclass cross-entropy, AdamW (lr 6.2e-4, weight decay 2.5e-4), batch 16, 20 epochs, **exactly balanced batches**. Optuna space: lr, batch, base channels ∈ {8, 16, 32}, blocks ∈ {3, 4}, dropout 0–0.5, weight decay 1e-6–1e-2; maximise validation macro-F1; 10 trials (6 complete, 4 pruned).

**Test performance:** accuracy 98.95 %, macro precision 0.978, macro recall 0.988, macro F1 0.983. Salt-and-pepper and blur are recognised essentially perfectly (F1 1.00 and 0.997). The errors: 1.7 % of clean images are called blur, and 2.9 % of occlusion images are called clean — almost all of those are **low-severity occlusion** (one small rectangle; recall 91.4 % versus 99.9–100 % for medium/high).

**Specialists.** Three `DAE`s with the *same architecture* but **independent parameters**, each trained only on its own corruption (clean image as target). One shared Optuna search chose the common architecture: each trial briefly trains all three and averages their validation objective. Selected: latent 64 channels (4,096 numbers), base 32, α = 0.77, lr 2.4e-4; 1,912,707 parameters each; 40 epochs each. 8 trials (4 complete, 4 pruned).

**Hard routing (`HardRouted`).** `r = argmax(p)`. If `r = clean` the input is returned unchanged (identity bypass, no expert runs); otherwise the selected specialist restores it. Two evaluation modes: **oracle routing** (the true label from the manifest picks the expert — measures the specialists) and **predicted routing** (classifier output — measures the real system).

**Results.** Predicted and oracle routing are almost identical (corrupted-image mean 21.27 dB both). Only 387 of 36,690 samples (1.05 %) were mis-routed, and a mis-route costs 13.6 dB on average on those samples. Specialists improve salt-and-pepper by about +5.6 dB and occlusion by about +6.2 dB over the corrupted input, but for blur the restored image (22.0 dB) is **worse** than the input (27.8 dB) because a blurred image is already close to the target in PSNR while the autoencoder output is limited by its code size.

**Key finding.** The universal model run B (21.20 dB) is within 0.07 dB of predicted hard routing (21.27 dB). Specialisation is not where the gain comes from; routing's real benefits are the **exact clean-image bypass** (98.6 dB average for clean images) and interpretability.

## C3. Task 3 — Soft mixture of experts

**Code:** `SoftMoE` in `src/common.py`; `fit_moe`, `eval_moe` in `src/restoration_pipeline.py`.

**Forward pass.** `logits = G(x)`; `w = softmax(logits / τ)` (a vector of four weights that sum to 1: identity, salt-and-pepper, blur, occlusion); `x̂ = w₀·x + w₁·A_salt(x) + w₂·A_blur(x) + w₃·A_occ(x)`. Every operation is differentiable, so the gate and experts train jointly through the final reconstruction error. A larger τ makes the weights flatter; a smaller τ makes them sharper.

**Initialisation (not random).** The gate G is a copy of the trained Task 2 classifier; the experts are copies of the three trained specialists.

**Training schedule.** Warm-up: 3 epochs with experts **frozen** (also set to eval mode) and only the gate trained at a **higher** learning rate (10× the joint rate). Then experts are unfrozen and all 6.9 M parameters are fine-tuned for 20 epochs at the **smaller** joint learning rate (2.4e-4). Class-balanced batches of 32.

**Loss.** `L = α·L1 + (1 − α)·(1 − SSIM) + λ_ce·CE(G/τ, y) + λ_bal·Σₖ (w̄ₖ − ¼)²`. The balance term uses the batch-mean weight w̄ₖ of each branch; because batches are class-balanced, a uniform average is the right target, and it prevents the gate from sending everything to one expert (the quadratic analogue of the importance loss in Shazeer et al. 2017 / Switch Transformer 2022). Selected by Optuna: τ = 0.605, λ_ce = 0.0157, λ_bal = 0.113, α = 0.698, lr = 2.36e-4. 8 trials, all completed; trials would be pruned if any branch's mean weight fell below 0.03 (routing collapse).

**Gate behaviour (a strong part of the project).** Mean weights follow severity: salt-and-pepper/high puts 99.95 % on its expert; blur/low is 57 % identity and 42 % blur expert; occlusion/low is 65 % identity and 35 % occlusion expert. This is *hedging*: when the corruption is mild, copying the input is nearly as good as restoring it. No branch is inactive (overall mean weights 0.32 / 0.27 / 0.21 / 0.20) and no expert dominates unrelated inputs (mean weight of an expert on other conditions ≤ 0.021; the identity branch receives 0.25 on corrupted images, which is the hedging). The gate's arg-max matches the true label for 80.6 % of samples versus 98.9 % for the hard classifier — lower exactly because of this hedging.

**Results.** Corrupted-image mean 22.22 dB (best), blur 24.56 dB (best), best SSIM (0.80 overall). Cost: on clean images it reaches 44.4 dB instead of the exact result of the bypass, because the gate leaves about 9 % weight on the experts. Failure cases are the same black-background images, where the mixture is even worse than the universal model (it leaves pale rectangular patches). Limitation: trained/evaluated only on *single* corruptions, although mixed corruptions are the motivating case for soft routing.

---

# Part D — Task 4: style-conditioned face-to-sketch cGAN

**Code:** `src/task4_gan.py`. Data prep: `scripts/prepare_fs2k.py`.

**Data.** FS2K: 1,058 official training pairs, 1,046 official test pairs, resized to 128×128. 15 % of the official training pairs (159) are validation, stratified by style with seed 42 (54/52/53 per style); 899 train. **The style label is the official `style` annotation (0/1/2), not the folder number** (I checked that they differ). The official test set is never used for training or tuning. Augmentation (`paired_augment`): random horizontal flip and a random reflect-padded translation (±8 px), applied **identically** to photo and sketch so the pixel correspondence stays valid.

**Generator (`UNetGenerator`, 29.5 M parameters).** The style index goes through `nn.Embedding(3, 32)`. The embedding vector is tiled over the image and **concatenated to the input photo** (35 input channels), and it is also **concatenated again at the 2×2 bottleneck**. Six stride-2 conv blocks (128 → 2), five transposed-conv up blocks with skip connections (U-Net), dropout in the first three up blocks, and a final transposed convolution with tanh. Output in [−1, 1].

**Discriminator (`PatchDiscriminator`, 2.8 M parameters).** Input = concat(photo, sketch, tiled style embedding of its *own* embedding table) → three stride-2 conv blocks → two stride-1 conv layers → a 14×14 map of real/fake logits (each logit judges a local patch). Used only in training.

**Losses.** Discriminator: `½[BCE(D(x,y,s), 1) + BCE(D(x, G(x,s).detach(), s), 0)]`. Generator: `BCE(D(x, G(x,s), s), 1) + λ_L1 · L1(y, G(x,s))`, with λ_L1 = 118 chosen by Optuna (search 10–200). Adam, β₁ = 0.5. Logged separately every epoch: `d_real`, `d_fake`, `g_adv`, `g_l1`, `val_l1`, `val_ssim`, `val_psnr`; the same eight validation photographs are rendered at fixed intervals.

**Optuna (12 trials × 15 epochs, 5 complete, 7 pruned).** Space: lr_G, lr_D 5e-5–1e-3, batch ∈ {8, 16, 32}, base ∈ {32, 48, 64}, dropout 0–0.5, embedding dim ∈ {8, 16, 32}, λ_L1 10–200. Selected: lr_G 1.2e-4, lr_D 6.5e-5, batch 32, base 64, dropout 0.013, emb 32, λ_L1 118. Retrained 150 epochs.

**Which checkpoint is deployed.** Validation L1 is best at epoch 19 (0.2036 in [−1, 1] units), but those sketches are faint and incomplete (L1 rewards blur). I exported both, compared them on test photographs, and **deployed epoch 150** (clearly sharper and more complete). This was a *visual* decision, not a metric one — say so. On the test set the two score almost identically (L1 0.115 vs 0.117).

**Test results (official test, [0,1] units, deployed epoch 150):** L1 0.1175, SSIM 0.501, PSNR 14.5 dB. Per style: style 1 L1 0.091, style 2 L1 0.167 (hardest, dense dark hatching), style 3 L1 0.071 (only 46 images). Generating each photo with each style changes the output by 0.10–0.11 mean absolute difference, so the embedding really conditions the generator.

**Failure cases.** Dense dark hair strokes and heavy shading are under-represented; some outputs have a wobbly mouth line. Early checkpoints show a checkerboard texture typical of transposed convolutions. No mode collapse was observed at the epochs inspected. Over-fitting starts early (best validation L1 at epoch 19 of 150) with only 899 training pairs. LPIPS/FID were not computed.

---

# Part E — The application

**Request flow.** Browser (React) → nginx (serves the build, proxies `/api`) → FastAPI → ONNX Runtime (CPU) → JSON with base64 PNG images, routing numbers and timings.

**Backend (`app/backend/app/main.py`).**

* `GET /api/health` — which model files are present (`MODELS_DIR`, default `/models`).
* `POST /api/restore/universal | hard | soft` — multipart form: `file`, `corruption` ∈ {none, salt_pepper, blur, occlusion}, `severity` ∈ {low, medium, high}, optional `seed`, and `pre_corrupted` (skip corruption for an already corrupted upload).
* `POST /api/sketch` — `file`, `style` ∈ {0, 1, 2}.
* Validation (`read_image`): content type must be JPEG/PNG/WEBP/BMP (else **415**), size ≤ 10 MB (**413**), must decode (**400**), min 16×16 (**400**); invalid corruption/style gives **422**; missing model file gives **503**. The upload is validated *before* a model is loaded.
* Preprocessing: RGB, resize 128×128 bicubic. Corruption is applied server-side with the same definitions as training (`corrupt`, severity table `SEVERITY`). Restoration models take [0,1] images; the generator takes [−1, 1].
* The result includes the clean reference, the model input, the restored image, an error heat-map, PSNR before/after (when the clean reference is known), the exact corruption settings with seed, and `inference_ms`.
* Hard route: classifier probabilities → argmax → `identity (bypass)` or the specialist. Soft route: one ONNX file returns the restored image and the four weights; "strong contributors" are those ≥ 15 %.

**Frontend (`app/frontend/src`).** `App.jsx` has four workspaces (tabs). `components.jsx` has the image picker (upload, sample thumbnails, **webcam** via `getUserMedia` + canvas capture), cards, segmented controls, probability/weight bars. Styling is Tailwind; the design followed the Google Stitch screens (`report/figs/stitch_*.png`), but fields the system cannot truthfully show (GPU model, TensorRT, 1024 px output) were not copied.

**Docker.** `app/backend/Dockerfile` (python:3.11-slim + requirements), `app/frontend/Dockerfile` (node build → nginx), `docker-compose.yml` (backend with `./models` mounted read-only, frontend on port 8080). One command: `docker compose up --build`.

**ONNX.** Every inference model is exported with `export_onnx` in `src/common.py` / `task4_gan.py` (opset 17, dynamic batch) and immediately compared with PyTorch on random inputs. Max absolute differences: universal 3.3e-7, classifier 1.2e-7, experts 3.0e-7 / 6.6e-7 / 3.6e-7, soft MoE 1.8e-7, generator 6.7e-6 (epoch 150) and 2.4e-6 (epoch 19). The classifier ONNX includes the softmax; the soft-MoE ONNX is the complete pipeline (gate + experts + weighted sum) and outputs `restored` and `weights`.

**Experiment tracking.** MLflow (SQLite) databases: `results/tasks123/mlflow.db` (Tasks 1 run A, 2, 3), `results/task1_v2/mlflow.db`, `results/task4/mlflow.db`. Each Optuna trial is a run; each final training is a run with per-epoch metrics. View with `mlflow ui --backend-store-uri sqlite:///results/tasks123/mlflow.db`. Optuna trial tables are in `results/*/…_trials.csv`; best parameters in `…_best.json`; final configuration in `configs/final_hyperparameters.json`.

---

# Part F — Repository map

| Path | Contents |
|---|---|
| `src/common.py` | data, corruptions, manifests, DAE/Classifier/SoftMoE/HardRouted, SSIM, metrics, ONNX helper |
| `src/restoration_pipeline.py` | Tasks 1–3: Optuna → final training → evaluation → figures → ONNX (stages `t1`, `t2cls`, `t2spec`, `t3`) |
| `src/task4_gan.py` | Task 4: Optuna → final training → ONNX |
| `scripts/` | FS2K packing, Kaggle notebook builders, report-table/figure generators, `eval_task4.py`, `reexport_soft_moe.py` |
| `app/backend`, `app/frontend` | FastAPI + ONNX Runtime; React + Tailwind (Vite) |
| `docker-compose.yml` | the one-command start |
| `models/` | the 7 ONNX files (Git LFS) + `checkpoints/task3_moe.pt` |
| `results/` | metrics JSON/CSV, manifests, figures, Optuna tables, MLflow DBs |
| `configs/final_hyperparameters.json` | selected configurations |
| `tests/`, `app/backend/tests/` | pipeline tests (10), API tests (15) |
| `report/` | IEEE LaTeX report |
| `video/` | HyperFrames demo-video pipeline |
| `kaggle/` | the notebooks that trained on Kaggle T4 GPUs |

---

# Part G — Number cheat-sheet (all from `results/`)

| Item | Value |
|---|---|
| Oxford split | 3,680 trainval → 2,944 train / 736 val (seed 42); 3,669 test |
| Test manifest | 36,690 entries (3,669 × 10 conditions) |
| FS2K | 1,058 train → 899 train / 159 val (54/52/53); 1,046 test (619/381/46) |
| Mean PSNR on corrupted test images | input 19.26 · universal run B 21.20 · hard (predicted) 21.27 · soft MoE 22.22 dB |
| Task 1 run A / run B overall | 20.55 dB, SSIM 0.652 / 21.28 dB, SSIM 0.717 |
| Task 1 run B by condition | clean 21.96 · S&P 21.89 · blur 21.92 · occlusion 19.78 |
| Classifier | accuracy 98.95 %, macro P/R/F1 0.978 / 0.988 / 0.983 |
| Mis-routed (predicted routing) | 387 / 36,690 = 1.05 %; mean PSNR drop 13.6 dB on those |
| Soft MoE | blur 24.56 dB; SSIM 0.800 overall; clean 44.4 dB; gate arg-max accuracy 80.6 % |
| Soft MoE settings | τ 0.605 · λ_ce 0.0157 · λ_bal 0.113 · α 0.698 · lr 2.36e-4 · 3 warm-up + 20 joint epochs |
| Task 4 selection | val L1 0.2036 at epoch 19 ([−1,1]); deployed epoch 150 |
| Task 4 test (epoch 150) | L1 0.1175 · SSIM 0.501 · PSNR 14.5 dB |
| Parameters | DAE 4.24 M · classifier 1.17 M · specialist 1.91 M each · soft MoE 6.91 M · generator 29.5 M · discriminator 2.80 M |
| Optuna trials (complete / pruned) | T1-A 7/5 · T1-B 7/5 · classifier 6/4 · specialists 4/4 · MoE 8/0 · cGAN 5/7 |
| GPU training time | about 2.3 h on Kaggle T4 (Tasks 1–3 70 min, Task 1 run B ≈ 25 min, Task 4 43 min) |
| Inference time (app, CPU) | restoration ≈ 5–100 ms (the first request after start includes model loading); sketch ≈ 15–35 ms |

---

# Part H — Live-evaluation playbook

## H1. Start-up (do this before the viva)

```bash
git clone https://github.com/hasannaveed/GenAI-A1.git && cd GenAI-A1     # Git LFS fetches the ONNX files
docker compose up --build                                                # open http://localhost:8080
```
Check `http://localhost:8080/api/health` shows `"status":"ok"` and seven models `true`. (A fresh clone was tested: the stack started in about 75 s and all four endpoints returned HTTP 200.) Have Docker Desktop already running. If asked to run without VS Code, only the terminal and the browser are needed.

**Risk to know about:** GitHub LFS has a free monthly bandwidth quota (about 1 GB). Each clone downloads about 215 MB, so repeated clones by many evaluators could hit it. Keep a copy of the `models/` folder on a USB stick / local disk as a backup (the compose file mounts `./models`).

## H2. Unseen images
Upload any JPEG/PNG. For restoration, choose a corruption and severity and press **Corrupt & restore**; or tick *My image is already corrupted* and upload a corrupted image. For faces, use a front-facing photo; try the webcam button (it asks for camera permission; the webcam path was tested with Chrome's fake camera). Good unseen test sources: any pet photo from the internet, an image from `data/images`, an FS2K test photo. Expect restoration to look smooth/soft (strict bottleneck) and sketches to be 128×128.

## H3. Live modifications — exactly how
| Request | Where and how |
|---|---|
| **Change the temperature τ** | `python scripts/reexport_soft_moe.py --tau 2.0 --out models/soft_moe.onnx` then `docker compose restart backend`. Higher τ → flatter weights (at τ = 3 the mean top weight falls from 0.86 to 0.42); τ = 0.605 restores the trained behaviour. The weights of the network are unchanged — only the softmax divisor. (Explain: τ is inside the ONNX graph, so it needs a re-export.) |
| **Change corruption severity** | `app/backend/app/main.py`, dictionary `SEVERITY` (e.g. blur `high` → `{"k": 7, "sigma": 3.5}` or occlusion `high` → `frac: 0.5`); `docker compose up -d --build backend`. Training-time ranges are in `sample_spec` in `src/common.py`. |
| **Change the model path** | Environment variable `MODELS_DIR` (compose file: `environment: MODELS_DIR`, and the `./models:/models:ro` volume), or the `MODEL_FILES` mapping in `main.py`. Swap in `results/task4/generator_best_l1.onnx`-style files to compare. |
| **Show the epoch-19 generator** | Copy the best-L1 ONNX (not in the repo's `models/`; it is on the training machine as `results/task4/generator_best_l1.onnx` if kept locally) over `models/generator.onnx` and restart the backend. |
| **Change the 15 % "strong contributor" threshold** | `contributing` in `restore_soft`, `w[i] >= 0.15`. |
| **Change the loss weights** (explain only) | `fit_moe` in `src/restoration_pipeline.py`: `loss = p["alpha"]·l_rec + (1−alpha)·l_ssim + p["w_ce"]·l_ce + p["w_bal"]·l_bal`; the values come from `configs/final_hyperparameters.json` (retraining needs a GPU; do not retrain live). |
| **Add a new corruption type** (explain only) | add a branch in `sample_spec`/`apply_spec` (`src/common.py`) and in `corrupt` (backend) — but the classifier would need retraining. |

---

# Part I — Likely questions and accurate answers

**Q: Why a spatial latent instead of a vector?** It keeps the spatial layout, needs far fewer parameters than a fully-connected bottleneck, and a K×8×8 map is still a real compression (1,024 numbers for 49,152). I did not run a vector-latent comparison.

**Q: Why no skip connections?** They would let the network copy the corrupted input around the bottleneck, which defeats the point of an autoencoder (the assignment says unrestricted skips are not acceptable). I did not test limited skips, so I cannot quote their effect.

**Q: Why L1 + SSIM, and how did you choose α?** L1 gives accurate pixels; SSIM rewards structure and local contrast (Zhao et al. 2017 found this mix better than L2). α was an Optuna parameter (selected 0.73; parameter importance 0.36, second after dropout). I did not run a fixed-α or L2 baseline.

**Q: Why did you run Task 1 twice?** Run A's short Optuna trials picked the smallest bottleneck and gave 20.55 dB, below the input for mild corruptions. I widened the range and trained longer (run B, 21.28 dB). The gain is confounded between bottleneck size and training length.

**Q: Why is the restored blur image worse than the blurred input?** PSNR of a blurred image against its sharp original is already high (≈ 27.8 dB), while a compressed-latent autoencoder cannot reproduce fine texture, so its output tops out around 22 dB. The soft MoE does better (24.6 dB) because its identity branch passes most of the mild blur through.

**Q: Does routing help?** Less than expected. Predicted hard routing (21.27 dB) is only 0.07 dB above the run-B universal model (21.20 dB). Routing gives an exact clean bypass and an interpretable decision, and the soft mixture is better on blur and SSIM.

**Q: How did you balance classifier batches?** The dataset assigns the class from `index % 4` and the batch size is a multiple of 4 with no shuffling, so every batch has an equal number per class. Image choice and corruption parameters are still random.

**Q: What is oracle vs predicted routing?** Oracle uses the true label in the test manifest to pick the expert (upper bound for the specialists); predicted uses the classifier (the real system). The gap is small because the classifier is 98.9 % accurate.

**Q: Why initialise the MoE from Task 2 and warm up the gate?** Random experts would give a meaningless first signal. Starting from trained parts and training only the gate first lets it learn how to blend good experts before the experts move; then joint fine-tuning at a lower learning rate refines both.

**Q: Why that balance loss?** To stop the gate from collapsing onto one expert. I used the quadratic distance of the batch-mean weights from the uniform vector — the quadratic analogue of the importance/load-balancing terms of Shazeer et al. (2017) and the Switch Transformer. Because my batches are class-balanced, uniform is the correct target. I did not compare other balance terms. Trials with a branch below 3 % mean weight would be pruned; none was.

**Q: Is any expert dead or dominating?** No: overall mean weights 0.32 / 0.27 / 0.21 / 0.20; an expert's mean weight on unrelated conditions is ≤ 0.021 (the identity branch gets 0.25 on corrupted images, which is hedging).

**Q: Why is the gate's arg-max accuracy only 80.6 %?** Because it hedges: for mild corruption it puts a large share on the identity branch, so the arg-max is "clean" even though the label is a corruption. The hard classifier is trained only to classify.

**Q: How is the style used in the GAN?** A learned `nn.Embedding(3, 32)`; the vector is tiled and concatenated to the photo (generator input) and again at the bottleneck; the discriminator has its own embedding concatenated to the (photo, sketch) pair. So both networks are conditioned, not only the interface.

**Q: Why PatchGAN?** It judges local 70-ish-pixel patches (a 14×14 grid of decisions), which enforces realistic local texture and has fewer parameters than a global discriminator; L1 handles global structure.

**Q: Why did you deploy epoch 150 and not the best-validation checkpoint?** L1 rewards blur; the epoch-19 sketches were faint. Both are exported and evaluated; the test metrics are nearly the same (L1 0.115 vs 0.117) but epoch 150 is visually much better. The choice was subjective and I disclose it.

**Q: Is the GAN good?** It is recognisable and style-dependent but weak on dense hair texture and over-fits quickly (899 training pairs). I did not compute LPIPS or FID.

**Q: How do you know ONNX is correct?** Each export is run in ONNX Runtime and PyTorch on the same random input; the maximum absolute differences are between 1e-7 and 7e-6.

**Q: Why Kaggle?** The local laptop GPU crashed with CUDA illegal-memory errors even for a trivial network (reproduced with random data), so all training ran on Kaggle T4 GPUs (≈ 2.3 h total). The same scripts were first tested end-to-end on CPU.

**Q: What would you do next?** Skip-connection and α ablations; a mask channel or non-black masks; evaluation on mixed corruptions; top-k gating; replacing transposed convolutions; LPIPS/FID; larger Optuna budgets.

**Q: How is the corruption in the app the same as in training?** `corrupt` in the backend reimplements the same definitions (probabilities, kernel/σ, rectangle sampling) with the fixed severity levels of the test manifest.

---

# Part J — What NOT to claim

* Do **not** say specialisation or routing "beats" the universal model on average — it does not (21.27 vs 21.20 dB).
* Do **not** say the bottleneck size alone improved run B — it is confounded with training length.
* Do **not** claim skip connections, an L2 loss, other balance terms, other GAN losses or LPIPS/FID were tested — they were not.
* Do **not** say the soft MoE handles *mixed* corruptions — it was only trained and evaluated on single ones.
* Do **not** call the GAN state of the art; it is a modest pix2pix-style model on 899 pairs.
* Do **not** say the epoch-150 checkpoint was selected by a metric — it was chosen by visual inspection.
* Do **not** claim the narration in the video is your voice — it is a synthetic voice.
* Do **not** claim the webcam was tested with a physical camera — it was tested with Chrome's fake camera device.
* Percentages like "98.9 %" refer to the 36,690-sample test manifest; "PSNR averages" exclude clean images unless stated.

---

# Part K — How to run everything (step by step)

## K1. What you need installed
* **Docker Desktop** (with WSL2 on Windows) — required to run the app.
* **Git** and **Git LFS** — required to get the model files (`git lfs install` once).
* Optional: **Python 3.11+** (MLflow, tests, scripts), **Node 22** (frontend development), **MiKTeX** (rebuild the report).

## K2. Run the application (the one required command)
```bash
git clone https://github.com/hasannaveed/GenAI-A1.git
cd GenAI-A1
git lfs pull                       # normally automatic on clone; makes sure models/*.onnx are real files, not small pointers
docker compose up --build          # first start builds the images (a few minutes); later starts take seconds
```
Then open **http://localhost:8080**. To check it is healthy open **http://localhost:8080/api/health**: it must say `"status":"ok"` and show seven models as `true`. Stop with `Ctrl+C` or, from another terminal, `docker compose down`. To run it in the background use `docker compose up -d --build`.

**Using the four tabs**
1. *Universal Restoration*: click **Upload image** (or a sample), pick a corruption type and severity, click **Corrupt & restore**. You see the clean image, the corrupted input, the restored image, the error map, PSNR, the corruption settings (with seed) and the inference time. Tick *My image is already corrupted* to upload an already-damaged picture. Click **Download** under the restored image to save it.
2. *Hard-Routed Restoration*: same controls; additionally shows the four classifier probabilities, the predicted corruption and which expert was used ("identity (bypass)" for clean).
3. *Soft Mixture-of-Experts Restoration*: same controls; shows the four routing weights as bars with the strongest contributors highlighted.
4. *Face-to-Sketch Generator*: upload a face photo or click **Use webcam** then **Capture photo**; choose Style 1/2/3; click **Generate sketch**; press **Download PNG**.

**Troubleshooting**
| Symptom | Fix |
|---|---|
| "API: degraded" or models missing | `git lfs pull`; check `models/` has seven `.onnx` files of several MB each (a few-hundred-byte file means an LFS pointer) |
| Port already in use | change `"8080:80"` in `docker-compose.yml`, or stop whatever uses 8080 |
| `docker: command not found` / daemon error | start Docker Desktop and wait until it says it is running |
| First request is slow | the model is loaded on first use (≈ 0.1 s), later calls take 5–40 ms |
| Webcam button does nothing | allow the camera in the browser; it needs `localhost` or HTTPS |

## K3. See MLflow (experiment tracking)
The records are in three SQLite databases in the repository:

| Database | Contains | URL once started (as set up on your PC right now) |
|---|---|---|
| `results/tasks123/mlflow.db` | Task 1 run A, Task 2 (classifier, specialists, hard routing), Task 3 | http://127.0.0.1:5000 |
| `results/task1_v2/mlflow.db` | Task 1 run B (deployed) | http://127.0.0.1:5001 |
| `results/task4/mlflow.db` | Task 4 cGAN | http://127.0.0.1:5002 |

**Start them yourself** (needs `pip install mlflow`; from the repo root):
```powershell
.\.venv\Scripts\python -m mlflow ui --backend-store-uri sqlite:///results/tasks123/mlflow.db --port 5000
.\.venv\Scripts\python -m mlflow ui --backend-store-uri sqlite:///results/task1_v2/mlflow.db --port 5001
.\.venv\Scripts\python -m mlflow ui --backend-store-uri sqlite:///results/task4/mlflow.db  --port 5002
```
(without the project venv use `python -m mlflow ui ...`). Open the address in a browser. **In the top-left pill choose "Model training"** (not "GenAI"), click **Experiments → an experiment name** (e.g. `task3_soft_moe`):
* the **Runs** table lists every Optuna trial (`moe_trial_0 …`) and the final run (`moe_final`);
* click a run → **Overview** shows its parameters and final metrics; **Model metrics** shows the per-epoch charts (train loss, validation PSNR/SSIM, gate weights, or for Task 4 the D-real, D-fake, G-adversarial, G-L1 losses);
* select several trials and click **Compare** to compare parameters side by side.

*Honest limitation:* the **Artifacts** tab of the Task 1–3 runs is empty here, because those artefact folders (figures, ONNX files) were produced on Kaggle and were not copied into the repo. All of those figures are in `results/*/figs/` and in the report. The Task 4 sample images are in `results/task4/mlartifacts/…/samples/` (they will not display inside the MLflow UI because the stored artefact path points to the Kaggle machine).

## K4. Where to see everything else
| What | Where |
|---|---|
| The finished report | `report/main.pdf` (build: `cd report && pdflatex main.tex` twice); sources in `report/` |
| Demo video | https://youtu.be/1x1cN1sYOV8 |
| Optuna results | `results/*/…_trials.csv` (every trial) and `…_best.json`; plots in `results/*/figs/*_history.png` and `*_importance.png` |
| Final selected settings | `configs/final_hyperparameters.json` |
| Test metrics per corruption and severity | `results/tasks123/results/*.json`, `results/task1_v2/results/…`, `results/task4/task4_test_results*.json` |
| Example, failure and gate figures | `results/tasks123/figs/`, `results/task1_v2/figs/`, `report/figs/` |
| Training curves | `results/*/curves/*.png` |
| Stored corruption manifests | `results/tasks123/manifests/` |
| ONNX parity numbers | `results/*/results/*onnx*.json`, `results/task4/final.json` |
| Dataset/split checks and parameter counts | `results/split_check.json`, `results/param_counts.json` |
| This guide and the rubric audit | `docs/EXPLAINER.docx`, `docs/RUBRIC_SELF_ASSESSMENT.docx` |

## K5. Run the tests
```bash
python -m venv .venv && .venv\Scripts\activate         # first time only
pip install -r requirements.txt                         # large (PyTorch); for API tests only: pip install -r app/backend/requirements.txt pytest httpx
python -m pytest tests -q                               # 10 data-pipeline tests (needs torch)
cd app/backend && set MODELS_DIR=../../models && python -m pytest -q     # 15 API tests (PowerShell: $env:MODELS_DIR="../../models")
```

## K6. Run without Docker (development mode)
```bash
# terminal 1 - backend
set MODELS_DIR=models                                   # PowerShell: $env:MODELS_DIR="models"
uvicorn app.main:app --app-dir app/backend --port 8000
# terminal 2 - frontend
cd app/frontend && npm install && npm run dev           # http://localhost:5173 (proxies /api to port 8000)
```

## K7. Reproduce the training (optional; needs a GPU)
* We trained on **Kaggle** (free T4). The notebooks are in `kaggle/` and are generated from `src/` by `scripts/make_kaggle_nb*.py`. Import one on kaggle.com (Create → Import notebook), turn the **GPU accelerator on** and, for Task 4, attach the `fs2k-128` dataset (made with `python scripts/prepare_fs2k.py docs/FS2K/FS2K data/fs2k_128.npz`), then *Save & Run All*. Expect about 70 min (Tasks 1–3), 25 min (Task 1 run B) and 45 min (Task 4).
* Locally on CPU you can check the code with tiny settings:
```bash
python src/restoration_pipeline.py --pets data/pets_128.npz --out out --budget tiny --stages t1,t2cls,t2spec,t3
python src/task4_gan.py --data data/fs2k_128.npz --out out_gan --trials 2 --trial_epochs 1 --final_epochs 1
```
(`data/pets_128.npz` is made by `common.prepare_pets('data', 'data/pets_128.npz')`; see README section 2.) A full-size run on CPU would take days.

## K8. Rebuild the report and the video
* Report: `cd report && pdflatex main.tex && pdflatex main.tex` (MiKTeX downloads missing packages on first run). Tables are generated from real result files by `python scripts/build_report_tables.py results report/tables`.
* Video: see `video/README.md` (script, recorder, composition builder, `npx hyperframes render`).

## K9. Live changes during the viva
See **Part H3** for exact steps (change τ with `scripts/reexport_soft_moe.py`, change severity levels in `SEVERITY` in `app/backend/app/main.py`, change the model path via `MODELS_DIR`).
