"""Tasks 1-3 pipeline: Optuna search -> final training -> test evaluation -> figures -> ONNX export, all tracked in MLflow.

    python restoration_pipeline.py --pets data/pets_128.npz --out out --stages t1,t2cls,t2spec,t2eval,t3 --budget std
Stages are resumable: each saves checkpoints/JSON under --out and later stages load them.
"""
import argparse
import copy
import json
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from common import *  # noqa

BUDGETS = {  # (trials, trial_epochs, final_epochs)
    "std": dict(t1=(12, 6, 40), cls=(10, 4, 20), spec=(8, 4, 40), moe=(8, 4, 20), warm=(1, 3), limit=None),
    "tiny": dict(t1=(2, 1, 1), cls=(2, 1, 1), spec=(2, 1, 1), moe=(2, 1, 1), warm=(1, 1), limit=96),
}
WORKERS = 3 if DEV.type == "cuda" else 0
OUT = "out"
mlflow = None
ctx = {}


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


# ----------------------------------------------------------------------------- setup
def setup(a):
    global mlflow, OUT
    import mlflow as ml
    mlflow = ml
    OUT = a.out
    for d in ("ckpt", "onnx", "figs", "results", "manifests"):
        os.makedirs(os.path.join(OUT, d), exist_ok=True)
    mlflow.set_tracking_uri("sqlite:///" + os.path.abspath(os.path.join(OUT, "mlflow.db")).replace("\\", "/"))
    tv, tr, va, te = load_pets(a.pets)
    lim = BUDGETS[a.budget]["limit"]
    if lim:
        tr, va, te = tr[:lim], va[:lim // 2], te[:lim // 2]
    ctx.update(tv=tv, tr=tr, va=va, te=te, b=BUDGETS[a.budget])
    vm, tm = make_manifest(len(va), "val", SEED), make_manifest(len(te), "test", SEED)
    json.dump(vm, open(f"{OUT}/manifests/val_manifest.json", "w")); json.dump(tm, open(f"{OUT}/manifests/test_manifest.json", "w"))
    json.dump({"train": [int(i) for i in tr], "val": [int(i) for i in va], "seed": SEED}, open(f"{OUT}/manifests/split_seed42.json", "w"))
    ctx.update(vm=vm, tm=tm)
    log("train/val/test images", len(tr), len(va), len(te), "val manifest", len(vm), "test manifest", len(tm), "device", DEV)


def experiment(name):
    if mlflow.get_experiment_by_name(name) is None:
        mlflow.create_experiment(name, artifact_location=os.path.abspath(os.path.join(OUT, "mlartifacts", name)))
    mlflow.set_experiment(name)


def train_loader(bs, cond=None, balanced=False):
    return make_loader(RestorationDataset(ctx["tv"], idx=ctx["tr"], cond=cond, balanced=balanced), bs, shuffle=False, workers=WORKERS)


def val_loader(cond=None, bs=128):
    man = [m for m in ctx["vm"] if cond is None or m["cond"] == cond]
    return make_loader(RestorationDataset(ctx["tv"], idx=ctx["va"], manifest=[{**m, "img": m["img"]} for m in man]), bs, workers=0)


def test_loader(bs=128):
    return make_loader(RestorationDataset(ctx["te"], manifest=ctx["tm"]), bs, workers=0)


def val_obj(model, loader):
    """Validation objective (alpha-independent): 0.5*L1 + 0.5*(1-SSIM), plus PSNR."""
    model.eval()
    r = run_manifest(lambda x: model(x), loader)
    model.train()
    return 0.5 * r["l1"].mean() + 0.5 * (1 - r["ssim"].mean()), float(r["psnr"].mean()), float(r["ssim"].mean())


def maybe_prune(trial, value, step):
    if trial is not None:
        import optuna
        trial.report(value, step)
        if trial.should_prune():
            raise optuna.TrialPruned()


# ----------------------------------------------------------------------------- generic DAE training (Task 1 and specialists)
def fit_dae(p, epochs, cond=None, trial=None, save=None, log_prefix=""):
    torch.manual_seed(SEED)
    m = DAE(p["base"], p["latent"], p.get("dropout", 0.1)).to(DEV)
    opt = torch.optim.AdamW(m.parameters(), lr=p["lr"], weight_decay=1e-5)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    tl, vl = train_loader(p["bs"], cond=cond), val_loader(cond)
    best = (1e9, 0, 0, 0)
    for ep in range(1, epochs + 1):
        tot = n = 0
        for xc, xt, _, _ in tl:
            xc, xt = xc.to(DEV, non_blocking=True), xt.to(DEV, non_blocking=True)
            loss = l1_ssim_loss(m(xc), xt, p["alpha"])
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
            tot += loss.item() * len(xc); n += len(xc)
        sch.step()
        v, psnr, ss = val_obj(m, vl)
        if mlflow.active_run():
            mlflow.log_metrics({log_prefix + "train_loss": tot / n, log_prefix + "val_obj": v, log_prefix + "val_psnr": psnr, log_prefix + "val_ssim": ss}, step=ep)
        if v < best[0]:
            best = (v, psnr, ss, ep)
            if save:
                torch.save({"p": p, "sd": m.state_dict()}, save)
        maybe_prune(trial, v, ep)
    return m, best


def load_dae(path):
    d = torch.load(path, map_location=DEV); p = d["p"]
    m = DAE(p["base"], p["latent"], p.get("dropout", 0.1)).to(DEV); m.load_state_dict(d["sd"]); return m.eval()


def run_study(name, objective, n_trials, direction="minimize", pruner=True):
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    st = optuna.create_study(direction=direction, study_name=name, sampler=optuna.samplers.TPESampler(seed=SEED),
                             pruner=optuna.pruners.MedianPruner(n_startup_trials=3, n_warmup_steps=2) if pruner else optuna.pruners.NopPruner())
    st.optimize(objective, n_trials=n_trials)
    df = st.trials_dataframe(); df.to_csv(f"{OUT}/results/{name}_trials.csv", index=False)
    info = {"best_params": st.best_params, "best_value": st.best_value, "n_trials": len(st.trials),
            "n_complete": sum(t.state.name == "COMPLETE" for t in st.trials), "n_pruned": sum(t.state.name == "PRUNED" for t in st.trials)}
    json.dump(info, open(f"{OUT}/results/{name}_best.json", "w"), indent=2)
    log(name, info)
    try:  # optuna visualisations -> png via matplotlib backend
        import matplotlib; matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from optuna.visualization.matplotlib import plot_optimization_history, plot_param_importances
        plot_optimization_history(st); plt.tight_layout(); plt.savefig(f"{OUT}/figs/{name}_history.png", dpi=130); plt.close("all")
        if info["n_complete"] > 3:
            plot_param_importances(st); plt.tight_layout(); plt.savefig(f"{OUT}/figs/{name}_importance.png", dpi=130); plt.close("all")
    except Exception as e:
        log("optuna plot skipped", e)
    return info


# ----------------------------------------------------------------------------- figures
def to_img(t):
    return t.permute(1, 2, 0).clamp(0, 1).cpu().numpy()


def grid_figure(rows, path, title_fn, fn):
    """rows: list of test-manifest indices. Columns: clean target / corrupted input / reconstruction / |error|."""
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ds = RestorationDataset(ctx["te"], manifest=ctx["tm"])
    fig, ax = plt.subplots(len(rows), 4, figsize=(8, 2.05 * len(rows)))
    ax = np.atleast_2d(ax)
    for r, i in enumerate(rows):
        xc, xt, c, lv = ds[i]
        with torch.no_grad():
            out = fn(xc[None].to(DEV), torch.tensor([c], device=DEV))[0].clamp(0, 1)[0].cpu()
        err = (out - xt).abs().mean(0)
        for k, (im, t) in enumerate(((xt, "clean target"), (xc, "corrupted input"), (out, "reconstruction"))):
            ax[r, k].imshow(to_img(im)); ax[r, k].axis("off")
            if r == 0: ax[r, k].set_title(t, fontsize=8)
        ax[r, 3].imshow(err.numpy(), cmap="inferno", vmin=0, vmax=0.5); ax[r, 3].axis("off")
        if r == 0: ax[r, 3].set_title("absolute error", fontsize=8)
        ax[r, 0].text(2, 10, title_fn(i, out, xt), color="yellow", fontsize=6, backgroundcolor="black")
    plt.tight_layout(); plt.savefig(path, dpi=130); plt.close(fig)


def pick_rows(res):
    """12 representative test rows (clean + each corruption x 3 levels + 2 extra) and 4 worst failure rows (non-clean, lowest SSIM)."""
    n = len(ctx["te"])  # test manifest layout per image: [clean, salt x3, blur x3, occlusion x3] -> 10 entries
    rep = [((pos * 7 + 1) % n) * 10 + pos for pos in range(10)] + [((11 % n) * 10 + 9), ((13 % n) * 10 + 3)]
    order = np.argsort(res["ssim"] + (res["cond"] == 0) * 10)  # exclude clean from failures
    return rep[:12], [int(i) for i in order[:4]]


def fig_example_sets(res, fn, tag):
    rep, fail = pick_rows(res)
    ttl = lambda i, out, xt: f"{COND[ctx['tm'][i]['cond']]}/{LEVEL_NAMES[ctx['tm'][i]['level']]}  PSNR {-10*torch.log10(((out-xt)**2).mean()).item():.1f}"
    grid_figure(rep, f"{OUT}/figs/{tag}_examples.png", ttl, fn)
    grid_figure(fail, f"{OUT}/figs/{tag}_failures.png", ttl, fn)
    return rep, fail


def save_json(obj, name):
    json.dump(obj, open(f"{OUT}/results/{name}.json", "w"), indent=2)


# ----------------------------------------------------------------------------- Task 1
def stage_t1(tag="", latents=(8, 16, 32, 64), budget=None):
    """tag: suffix for all names (e.g. '_v2') so a rerun with a different search space never overwrites run 1."""
    experiment("task1_universal_dae" + tag)
    nt, ne, nf = budget or ctx["b"]["t1"]

    def space(t):
        return {"lr": t.suggest_float("lr", 1e-4, 3e-3, log=True), "bs": t.suggest_categorical("bs", [16, 32, 64]),
                "latent": t.suggest_categorical("latent", list(latents)), "base": t.suggest_categorical("base", [16, 32, 48]),
                "dropout": t.suggest_float("dropout", 0.0, 0.3), "alpha": t.suggest_float("alpha", 0.5, 0.95)}

    def objective(trial):
        p = space(trial)
        with mlflow.start_run(run_name=f"t1{tag}_trial_{trial.number}"):
            mlflow.log_params(p); mlflow.set_tag("stage", "optuna")
            _, best = fit_dae(p, ne, trial=trial)
            mlflow.log_metric("best_val_obj", best[0])
        return best[0]

    info = run_study("task1_dae" + tag, objective, nt)
    p = info["best_params"]
    with mlflow.start_run(run_name="t1" + tag + "_final"):
        mlflow.log_params(p); mlflow.log_param("epochs", nf); mlflow.set_tag("stage", "final")
        t0 = time.time(); m, best = fit_dae(p, nf, save=f"{OUT}/ckpt/task1_dae{tag}.pt")
        mlflow.log_metric("train_seconds", time.time() - t0)
        m = load_dae(f"{OUT}/ckpt/task1_dae{tag}.pt")
        res = run_manifest(lambda x: m(x), test_loader())
        rows = summarize(res); save_json(rows, "task1_test_results" + tag)
        mlflow.log_metrics({"test_psnr": rows[-1]["psnr"], "test_ssim": rows[-1]["ssim"], "test_l1": rows[-1]["l1"]})
        rep, fail = fig_example_sets(res, lambda x, c: (m(x),), "task1" + tag)
        save_json({"examples": rep, "failures": fail, "params": p, "n_params": sum(q.numel() for q in m.parameters()),
                   "latent_values": p["latent"] * 64, "input_values": 3 * S * S}, "task1_meta" + tag)
        diff = export_onnx(m, f"{OUT}/onnx/universal_dae{tag}.onnx", (torch.rand(2, 3, S, S),), ["image"], ["restored"])
        mlflow.log_metric("onnx_max_abs_diff", diff); save_json({"onnx_max_abs_diff": diff}, "task1_onnx" + tag)
        mlflow.log_artifacts(f"{OUT}/figs", "figs"); mlflow.log_artifacts(f"{OUT}/results", "results")
        log("T1 test", rows[-1], "onnx diff", diff)


# ----------------------------------------------------------------------------- Task 2: classifier
def fit_cls(p, epochs, trial=None, save=None):
    torch.manual_seed(SEED)
    m = Classifier(p["base"], p["dropout"], p["blocks"]).to(DEV)
    opt = torch.optim.AdamW(m.parameters(), lr=p["lr"], weight_decay=p["wd"])
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    tl = train_loader(p["bs"], balanced=True)  # i % 4 -> exactly balanced batches (bs multiple of 4)
    vl = val_loader()
    best = (-1, 0, 0)
    from sklearn.metrics import f1_score
    for ep in range(1, epochs + 1):
        tot = n = 0
        for xc, _, c, _ in tl:
            xc, c = xc.to(DEV), c.to(DEV)
            loss = F.cross_entropy(m(xc), c)
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
            tot += loss.item() * len(xc); n += len(xc)
        sch.step(); m.eval()
        with torch.no_grad():
            pr, tr_ = [], []
            for xc, _, c, _ in vl:
                pr.append(m(xc.to(DEV)).argmax(1).cpu()); tr_.append(c)
        m.train()
        pr, tr_ = torch.cat(pr).numpy(), torch.cat(tr_).numpy()
        f1, acc = f1_score(tr_, pr, average="macro"), float((pr == tr_).mean())
        if mlflow.active_run():
            mlflow.log_metrics({"train_ce": tot / n, "val_macro_f1": f1, "val_acc": acc}, step=ep)
        if f1 > best[0]:
            best = (f1, acc, ep)
            if save: torch.save({"p": p, "sd": m.state_dict()}, save)
        maybe_prune(trial, f1, ep)
    return m, best


def load_cls(path):
    d = torch.load(path, map_location=DEV); p = d["p"]
    m = Classifier(p["base"], p["dropout"], p["blocks"]).to(DEV); m.load_state_dict(d["sd"]); return m.eval()


def stage_t2cls():
    experiment("task2_classifier")
    nt, ne, nf = ctx["b"]["cls"]

    def objective(trial):
        p = {"lr": trial.suggest_float("lr", 3e-4, 5e-3, log=True), "bs": trial.suggest_categorical("bs", [16, 32, 64]),
             "base": trial.suggest_categorical("base", [8, 16, 32]), "blocks": trial.suggest_categorical("blocks", [3, 4]),
             "dropout": trial.suggest_float("dropout", 0.0, 0.5), "wd": trial.suggest_float("wd", 1e-6, 1e-2, log=True)}
        with mlflow.start_run(run_name=f"cls_trial_{trial.number}"):
            mlflow.log_params(p); mlflow.set_tag("stage", "optuna")
            _, best = fit_cls(p, ne, trial=trial)
            mlflow.log_metric("best_val_macro_f1", best[0])
        return best[0]

    info = run_study("task2_classifier", objective, nt, direction="maximize")
    p = info["best_params"]
    with mlflow.start_run(run_name="cls_final"):
        mlflow.log_params(p); mlflow.log_param("epochs", nf); mlflow.set_tag("stage", "final")
        fit_cls(p, nf, save=f"{OUT}/ckpt/task2_classifier.pt")
        m = load_cls(f"{OUT}/ckpt/task2_classifier.pt")
        eval_cls(m)
        diff = export_onnx(nn.Sequential(m, nn.Softmax(1)), f"{OUT}/onnx/classifier.onnx", (torch.rand(2, 3, S, S),), ["image"], ["probabilities"])
        mlflow.log_metric("onnx_max_abs_diff", diff); save_json({"onnx_max_abs_diff": diff}, "task2_cls_onnx")
        mlflow.log_artifacts(f"{OUT}/figs", "figs"); mlflow.log_artifacts(f"{OUT}/results", "results")


def eval_cls(m):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt, seaborn as sns
    from sklearn.metrics import classification_report, confusion_matrix
    res = run_manifest(lambda x: (x, torch.softmax(m(x), 1)), test_loader())
    prob = res["extras"][0]; pred, true = prob.argmax(1), res["cond"]
    rep = classification_report(true, pred, target_names=COND, output_dict=True, digits=4)
    cm = confusion_matrix(true, pred, normalize="true")
    by_level = {f"{COND[c]}/{LEVEL_NAMES[lv]}": float((pred[(true == c) & (res['level'] == lv)] == c).mean())
                for c in range(4) for lv in ([0] if c == 0 else [1, 2, 3])}
    save_json({"report": rep, "accuracy": float((pred == true).mean()), "confusion_normalized": cm.tolist(), "recall_by_level": by_level}, "task2_classifier_test")
    mlflow.log_metrics({"test_acc": float((pred == true).mean()), "test_macro_f1": rep["macro avg"]["f1-score"],
                        "test_macro_precision": rep["macro avg"]["precision"], "test_macro_recall": rep["macro avg"]["recall"]})
    fig, ax = plt.subplots(figsize=(4.8, 4))
    sns.heatmap(cm, annot=True, fmt=".2f", cmap="Blues", xticklabels=COND, yticklabels=COND, ax=ax, vmin=0, vmax=1)
    ax.set_xlabel("predicted"); ax.set_ylabel("true"); plt.tight_layout(); plt.savefig(f"{OUT}/figs/task2_confusion.png", dpi=150); plt.close(fig)
    log("classifier test acc", float((pred == true).mean()), "macro-F1", rep["macro avg"]["f1-score"])


# ----------------------------------------------------------------------------- Task 2: specialists
SPEC_NAMES = {1: "salt_pepper", 2: "blur", 3: "occlusion"}


def stage_t2spec():
    experiment("task2_specialists")
    nt, ne, nf = ctx["b"]["spec"]

    def objective(trial):
        p = {"lr": trial.suggest_float("lr", 1e-4, 3e-3, log=True), "bs": trial.suggest_categorical("bs", [16, 32, 64]),
             "latent": trial.suggest_categorical("latent", [16, 32, 64]), "base": trial.suggest_categorical("base", [16, 32, 48]),
             "alpha": trial.suggest_float("alpha", 0.5, 0.95), "dropout": 0.1}
        vals = []
        with mlflow.start_run(run_name=f"spec_trial_{trial.number}"):
            mlflow.log_params(p); mlflow.set_tag("stage", "optuna")
            for k in (1, 2, 3):  # shared search: mean over the three specialists trained briefly
                _, best = fit_dae(p, ne, cond=k, log_prefix=f"{SPEC_NAMES[k]}_")
                vals.append(best[0]); mlflow.log_metric(f"best_val_obj_{SPEC_NAMES[k]}", best[0])
                maybe_prune(trial, float(np.mean(vals)), k)
            mlflow.log_metric("mean_val_obj", float(np.mean(vals)))
        return float(np.mean(vals))

    info = run_study("task2_specialists", objective, nt)
    p = {**info["best_params"], "dropout": 0.1}
    for k in (1, 2, 3):  # three independently trained specialists, same architecture
        with mlflow.start_run(run_name=f"spec_final_{SPEC_NAMES[k]}"):
            mlflow.log_params(p); mlflow.log_param("epochs", nf); mlflow.set_tag("stage", "final")
            fit_dae(p, nf, cond=k, save=f"{OUT}/ckpt/task2_expert_{SPEC_NAMES[k]}.pt")
            m = load_dae(f"{OUT}/ckpt/task2_expert_{SPEC_NAMES[k]}.pt")
            diff = export_onnx(m, f"{OUT}/onnx/expert_{SPEC_NAMES[k]}.onnx", (torch.rand(2, 3, S, S),), ["image"], ["restored"])
            mlflow.log_metric("onnx_max_abs_diff", diff); save_json({"onnx_max_abs_diff": diff}, f"task2_expert_{SPEC_NAMES[k]}_onnx")
    stage_t2eval()


def load_experts():
    return [load_dae(f"{OUT}/ckpt/task2_expert_{SPEC_NAMES[k]}.pt") for k in (1, 2, 3)]


def stage_t2eval():
    experiment("task2_hard_routing")
    clf, experts = load_cls(f"{OUT}/ckpt/task2_classifier.pt"), load_experts()
    hr = HardRouted(clf, experts).eval()
    with mlflow.start_run(run_name="hard_routing_eval"):
        with torch.no_grad():
            orc = run_manifest(lambda x, c: hr(x, oracle=c), test_loader(), pass_cond=True)
            prd = run_manifest(lambda x: hr(x), test_loader())
        so, sp = summarize(orc), summarize(prd)
        save_json({"oracle": so, "predicted": sp}, "task2_routing_results")
        mlflow.log_metrics({"oracle_psnr": so[-1]["psnr"], "oracle_ssim": so[-1]["ssim"], "predicted_psnr": sp[-1]["psnr"], "predicted_ssim": sp[-1]["ssim"]})
        # classifier-error induced failures: largest PSNR drop (predicted vs oracle) on samples where routing differed
        routed = prd["extras"][1]; wrong = routed != prd["cond"]
        drop = np.where(wrong, orc["psnr"] - prd["psnr"], -1e9)
        top = [int(i) for i in np.argsort(-drop)[:4] if wrong[i]]
        grid_figure(top, f"{OUT}/figs/task2_misrouting_failures.png",
                    lambda i, out, xt: f"true {COND[ctx['tm'][i]['cond']]}/{LEVEL_NAMES[ctx['tm'][i]['level']]} -> routed {COND[int(routed[i])]}",
                    lambda x, c: hr(x))
        rep, fail = fig_example_sets(prd, lambda x, c: hr(x), "task2_predicted")
        save_json({"n_misrouted": int(wrong.sum()), "misrouted_rate": float(wrong.mean()), "failure_rows": top,
                   "mean_psnr_drop_when_misrouted": float(np.mean((orc["psnr"] - prd["psnr"])[wrong])) if wrong.any() else 0.0}, "task2_routing_meta")
        mlflow.log_artifacts(f"{OUT}/figs", "figs"); mlflow.log_artifacts(f"{OUT}/results", "results")
        log("routing oracle", so[-1], "predicted", sp[-1])


# ----------------------------------------------------------------------------- Task 3: soft MoE
def fit_moe(p, warm, epochs, trial=None, save=None):
    torch.manual_seed(SEED)
    clf, experts = load_cls(f"{OUT}/ckpt/task2_classifier.pt"), load_experts()
    moe = SoftMoE(copy.deepcopy(clf), [copy.deepcopy(e) for e in experts], p["tau"]).to(DEV)  # init from Task 2
    tl, vl = train_loader(p["bs"], balanced=True), val_loader()
    best, hist = (1e9, 0, 0, 0), []
    total = warm + epochs
    for ep in range(1, total + 1):
        warming = ep <= warm
        for e in moe.experts:
            for q in e.parameters(): q.requires_grad_(not warming)
        if ep == 1 or ep == warm + 1:  # (re)build optimizer: gate-only (higher lr) then joint (smaller lr)
            params = list(moe.gate.parameters()) if warming else list(moe.parameters())
            opt = torch.optim.AdamW(params, lr=p["lr"] * (10 if warming else 1), weight_decay=1e-5)
        moe.train()
        if warming: moe.experts.eval()
        for xc, xt, c, _ in tl:
            xc, xt, c = xc.to(DEV), xt.to(DEV), c.to(DEV)
            out, w, logits = moe(xc, return_logits=True)
            l_rec, l_ssim = F.l1_loss(out, xt), 1 - ssim(out, xt)
            l_ce = F.cross_entropy(logits / p["tau"], c)
            l_bal = ((w.mean(0) - 0.25) ** 2).sum()  # balanced batches -> uniform target (Switch/GShard-style load balancing)
            loss = p["alpha"] * l_rec + (1 - p["alpha"]) * l_ssim + p["w_ce"] * l_ce + p["w_bal"] * l_bal
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
        moe.eval()
        with torch.no_grad():
            r = run_manifest(lambda x: moe(x), vl)
        v = 0.5 * r["l1"].mean() + 0.5 * (1 - r["ssim"].mean())
        wbar = r["extras"][0].mean(0)
        if mlflow.active_run():
            mlflow.log_metrics({"val_obj": float(v), "val_psnr": float(r["psnr"].mean()), "val_ssim": float(r["ssim"].mean()), "train_ce": l_ce.item(),
                                "train_bal": l_bal.item(), **{f"wbar_{COND[k]}": float(wbar[k]) for k in range(4)}}, step=ep)
        if v < best[0]:
            best = (float(v), float(r["psnr"].mean()), float(r["ssim"].mean()), ep)
            if save: torch.save({"p": p, "sd": moe.state_dict()}, save)
        if trial is not None:
            import optuna
            if ep > warm and wbar.min() < 0.03:  # routing collapse -> prune
                raise optuna.TrialPruned()
            trial.report(float(v), ep)
            if trial.should_prune(): raise optuna.TrialPruned()
    return moe, best


def load_moe(path):
    d = torch.load(path, map_location=DEV); p = d["p"]
    clf, experts = load_cls(f"{OUT}/ckpt/task2_classifier.pt"), load_experts()
    moe = SoftMoE(clf, experts, p["tau"]).to(DEV); moe.load_state_dict(d["sd"]); return moe.eval()


def stage_t3():
    experiment("task3_soft_moe")
    nt, ne, nf = ctx["b"]["moe"]; w_trial, w_final = ctx["b"]["warm"]

    def objective(trial):
        p = {"lr": trial.suggest_float("lr", 1e-5, 5e-4, log=True), "tau": trial.suggest_float("tau", 0.3, 3.0, log=True),
             "w_ce": trial.suggest_float("w_ce", 0.01, 1.0, log=True), "w_bal": trial.suggest_float("w_bal", 1e-3, 1.0, log=True),
             "alpha": trial.suggest_float("alpha", 0.5, 0.95), "bs": 32}
        with mlflow.start_run(run_name=f"moe_trial_{trial.number}"):
            mlflow.log_params(p); mlflow.set_tag("stage", "optuna")
            _, best = fit_moe(p, w_trial, ne, trial=trial)
            mlflow.log_metric("best_val_obj", best[0])
        return best[0]

    info = run_study("task3_moe", objective, nt)
    p = {**info["best_params"], "bs": 32}
    with mlflow.start_run(run_name="moe_final"):
        mlflow.log_params(p); mlflow.log_params({"warm_epochs": w_final, "joint_epochs": nf}); mlflow.set_tag("stage", "final")
        fit_moe(p, w_final, nf, save=f"{OUT}/ckpt/task3_moe.pt")
        moe = load_moe(f"{OUT}/ckpt/task3_moe.pt")
        eval_moe(moe)
        class Wrap(nn.Module):
            def __init__(s, m): super().__init__(); s.m = m
            def forward(s, x): return s.m(x)
        diff = export_onnx(Wrap(moe), f"{OUT}/onnx/soft_moe.onnx", (torch.rand(2, 3, S, S),), ["image"], ["restored", "weights"])
        mlflow.log_metric("onnx_max_abs_diff", diff); save_json({"onnx_max_abs_diff": diff}, "task3_onnx")
        mlflow.log_artifacts(f"{OUT}/figs", "figs"); mlflow.log_artifacts(f"{OUT}/results", "results")


def eval_moe(moe):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt, seaborn as sns
    with torch.no_grad():
        res = run_manifest(lambda x: moe(x), test_loader())
    w = res["extras"][0]; rows = summarize(res); save_json(rows, "task3_test_results")
    mlflow.log_metrics({"test_psnr": rows[-1]["psnr"], "test_ssim": rows[-1]["ssim"], "test_l1": rows[-1]["l1"]})
    keys, mat = [], []
    for c in range(4):
        for lv in ([0] if c == 0 else [1, 2, 3]):
            m = (res["cond"] == c) & (res["level"] == lv); keys.append(f"{COND[c]}/{LEVEL_NAMES[lv]}"); mat.append(w[m].mean(0))
    mat = np.array(mat)
    branches = ["identity", "salt-pepper", "blur", "occlusion"]
    fig, ax = plt.subplots(figsize=(5.2, 5))
    sns.heatmap(mat, annot=True, fmt=".2f", cmap="viridis", xticklabels=branches, yticklabels=keys, ax=ax, vmin=0, vmax=1)
    ax.set_xlabel("branch"); ax.set_ylabel("true corruption / severity"); plt.tight_layout(); plt.savefig(f"{OUT}/figs/task3_routing_heatmap.png", dpi=150); plt.close(fig)
    dom = [int(np.where(res["cond"] == c)[0][np.argmax(w[res["cond"] == c][:, c])]) for c in range(4)]  # strongest own-branch weight per condition
    dist = [int(i) for i in np.argsort(w.max(1))[:4]]  # most evenly distributed weights
    ttl = lambda i, out, xt: "w=" + ",".join(f"{v:.2f}" for v in w[i])
    grid_figure(dom, f"{OUT}/figs/task3_dominant_examples.png", ttl, lambda x, c: moe(x))
    grid_figure(dist, f"{OUT}/figs/task3_distributed_examples.png", ttl, lambda x, c: moe(x))
    rep, fail = fig_example_sets(res, lambda x, c: moe(x), "task3")
    cross = {branches[k]: float(w[res["cond"] != k].mean(0)[k]) for k in range(4)}
    save_json({"mean_weight_by_condition": {k: m.tolist() for k, m in zip(keys, mat)}, "overall_mean_weight": dict(zip(branches, w.mean(0).tolist())),
               "mean_weight_on_other_conditions": cross, "inactive_branches(<0.05 overall)": [b for b, v in zip(branches, w.mean(0)) if v < 0.05],
               "dominant_rows": dom, "distributed_rows": dist, "gate_argmax_accuracy": float((w.argmax(1) == res["cond"]).mean())}, "task3_routing_analysis")
    log("moe test", rows[-1])


# ----------------------------------------------------------------------------- driver
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pets", required=True); ap.add_argument("--out", default="out")
    ap.add_argument("--stages", default="t1,t2cls,t2spec,t3"); ap.add_argument("--budget", default="std", choices=BUDGETS)
    ap.add_argument("--t1_tag", default=""); ap.add_argument("--t1_latents", default="8,16,32,64")
    ap.add_argument("--t1_budget", default="", help="trials,trial_epochs,final_epochs override for Task 1")
    a = ap.parse_args()
    setup(a)
    fns = {"t1": lambda: stage_t1(a.t1_tag, tuple(int(v) for v in a.t1_latents.split(",")), tuple(int(v) for v in a.t1_budget.split(",")) if a.t1_budget else None), "t2cls": stage_t2cls, "t2spec": stage_t2spec, "t2eval": stage_t2eval, "t3": stage_t3}
    for s in a.stages.split(","):
        log("=== stage", s); fns[s]()


if __name__ == "__main__":
    main()
