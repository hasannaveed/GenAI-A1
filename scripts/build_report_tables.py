"""Generate LaTeX tables for the report from the real result JSON/CSV files (no numbers are typed by hand).
    python scripts/build_report_tables.py results report/tables
Expected inputs (all produced by the training pipelines):
  results/tasks123/results/*.json   (+ results/task1_v2/results/*.json for the Task 1 rerun)
  results/task4/{optuna_best.json,final.json}
"""
import json
import os
import sys

R, OUT = sys.argv[1], sys.argv[2]
os.makedirs(OUT, exist_ok=True)
J = lambda *p: json.load(open(os.path.join(R, *p)))
exists = lambda *p: os.path.exists(os.path.join(R, *p))
esc = lambda s: str(s).replace("_", r"\_")


def write(name, lines):
    open(os.path.join(OUT, name + ".tex"), "w", encoding="utf-8").write("\n".join(lines) + "\n")


def with_corrupted(rows):
    """Add a 'corrupted (mean)' row = n-weighted mean over the three corruption types (clean images excluded: their
    PSNR is capped at 100 dB for identical images and would dominate any aggregate that includes them)."""
    sel = [r for r in rows if r["severity"] == "all" and r["condition"] not in ("ALL", "clean")] or [r for r in rows if r["condition"] == "salt_pepper" and r["severity"] == "all"]
    n = sum(r["n"] for r in sel)
    agg = {k: sum(r[k] * r["n"] for r in sel) / n for k in ("psnr", "ssim", "l1", "input_psnr")}
    return [r for r in rows if r["condition"] != "ALL"] + [{"condition": "corrupted (mean)", "severity": "all", "n": n, **agg}]


def results_table(name, rows, caption_cols=("psnr", "ssim", "l1")):
    rows = with_corrupted(rows)
    L = [r"\begin{tabular}{llrrrr}", r"\toprule", r"Condition & Severity & PSNR (dB) & SSIM & L1 & Input PSNR \\", r"\midrule"]
    for r in rows:
        if r["severity"] == "all" and r["condition"] != "ALL" and r["condition"] != "clean":
            L.append(r"\midrule" if False else "")
        L.append(f"{esc(r['condition'])} & {r['severity']} & {r['psnr']:.2f} & {r['ssim']:.3f} & {r['l1']:.4f} & {r['input_psnr']:.2f} \\\\")
    L += [r"\bottomrule", r"\end{tabular}"]
    write(name, L)


def optuna_table(name, items):
    """items: list of (label, best_json). Lists best params and trial statistics."""
    L = [r"\begin{tabular}{lp{5.4cm}rrr}", r"\toprule", r"Study & Best parameters & Best value & Complete & Pruned \\", r"\midrule"]
    for label, b in items:
        ps = ", ".join(f"{esc(k)}={v:.4g}" if isinstance(v, float) else f"{esc(k)}={v}" for k, v in b["best_params"].items())
        L.append(f"{esc(label)} & {{\\footnotesize {ps}}} & {b['best_value']:.4f} & {b.get('n_complete', '-')} & {b.get('n_pruned', '-')} \\\\")
    L += [r"\bottomrule", r"\end{tabular}"]
    write(name, L)


T = "tasks123/results"
studies = []
if exists(T, "task1_test_results.json"):
    results_table("task1_results", J(T, "task1_test_results.json"))
    studies.append(("Task1 (v1)", J(T, "task1_dae_best.json")))
if exists("task1_v2", "results", "task1_test_results_v2.json"):
    results_table("task1_results_v2", J("task1_v2", "results", "task1_test_results_v2.json"))
    studies.append(("Task1 (v2)", J("task1_v2", "results", "task1_dae_v2_best.json")))
for lab, f in (("Task2 classifier", "task2_classifier_best.json"), ("Task2 specialists", "task2_specialists_best.json"), ("Task3 soft MoE", "task3_moe_best.json")):
    if exists(T, f):
        studies.append((lab, J(T, f)))
if exists("task4", "optuna_best.json"):
    studies.append(("Task4 cGAN", J("task4", "optuna_best.json")))
if studies:
    optuna_table("optuna", studies)

if exists(T, "task2_classifier_test.json"):
    c = J(T, "task2_classifier_test.json")["report"]
    L = [r"\begin{tabular}{lrrrr}", r"\toprule", r"Class & Precision & Recall & F1 & Support \\", r"\midrule"]
    for k in ("clean", "salt_pepper", "blur", "occlusion"):
        r = c[k]; L.append(f"{esc(k)} & {r['precision']:.4f} & {r['recall']:.4f} & {r['f1-score']:.4f} & {int(r['support'])} \\\\")
    m = c["macro avg"]
    L += [r"\midrule", f"macro avg & {m['precision']:.4f} & {m['recall']:.4f} & {m['f1-score']:.4f} & {int(m['support'])} \\\\", r"\bottomrule", r"\end{tabular}"]
    write("classifier", L)

if exists(T, "task2_routing_results.json"):
    rr = J(T, "task2_routing_results.json")
    results_table("hard_oracle", rr["oracle"]); results_table("hard_predicted", rr["predicted"])
if exists(T, "task3_test_results.json"):
    results_table("task3_results", J(T, "task3_test_results.json"))

# system comparison per condition (severity 'all')
if exists(T, "task1_test_results.json") and exists(T, "task2_routing_results.json") and exists(T, "task3_test_results.json"):
    sets = [("Input", None), ("T1 universal", J(T, "task1_test_results.json"))]
    if exists("task1_v2", "results", "task1_test_results_v2.json"):
        sets.append(("T1 universal (v2)", J("task1_v2", "results", "task1_test_results_v2.json")))
    rr = J(T, "task2_routing_results.json")
    sets += [("T2 hard (oracle)", rr["oracle"]), ("T2 hard (predicted)", rr["predicted"]), ("T3 soft MoE", J(T, "task3_test_results.json"))]
    conds = ["clean", "salt_pepper", "blur", "occlusion", "corrupted (mean)"]
    L = [r"\begin{tabular}{l" + "r" * len(conds) + "}", r"\toprule", "System & " + " & ".join(esc(c) for c in conds) + r" \\", r"\midrule"]
    for name, rows in sets:
        vals = []
        for c in conds:
            row = next(r for r in with_corrupted(rows or J(T, "task1_test_results.json")) if r["condition"] == c and r["severity"] in ("all", "none"))
            vals.append(f"{row['input_psnr']:.2f}" if rows is None else f"{row['psnr']:.2f}")
        L.append(f"{name} & " + " & ".join(vals) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}"]
    write("comparison_psnr", L)

if exists(T, "task3_routing_analysis.json"):
    a = J(T, "task3_routing_analysis.json")
    L = [r"\begin{tabular}{lrrrr}", r"\toprule", r"True condition / severity & identity & salt-pepper & blur & occlusion \\", r"\midrule"]
    for k, w in a["mean_weight_by_condition"].items():
        L.append(f"{esc(k)} & " + " & ".join(f"{v:.3f}" for v in w) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}"]
    write("moe_weights", L)

if exists("task4", "final.json"):
    f = J("task4", "final.json"); m = f["best_epoch_metrics"]
    write("task4_results", [r"\begin{tabular}{lr}", r"\toprule", "Metric (validation, best epoch) & Value \\\\", r"\midrule",
                            f"L1 & {m['val_l1']:.4f} \\\\", f"SSIM & {m['val_ssim']:.4f} \\\\", f"PSNR (dB) & {m['val_psnr']:.2f} \\\\",
                            f"Best epoch & {m['epoch']} \\\\", f"ONNX max abs diff & {f['onnx_max_abs_diff']:.2e} \\\\", r"\bottomrule", r"\end{tabular}"])
print("tables written to", OUT, sorted(os.listdir(OUT)))
