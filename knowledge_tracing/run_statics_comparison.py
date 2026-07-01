"""
Statics2011: Vanilla AKT vs FoLiBi comparison experiment.
Runs 3 conditions × 5 folds = 15 total training jobs sequentially.
Streams live output so you can monitor progress, then prints a results table.
"""

import sys
import os
import re
import json
import datetime
import numpy as np
from scipy import stats
import subprocess

conditions = [
    {"name": "Vanilla AKT",      "use_folibi": 0, "folibi_mode": "replace"},
    {"name": "FoLiBi (replace)", "use_folibi": 1, "folibi_mode": "replace"},
    {"name": "FoLiBi (add)",     "use_folibi": 1, "folibi_mode": "add"},
]

N_FOLDS = 5
RESULTS_DIR = "results"
os.makedirs(RESULTS_DIR, exist_ok=True)


def run_fold(cond, fold):
    """Run one condition/fold and return (test_auc, raw_stdout)."""
    # Save the best checkpoint only for FoLiBi (replace) — the model we want for inference
    keep = 1 if (cond["use_folibi"] == 1 and cond["folibi_mode"] == "replace") else 0
    cmd = [
        sys.executable, "main.py",
        "--dataset", "statics",
        "--model", "akt_cid",
        "--train_set", str(fold),
        "--use_folibi", str(cond["use_folibi"]),
        "--folibi_mode", cond["folibi_mode"],
        "--keep_model", str(keep),
    ]
    print(f"\n{'='*60}", flush=True)
    print(f"  Condition : {cond['name']}", flush=True)
    print(f"  Fold      : {fold} / {N_FOLDS}", flush=True)
    print(f"  Started   : {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}", flush=True)
    print(f"  Command   : {' '.join(cmd)}", flush=True)
    print(f"{'='*60}", flush=True)

    # Stream stdout line-by-line for live monitoring
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    lines = []
    for line in proc.stdout:
        print(line, end="", flush=True)
        lines.append(line)
    proc.wait()
    output = "".join(lines)

    # Parse the test AUC printed as: "\ntest_auc\t {value}"
    match = re.search(r'test_auc\t\s*([\d.]+)', output)
    if match:
        auc = float(match.group(1))
        print(f"\n>>> Parsed test_auc = {auc:.4f}", flush=True)
    else:
        auc = float("nan")
        print("\n!!! WARNING: Could not parse test_auc from output.", flush=True)
        if proc.returncode != 0:
            print(f"    Process exited with code {proc.returncode}", flush=True)

    return auc


def build_table(results):
    """Build the formatted comparison table string."""
    lines = []
    SEP = "=" * 60
    DASH = "-" * 68

    lines.append(SEP)
    lines.append("STATICS2011 — VANILLA AKT vs FOLIBI COMPARISON")
    lines.append(SEP)
    header = f"{'Condition':<21}" + "".join(f"Fold{i:<4}" for i in range(1, 6)) + f"{'Mean':<8}{'Std':<8}"
    lines.append(header)
    lines.append(DASH)

    vanilla_aucs = np.array(results["Vanilla AKT"])
    for cond in conditions:
        name = cond["name"]
        aucs = results[name]
        fold_str = "".join(f"{a:.4f}  " for a in aucs)
        valid = [a for a in aucs if not np.isnan(a)]
        mean_ = np.mean(valid) if valid else float("nan")
        std_  = np.std(valid, ddof=1) if len(valid) > 1 else float("nan")
        lines.append(f"{name:<21}{fold_str}{mean_:.4f}  {std_:.4f}")

    lines.append(DASH)

    # Paired t-tests vs Vanilla AKT
    for cond in conditions[1:]:
        name = cond["name"]
        a = np.array(results["Vanilla AKT"])
        b = np.array(results[name])
        mask = ~(np.isnan(a) | np.isnan(b))
        if mask.sum() >= 2:
            t, p = stats.ttest_rel(b[mask], a[mask])
            short = name.replace("FoLiBi ", "FoLiBi")
            lines.append(f"Paired t-test {short} vs Vanilla: t={t:.3f}  p={p:.4f}")
        else:
            lines.append(f"Paired t-test {name} vs Vanilla: insufficient data")

    lines.append("")
    lines.append("Paper reported AKT on Statics2011: 0.8265")
    lines.append(SEP)
    return "\n".join(lines)


def main():
    start_time = datetime.datetime.now()
    print(f"\nExperiment started: {start_time.strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"Total runs: {len(conditions)} conditions × {N_FOLDS} folds = {len(conditions)*N_FOLDS}")

    results = {cond["name"]: [] for cond in conditions}
    raw = {}

    for cond in conditions:
        name = cond["name"]
        fold_aucs = []
        for fold in range(1, N_FOLDS + 1):
            auc = run_fold(cond, fold)
            fold_aucs.append(auc)
        results[name] = fold_aucs
        raw[name] = fold_aucs

    # Save raw JSON
    raw_path = os.path.join(RESULTS_DIR, "statics_folibi_raw.json")
    with open(raw_path, "w") as f:
        json.dump(raw, f, indent=2)
    print(f"\nRaw results saved to: {raw_path}")

    # Build and print table
    table = build_table(results)
    print("\n" + table)

    # Save table
    txt_path = os.path.join(RESULTS_DIR, "statics_folibi_comparison.txt")
    with open(txt_path, "w") as f:
        f.write(f"Run completed: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
        f.write(table + "\n")
    print(f"\nResults table saved to: {txt_path}")

    elapsed = datetime.datetime.now() - start_time
    print(f"\nTotal wall-clock time: {elapsed}")

    # ---- Identify and report the best saved FoLiBi (replace) checkpoint ----
    folibi_aucs = results.get("FoLiBi (replace)", [])
    if folibi_aucs and not all(np.isnan(folibi_aucs)):
        best_fold = int(np.nanargmax(folibi_aucs)) + 1
        best_auc  = folibi_aucs[best_fold - 1]
        print(f"\n{'='*60}")
        print(f"BEST SAVED MODEL — FoLiBi (replace)")
        print(f"  Best fold : Fold {best_fold}  (test AUC = {best_auc:.4f})")
        print(f"  Checkpoint: saved_models/statics_akt_cid_folibireplace_fold{best_fold}_auc{best_auc:.4f}.pt")
        print(f"  Config    : saved_models/statics_akt_cid_folibireplace_fold{best_fold}_auc{best_auc:.4f}_config.json")
        print(f"  To load for inference, use load_folibi_model.py (see below)")
        print(f"{'='*60}")


if __name__ == "__main__":
    main()
