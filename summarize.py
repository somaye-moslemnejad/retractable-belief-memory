"""Aggregate results_hard/*.json into a mean ± std table (results_hard/summary.md)."""
import glob, json
from collections import defaultdict
import numpy as np

runs = defaultdict(list)
for f in sorted(glob.glob("results_hard/*_s*.json")):
    r = json.load(open(f))
    runs[r["model"]].append(r)

names = {"belief": "Retractable belief", "seg_transformer": "Transformer (same encoder)",
         "noretract": "Belief, gates off (ablation)"}
metrics = [("acc", "Accuracy"), ("acc_A", "Conflict (A)"), ("acc_B", "Lookup (B)"),
           ("acc_C", "Orphan (C)"), ("leak", "Leak rate"), ("cf_tv", "Counterfactual distance")]
lines = []
for n in ("8", "16", "24"):
    lines.append(f"\n### Test length: {n} facts (trained on 4-8)\n")
    lines.append("| Model | Seeds | Steps | " + " | ".join(m[1] for m in metrics) + " |")
    lines.append("|---" * (len(metrics) + 3) + "|")
    for model in ("belief", "seg_transformer", "noretract"):
        rs = runs.get(model)
        if not rs:
            continue
        cells = []
        for key, _ in metrics:
            v = np.array([r["test"][n][key] for r in rs]) * 100
            cells.append(f"{v.mean():.1f} ± {v.std():.1f}")
        lines.append(f"| {names[model]} | {len(rs)} | {rs[0]['steps']} | " + " | ".join(cells) + " |")
lines.append("\nParams: " + ", ".join(f"{names[m]} {runs[m][0]['params']/1e3:.0f}K" for m in runs))
lines.append("Values are % (mean ± std over seeds). Counterfactual distance = total-variation "
             "distance x100 between answer distributions with vs. without the retracted sources.")
out = "\n".join(lines)
open("results_hard/summary.md", "w").write(out)
print(out)
