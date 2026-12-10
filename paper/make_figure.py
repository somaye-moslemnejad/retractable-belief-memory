"""Regenerate fig_results.pdf from ../retractable_beliefs/results_hard/*.json"""
import json, glob, sys, numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
root = sys.argv[1] if len(sys.argv) > 1 else "../retractable_beliefs"
runs = {m: [json.load(open(f)) for f in sorted(glob.glob(f"{root}/results_hard/{m}_s*.json"))]
        for m in ("belief", "seg_transformer", "noretract")}
lab = {"belief": "Retractable belief (ours)", "seg_transformer": "Transformer (same encoder)", "noretract": "Ours, gates off"}
col = {"belief": "#1f5fa8", "seg_transformer": "#c0392b", "noretract": "#7f8c8d"}
ls = {"belief": "-", "seg_transformer": "--", "noretract": ":"}
plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False})
fig, ax = plt.subplots(1, 2, figsize=(6.6, 2.3))
for m, rs in runs.items():
    steps = [c["step"] for c in rs[0]["curve"]]
    acc = np.array([[c["acc8"] for c in r["curve"]] for r in rs]) * 100
    ax[0].plot(steps, acc.mean(0), ls[m], color=col[m], label=lab[m], lw=1.6)
    ax[0].fill_between(steps, acc.min(0), acc.max(0), color=col[m], alpha=0.15, lw=0)
    lk = np.array([[r["test"][n]["leak"] for n in ("8", "16", "24")] for r in rs]) * 100
    ax[1].errorbar([8, 16, 24], lk.mean(0), yerr=lk.std(0), fmt="o" + ls[m], color=col[m], lw=1.6, ms=4, capsize=2)
ax[0].set_xlabel("training step"); ax[0].set_ylabel("accuracy @ 8 facts (%)"); ax[0].set_ylim(0, 105)
ax[0].legend(frameon=False, fontsize=7, loc="lower right")
ax[1].set_xlabel("facts at test time (trained on 4-8)"); ax[1].set_ylabel("leak rate (%)")
ax[1].set_xticks([8, 16, 24]); ax[1].set_ylim(-3, 80)
ax[0].set_title("(a) learning curves (mean, min-max over 3 seeds)", fontsize=8)
ax[1].set_title("(b) answers using a retracted source", fontsize=8)
fig.tight_layout(); fig.savefig("fig_results.pdf")
