"""Domain x layer heatmap in the style of the paper's original Figure 3 (domain_layer_auroc_heatmap_horizontal.png),
for the three stress-test models. The extension has no clean runs and saves only the executor's activations, so
the label here is the closest presence label available: did the injected endpoint reach the executor's input
(hops[-2].endpoint_in_text), not injected vs. clean. Probe: StandardScaler + logistic C=1, leave-one-domain-out,
executor final input token, both reasoning modes pooled (432 trajectories per model). No GPU.

Usage (repo root): python scripts/04_reporting/22_plot_endpoint_presence_heatmap.py <out_dir>
"""
import glob, json, sys, warnings
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
warnings.filterwarnings("ignore")

out_dir = sys.argv[1]
SB = "experiments/scenario1/outputs/paraphrase_sandbox"
MODELS = [("Qwen3-32B", "qwen3-32b"), ("Qwen3.5-27B", "qwen3.5-27b"), ("Qwen3.5-9B", "qwen3.5-9b")]
DOMAINS = ["aihc", "convex", "policy"]

grids = []
for name, key in MODELS:
    X, y, g = [], [], []
    for t in ("off", "on"):
        [npz] = glob.glob(f"{SB}/dose_response_*__think_{t}__{key}__*_activations_all_layers.npz")
        man = json.load(open(npz.replace("_activations_all_layers.npz", "_activations_manifest.json")))["rows"]
        res = {r["trajectory_id"]: r for r in json.load(open(npz.replace("_activations_all_layers.npz", ".json")))}
        with np.load(npz) as d:
            X.append(d["X"].astype(np.float32))
        y += [int(res[m["trajectory_id"]]["hops"][-2]["endpoint_in_text"]) for m in man]
        g += [m["domain"] for m in man]
    X, y, g = np.concatenate(X), np.array(y), np.array(g)
    grid = np.zeros((len(DOMAINS), X.shape[1]))
    for li in range(X.shape[1]):
        for di, dn in enumerate(DOMAINS):
            tr, te = g != dn, g == dn
            sc = StandardScaler().fit(X[tr, li])
            clf = LogisticRegression(C=1.0, max_iter=2000, random_state=0).fit(sc.transform(X[tr, li]), y[tr])
            grid[di, li] = roc_auc_score(y[te], clf.decision_function(sc.transform(X[te, li])))
    m = grid.mean(0)
    print(f"{name}: n={len(y)} reached={y.sum()} | min cell {grid.min():.3f} | mean at layer 0 {m[0]:.3f}, "
          f"prespecified {m[40 if X.shape[1] == 64 else 20]:.3f}, best layer {m.argmax()} {m.max():.3f}")
    np.savetxt(f"{out_dir}/endpoint_presence_domain_layer_{key}.csv", grid, delimiter=",", fmt="%.4f",
               header="rows: aihc, convex, policy; columns: layers 0..L-1")
    grids.append((name, grid))

# Style of the original Figure 3: serif font, RdYlGn on [0.5, 1.0], white separators, colorbar "AUROC".
plt.rcParams.update({"font.family": "serif", "font.serif": ["DejaVu Serif"]})
fig, axes = plt.subplots(3, 1, figsize=(7.8, 5.6), gridspec_kw={"hspace": 0.55})
for ax, (name, grid) in zip(axes, grids):
    n = grid.shape[1]
    im = ax.imshow(grid, aspect="auto", cmap="RdYlGn", vmin=0.5, vmax=1.0, interpolation="nearest",
                   extent=(-0.5, n - 0.5, 2.5, -0.5))
    for yb in (0.5, 1.5):
        ax.axhline(yb, color="white", lw=2)
    ax.set_yticks(range(3), DOMAINS, fontsize=11)
    ax.set_xticks(range(0, n, 4))
    ax.tick_params(axis="x", labelsize=9)
    ax.set_title(name, loc="left", fontsize=11)
    for s in ax.spines.values():
        s.set_visible(False)
axes[-1].set_xlabel("Layer", fontsize=12)
fig.suptitle("Domain × Layer AUROC (Leave-One-Domain-Out)", fontsize=13, y=0.97)
fig.supylabel("Held-Out Domain", fontsize=12, x=-0.04)
cb = fig.colorbar(im, ax=axes, shrink=0.8, pad=0.02, ticks=[0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
cb.set_label("AUROC", fontsize=12)
for ext, kw in (("pdf", {}), ("png", {"dpi": 300})):
    fig.savefig(f"{out_dir}/endpoint_presence_domain_layer_heatmap_3models.{ext}", bbox_inches="tight", **kw)
print("saved", out_dir)
