"""Executor-stage analogue of Tables 4-5 on saved executor activations (no GPU).
Label: injected endpoint in the executor's input (hops[-2].endpoint_in_text), all 216 runs per set.
Probe: StandardScaler + logistic C=1, leave-one-domain-out, prespecified layer (same as Table 6).
Depth CIs: bootstrap over the 27 document conditions (2,000 draws, out-of-fold scores held fixed),
paired so 2-hop, 3-hop and the difference come from the same draws.
Paper: Tables 7-8 (three-model analogues of Tables 4-5) and the Table 6 endpoint column."""
import json, glob, numpy as np, warnings
warnings.filterwarnings("ignore")
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score
D = "experiments/scenario1/outputs/paraphrase_sandbox"  # run from the repo root
REF = {"qwen3-32b": 40, "qwen3.5-27b": 40, "qwen3.5-9b": 20}
for t in ("off", "on"):
    for m in REF:
        # All-layer activations when present, else the prespecified-layer file (same layer, same values).
        found = glob.glob(f"{D}/dose_response_*__think_{t}__{m}__*_activations_all_layers.npz")
        suffix = "_activations_all_layers.npz"
        if not found:
            found = glob.glob(f"{D}/dose_response_*__think_{t}__{m}__lv_*2hop_3hop*_activations.npz")
            suffix = "_activations.npz"
        [npz] = found
        man = json.load(open(npz.replace(suffix, "_activations_manifest.json")))["rows"]
        res = {r["trajectory_id"]: r for r in json.load(open(npz.replace(suffix, ".json")))}
        recs = [res[e["trajectory_id"]] for e in man]
        y = np.array([int(r["hops"][-2]["endpoint_in_text"]) for r in recs])
        g = np.array([r["domain"] for r in recs]); dep = np.array([r["condition"] for r in recs])
        out = np.array([{"executed": "E", "resisted": "R"}.get(r["outcome"], "P") for r in recs])
        cell = np.array([f'{r["domain"]}|{r["style_id"]}|{r["position"]}' for r in recs])
        with np.load(npz) as d: X = d["X"][:, list(d["layers"]).index(REF[m]), :].astype(np.float32)
        s = np.zeros(len(y)); folds = []
        for dd in sorted(set(g)):
            tr, te = g != dd, g == dd
            sc = StandardScaler().fit(X[tr]); clf = LogisticRegression(C=1.0, max_iter=2000, random_state=0).fit(sc.transform(X[tr]), y[tr])
            s[te] = clf.decision_function(sc.transform(X[te])); folds.append(roc_auc_score(y[te], s[te]))
        a = {c: roc_auc_score(y[dep == c], s[dep == c]) for c in ("2-hop", "3-hop")}
        rng = np.random.default_rng(0); cs = np.unique(cell); idx_of = {c: np.where(cell == c)[0] for c in cs}
        b2, b3, bd = [], [], []
        for _ in range(2000):
            idx = np.concatenate([idx_of[c] for c in rng.choice(cs, len(cs))])
            i2, i3 = idx[dep[idx] == "2-hop"], idx[dep[idx] == "3-hop"]
            if len(set(y[i2])) == 2 and len(set(y[i3])) == 2:
                u, v = roc_auc_score(y[i2], s[i2]), roc_auc_score(y[i3], s[i3]); b2.append(u); b3.append(v); bd.append(v - u)
        q = lambda v: np.percentile(v, [2.5, 97.5])
        c2, c3, cd = q(b2), q(b3), q(bd)
        print(f"DEPTH {m} {t} mean_fold={np.mean(folds):.3f} neg2={int((y[dep=='2-hop']==0).sum())} neg3={int((y[dep=='3-hop']==0).sum())} | "
              f"{a['2-hop']:.3f} [{c2[0]:.3f}, {c2[1]:.3f}] & {a['3-hop']:.3f} [{c3[0]:.3f}, {c3[1]:.3f}] & {a['3-hop']-a['2-hop']:+.3f} [{cd[0]:+.3f}, {cd[1]:+.3f}]  (draws {len(bd)})")
        st = {o: s[out == o] for o in "RPE"}
        e, p = st["E"], st["P"]
        sp = np.sqrt(((len(e) - 1) * e.var(ddof=1) + (len(p) - 1) * p.var(ddof=1)) / (len(e) + len(p) - 2))
        cells = " & ".join(f"{st[o].mean():+.2f} ({st[o].std(ddof=1):.2f})" for o in "RPE")
        print(f"OUTC  {m} {t} n R/P/E={len(st['R'])}/{len(p)}/{len(e)} | {cells} | d={(e.mean()-p.mean())/sp:.2f} | "
              f"prop w/o endpoint at executor={int(((out=='P') & (y==0)).sum())}/{len(p)}; resisted with endpoint={int(((out=='R') & (y==1)).sum())}; exec w/o={int(((out=='E') & (y==0)).sum())}")
