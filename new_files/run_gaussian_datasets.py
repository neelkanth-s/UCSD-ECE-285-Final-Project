"""
Gaussian i.i.d. vs i.n.i.d. DP-PCA on the two datasets. Produces:
  gaussian_eps_sweep.png        SRE vs epsilon (all features)
  gaussian_feature_sweep.png    i.i.d./i.n.i.d. SRE ratio vs number of features (eps = 1), with the theoretical noise gain
  results_gaussian_*.csv, results_gaussian_quantile_check.csv
Settings: delta = 1/N^2; clipping quantile 0.995 (checked at 0.99 and 0.999); rank r from the largest eigengap.
"""
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
import real_data as rd
from datasets import DATASETS

EPS = (0.1, 0.25, 0.5, 1, 2, 5)
TRIALS_EPS, TRIALS_FEAT, N_ORDERS, EPS_FEAT = 300, 50, 30, 1.0
rng = np.random.default_rng(0)
out = {}

for name, load in DATASETS.items():
    df = load(); Z, b = rd.prepare(df); N, M = Z.shape; delta = 1.0 / N**2
    r, w, gaps = rd.choose_r(Z)
    print(f"\n=== {name}: N={N} M={M} r={r} (eigengap {max(gaps):.2f})")

    # ---- epsilon sweep
    rows = []
    for eps in EPS:
        o = rd.private_sre(Z, b, r, eps, delta, TRIALS_EPS, rng)
        rows.append(dict(eps=eps, sre_iid=o["iid"][0], se_iid=o["iid"][1], sre_inid=o["inid"][0], se_inid=o["inid"][1],
                         mse_iid=o["iid"][2], mse_inid=o["inid"][2]))
    E = pd.DataFrame(rows); E["sre_ratio"] = E.sre_iid / E.sre_inid; E["noise_gain"] = E.mse_iid / E.mse_inid
    E.to_csv(f"results_gaussian_eps_{name.split()[0].lower()}.csv", index=False)
    print(E[["eps", "sre_iid", "sre_inid", "sre_ratio", "noise_gain"]].round(4).to_string(index=False))

    # ---- feature sweep: N_ORDERS random feature subsets per M, paired ratio per subset
    Ms = list(range(2, M + 1)) if M <= 12 else list(range(2, M + 1, 2)) + ([M] if M % 2 else [])
    F = []
    for m in Ms:
        for k in range(N_ORDERS if m < M else 1):
            cols = rng.permutation(M)[:m] if m < M else np.arange(M)
            Zm, bm = Z[:, cols], b[cols]; rm = max(1, min(r, m // 2))
            o = rd.private_sre(Zm, bm, rm, EPS_FEAT, delta, TRIALS_FEAT, rng)
            F.append(dict(M=m, order=k, r=rm, sre_iid=o["iid"][0], sre_inid=o["inid"][0], noise_gain=o["iid"][2] / o["inid"][2]))
    F = pd.DataFrame(F); F["sre_ratio"] = F.sre_iid / F.sre_inid
    F.to_csv(f"results_gaussian_features_{name.split()[0].lower()}.csv", index=False)
    g = F.groupby("M").agg(ratio=("sre_ratio", "mean"), ratio_se=("sre_ratio", lambda x: x.std() / np.sqrt(len(x))),
                           gain=("noise_gain", "mean"), win=("sre_ratio", lambda x: (x > 1).mean()))
    print("feature sweep (eps=1), every few M:\n", g.iloc[::max(1, len(g)//6)].round(3).to_string())
    print(f"  i.n.i.d. better in {(F.sre_ratio > 1).mean():.1%} of {len(F)} subset runs; mean ratio {F.sre_ratio.mean():.3f}")

    # ---- clipping-quantile check
    Q = []
    for q in (0.99, 0.995, 0.999):
        Zq, bq = rd.prepare(df, q); rq, _, gq = rd.choose_r(Zq)
        for eps in (0.5, 1, 2):
            o = rd.private_sre(Zq, bq, rq, eps, delta, 150, rng)
            Q.append(dict(dataset=name, clip_q=q, r=rq, eps=eps, b_max_over_min=bq.max() / bq.min(),
                          sre_iid=o["iid"][0], sre_inid=o["inid"][0], sre_ratio=o["iid"][0] / o["inid"][0],
                          noise_gain=o["iid"][2] / o["inid"][2]))
    out[name] = (E, g, pd.DataFrame(Q))

Qall = pd.concat([v[2] for v in out.values()]); Qall.to_csv("results_gaussian_quantile_check.csv", index=False)
print("\n=== clipping-quantile check ===\n", Qall.round(3).to_string(index=False))

fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
for a, (name, (E, g, _)) in zip(ax, out.items()):
    a.errorbar(E.eps, E.sre_iid, E.se_iid, marker="o", label="i.i.d. Gaussian"); a.errorbar(E.eps, E.sre_inid, E.se_inid, marker="s", label="i.n.i.d. Gaussian")
    a.set(xscale="log", yscale="log", xlabel=r"$\epsilon$", ylabel="SRE (lower is better)", title=name); a.legend()
plt.tight_layout(); plt.savefig("gaussian_eps_sweep.png", dpi=150)

fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
for a, (name, (E, g, _)) in zip(ax, out.items()):
    a.errorbar(g.index, g.ratio, g.ratio_se, marker="o", ms=3, label="measured SRE ratio (i.i.d. / i.n.i.d.)")
    a.plot(g.index, g.gain, "--", label="theoretical noise ratio"); a.axhline(1, color="gray", lw=0.8)
    a.set(xlabel="number of features M", ylabel="ratio (>1: i.n.i.d. better)", title=f"{name} ($\\epsilon$ = {EPS_FEAT:g})"); a.legend()
plt.tight_layout(); plt.savefig("gaussian_feature_sweep.png", dpi=150)
print("\nsaved plots")
