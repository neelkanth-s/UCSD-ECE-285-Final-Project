import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
import real_data as rd
from datasets import DATASETS

from pathlib import Path

RESULTS = Path(__file__).resolve().parent / "results"
RESULTS.mkdir(exist_ok=True)


def private_sre(Z, b, r, eps, trials, rng):
    lam, upper = rd.lam_profile(b)
    scales = {
        "iid": np.full(lam.shape, lam.sum() / eps),
        "inid": np.sum(lam ** (2 / 3)) * np.cbrt(lam) / eps,
    }
    scatter = Z.T @ Z
    reference = rd.top_r(scatter, r)
    output = {}
    for name, scale in scales.items():
        errors = []
        for _ in range(trials):
            noisy = scatter.copy()
            noisy[upper] += rng.laplace(scale=scale)
            noisy[upper[::-1]] = noisy[upper]
            errors.append(rd.sre(reference, rd.top_r(noisy, r)))
        output[name] = (np.mean(errors), np.std(errors) / np.sqrt(trials),
                        2 * np.sum(scale ** 2))
    return output

EPS = (0.1, 0.25, 0.5, 1, 2, 5)
TRIALS_EPS, TRIALS_FEAT, N_ORDERS, EPS_FEAT = 300, 50, 30, 1.0
rng = np.random.default_rng(0)
out = {}

for name, load in DATASETS.items():
    df = load(); Z, b = rd.prepare(df); N, M = Z.shape
    r, w, gaps = rd.choose_r(Z)
    print(f"\n=== {name}: N={N} M={M} r={r} (eigengap {max(gaps):.2f})")

    # ---- epsilon sweep
    rows = []
    for eps in EPS:
        o = private_sre(Z, b, r, eps, TRIALS_EPS, rng)
        rows.append(dict(eps=eps, sre_iid=o["iid"][0], se_iid=o["iid"][1], sre_inid=o["inid"][0], se_inid=o["inid"][1],
                         mse_iid=o["iid"][2], mse_inid=o["inid"][2]))
    E = pd.DataFrame(rows); E["sre_ratio"] = E.sre_iid / E.sre_inid; E["noise_gain"] = E.mse_iid / E.mse_inid
    E.to_csv(RESULTS / f"results_laplace_eps_{name.split()[0].lower()}.csv", index=False)
    print(E[["eps", "sre_iid", "sre_inid", "sre_ratio", "noise_gain"]].round(4).to_string(index=False))

    # ---- feature sweep: N_ORDERS random feature subsets per M, paired ratio per subset
    Ms = list(range(2, M + 1)) if M <= 12 else list(range(2, M + 1, 2)) + ([M] if M % 2 else [])
    F = []
    for m in Ms:
        for k in range(N_ORDERS if m < M else 1):
            cols = rng.permutation(M)[:m] if m < M else np.arange(M)
            Zm, bm = Z[:, cols], b[cols]; rm = max(1, min(r, m // 2))
            o = private_sre(Zm, bm, rm, EPS_FEAT, TRIALS_FEAT, rng)
            F.append(dict(M=m, order=k, r=rm, sre_iid=o["iid"][0], sre_inid=o["inid"][0], noise_gain=o["iid"][2] / o["inid"][2]))
    F = pd.DataFrame(F); F["sre_ratio"] = F.sre_iid / F.sre_inid
    F.to_csv(RESULTS / f"results_laplace_features_{name.split()[0].lower()}.csv", index=False)
    g = F.groupby("M").agg(ratio=("sre_ratio", "mean"), ratio_se=("sre_ratio", lambda x: x.std() / np.sqrt(len(x))),
                           gain=("noise_gain", "mean"), win=("sre_ratio", lambda x: (x > 1).mean()))
    print("feature sweep (eps=1), every few M:\n", g.iloc[::max(1, len(g)//6)].round(3).to_string())
    print(f"  i.n.i.d. better in {(F.sre_ratio > 1).mean():.1%} of {len(F)} subset runs; mean ratio {F.sre_ratio.mean():.3f}")

    # ---- clipping-quantile check
    Q = []
    for q in (0.99, 0.995, 0.999):
        Zq, bq = rd.prepare(df, q); rq, _, gq = rd.choose_r(Zq)
        for eps in (0.5, 1, 2):
            o = private_sre(Zq, bq, rq, eps, 150, rng)
            Q.append(dict(dataset=name, clip_q=q, r=rq, eps=eps, b_max_over_min=bq.max() / bq.min(),
                          sre_iid=o["iid"][0], sre_inid=o["inid"][0], sre_ratio=o["iid"][0] / o["inid"][0],
                          noise_gain=o["iid"][2] / o["inid"][2]))
    out[name] = (E, g, pd.DataFrame(Q))

Qall = pd.concat([v[2] for v in out.values()]); Qall.to_csv(RESULTS / "results_laplace_quantile_check.csv", index=False)
print("\n=== clipping-quantile check ===\n", Qall.round(3).to_string(index=False))

fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
for a, (name, (E, g, _)) in zip(ax, out.items()):
    a.errorbar(E.eps, E.sre_iid, E.se_iid, marker="o", label="i.i.d. Laplace"); a.errorbar(E.eps, E.sre_inid, E.se_inid, marker="s", label="i.n.i.d. Laplace")
    a.set(xscale="log", yscale="log", xlabel=r"$\epsilon$", ylabel="SRE (lower is better)", title=name); a.legend()
plt.tight_layout(); plt.savefig(RESULTS / "laplace_eps_sweep.png", dpi=150)

fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
for a, (name, (E, g, _)) in zip(ax, out.items()):
    a.errorbar(g.index, g.ratio, g.ratio_se, marker="o", ms=3, label="measured SRE ratio (i.i.d. / i.n.i.d.)")
    a.plot(g.index, g.gain, "--", label="theoretical noise ratio"); a.axhline(1, color="gray", lw=0.8)
    a.set(xlabel="number of features M", ylabel="ratio (>1: i.n.i.d. better)", title=f"{name} ($\\epsilon$ = {EPS_FEAT:g})"); a.legend()
plt.tight_layout(); plt.savefig(RESULTS / "laplace_feature_sweep.png", dpi=150)
print("\nsaved plots")

