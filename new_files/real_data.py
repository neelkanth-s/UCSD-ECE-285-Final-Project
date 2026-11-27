"""
Gaussian i.i.d. vs i.n.i.d. DP-PCA on real, continuous-feature datasets.

Pipeline (neighbouring datasets = add/remove one record):
  1. keep continuous columns only
  2. centre and scale each column with PUBLIC constants (assumption: mean_i, s_i are public prior knowledge)
  3. clip each coordinate of every record to [-b_i, b_i]; b_i = clip_q-quantile of |z_i| in units of s_i
     (the bound b_i is the public clipping level; heavy-tailed features get a larger b_i -> sensitivity disparity)
  4. query = upper triangle of R = sum_n z_n z_n^T  (K = M(M+1)/2 coordinates);  lambda_ij = b_i * b_j
     The vertex z = (+-b_i) attains every |z_i z_j| = b_i b_j at once, so Delta_2 = ||lambda||_2 exactly.
  5. i.i.d. Gaussian: sigma = ||lambda||_2 / mu0          (Lemma 1)
     i.n.i.d. Gaussian: sigma_i^2 = lambda_i ||lambda||_1 / mu0^2   (Theorem 4)
  6. metric: subspace recovery error of the top-r eigenspace vs the NON-private top-r eigenspace of the same clipped R
"""
import numpy as np, pandas as pd
from scipy.stats import norm
from scipy.optimize import brentq

def mu0(eps, delta):
    f = lambda m: norm.sf(eps/m - m/2) - np.exp(eps)*norm.sf(eps/m + m/2) - delta
    return brentq(f, 1e-6, 100.0, xtol=1e-12)

def prepare(df, clip_q=0.995):
    """df: continuous columns only. Returns Z (N x M, clipped, scaled) and bounds b (in scaled units)."""
    X = df.to_numpy(float)
    Zs = (X - X.mean(0)) / X.std(0)
    b = np.quantile(np.abs(Zs), clip_q, axis=0)
    return np.clip(Zs, -b, b), b

def lam_profile(b):
    iu = np.triu_indices(len(b))
    return b[iu[0]] * b[iu[1]], iu

def sigma_iid(lam, eps, delta):
    return np.full(len(lam), np.linalg.norm(lam) / mu0(eps, delta))

def sigma_inid(lam, eps, delta):
    return np.sqrt(lam * lam.sum()) / mu0(eps, delta)

def top_r(S, r):
    w, V = np.linalg.eigh(S)
    return V[:, np.argsort(w)[::-1][:r]]

def sre(U, Uh):
    return np.linalg.norm(U - Uh @ (Uh.T @ U)) / np.linalg.norm(U)

def choose_r(Z, rmax=5):
    """rank with the largest eigengap w_r / w_{r+1}, searched over r = 1..min(rmax, M//2)"""
    w = np.sort(np.linalg.eigvalsh(Z.T @ Z))[::-1]
    rmax = min(rmax, len(w) // 2)
    gaps = [w[i-1]/w[i] for i in range(1, rmax+1)]
    return int(np.argmax(gaps)) + 1, w, gaps

def private_sre(Z, b, r, eps, delta, trials, rng):
    M = Z.shape[1]; lam, iu = lam_profile(b)
    R = Z.T @ Z; U = top_r(R, r)
    out = {}
    for name, fn in [("iid", sigma_iid), ("inid", sigma_inid)]:
        s = fn(lam, eps, delta); e = []
        for _ in range(trials):
            Rn = np.zeros((M, M)); Rn[iu] = R[iu] + rng.normal(0, s)
            Rn = Rn + Rn.T - np.diag(np.diag(Rn))
            e.append(sre(U, top_r(Rn, r)))
        out[name] = (np.mean(e), np.std(e)/np.sqrt(trials), float((s**2).sum()))
    return out

def sweeps(df, r=None, delta=None, eps_list=(0.1, 0.25, 0.5, 1, 2, 5), eps_fixed=1.0,
           trials=200, n_orders=5, clip_q=0.995, seed=0):
    rng = np.random.default_rng(seed)
    Z, b = prepare(df, clip_q); N, M = Z.shape
    delta = delta or 1.0/N**2
    if r is None: r, w, gaps = choose_r(Z)
    rows = []
    for eps in eps_list:
        o = private_sre(Z, b, r, eps, delta, trials, rng)
        rows.append(dict(sweep="eps", M=M, eps=eps, r=r, **{f"{n}_{k}": v for k, t in o.items() for n, v in zip(("sre","se","mse"), t)}))
    for m in range(2, M + 1):
        for _ in range(n_orders if m < M else 1):
            cols = rng.permutation(M)[:m] if m < M else np.arange(M)
            Zm, bm = Z[:, cols], b[cols]
            rm = min(r, m - 1)
            o = private_sre(Zm, bm, rm, eps_fixed, delta, max(trials // 2, 20), rng)
            rows.append(dict(sweep="features", M=m, eps=eps_fixed, r=rm, **{f"{n}_{k}": v for k, t in o.items() for n, v in zip(("sre","se","mse"), t)}))
    d = pd.DataFrame(rows); d["mse_gain"] = d.mse_iid / d.mse_inid; d["sre_ratio"] = d.sre_iid / d.sre_inid
    return d, dict(N=N, M=M, r=r, delta=delta, b=b)
