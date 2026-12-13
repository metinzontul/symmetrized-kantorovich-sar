"""
Section 7.5: checks of the theory on the low-resolution test patches A (the
reference B is not used here).

Usage (from src):   python theory_checks.py            (D2, S=2, VV by default)
                    python theory_checks.py --model D1 --S 2 --band VV
Runtime: a few minutes.

(i)   L2 error ||K f_Ac - f_Ac||_{L2(Qc)} against n, slope vs -1/2 and the bound of
      the Corollary on quantitative rates. A_c is the central 16 x 16 block of each
      low-resolution image A; the operator is applied to the cropped image A_c on
      its own domain Qc = [0,16]^2, with its own cells and boundary normalization
      (midpoint rule, max(16, 8n) points per pixel and coordinate).
(ii)  truncation error max |K - K_R| on the output grid against the bound
      2 B d W Delta^d exp(-2 xi R) of the truncation theorem.
(iii) 1 - cSSIM against the squared L2 error / |Q|, with the bound of the
      cSSIM proposition, c1 = (0.01 L_A)^2, c2 = (0.03 L_A)^2.
Operators: K^s and K^c with q = xi = 1 and with the parameters locked in
results/selected_<cfg>.json (if present).
"""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.integrate import quad
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import symkant as sk

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="D2", choices=["D1", "D2"])
ap.add_argument("--S", type=int, default=2)
ap.add_argument("--band", default="VV", choices=["VV", "VH"])
ap.add_argument("--patches", type=int, default=20)
ap.add_argument("--root", default="..")
args = ap.parse_args()
ROOT = Path(args.root).resolve()
RDIR, TDIR, FDIR = ROOT / "results", ROOT / "tables", ROOT / "figures"
CFG = f"{args.model}_S{args.S}_{args.band}"
N_LIST = [1, 2, 4, 8, 16, 32]
BLOCK = 16


def m_p(p, q, xi):
    A = np.sinh(2 * xi) * max(q, 1 / q)
    f = lambda z: min(0.5, A * np.exp(-2 * xi * max(abs(z) - 1, 0))) * (1 + abs(z)) ** p
    return 2 * sum(quad(f, a, b, limit=500)[0] for a, b in [(0, 1), (1, 5), (5, 400)])


# ---- low-resolution test patches A (dB)
meta = pd.read_csv(RDIR / "patch_list.csv")
ch = 0 if args.band == "VV" else 1
As = []
for f in sorted((ROOT / "data" / "patches").glob("*.npz")):
    if meta.loc[meta.scene == f.stem, "split"].iloc[0] != "test":
        continue
    B = 10 * np.log10(np.load(f)["sigma0"][:, ch].astype(np.float64))
    deg = sk.degrade_D1 if args.model == "D1" else sk.degrade_D2
    As += [deg(b, args.S) for b in B]
rng = np.random.default_rng(20261211)
As = [As[i] for i in rng.choice(len(As), size=min(args.patches, len(As)), replace=False)]

ops = {"K^s, q=xi=1": ("s", 1.0, 1.0), "K^c, q=xi=1": ("c", 1.0, 1.0)}
sf = RDIR / f"selected_{CFG}.json"
if sf.exists():
    sel = json.loads(sf.read_text())
    ops["K^s, selected (q,xi)"] = ("s", sel["K_selected"]["q"], sel["K_selected"]["xi"])
    if "Kc_selected" in sel:
        ops["K^c, selected (q,xi)"] = ("c", sel["Kc_selected"]["q"], sel["Kc_selected"]["xi"])

rows_i, rows_iii = [], []
for name, (typ, q, xi) in ops.items():
    cen = typ == "c"
    D, m2 = sk.Delta_numeric(q, xi), m_p(2, q, xi)
    for a_full in As:
        r0 = (a_full.shape[0] - BLOCK) // 2
        A = a_full[r0:r0 + BLOCK, r0:r0 + BLOCK]
        LA = A.max() - A.min()
        for n in N_LIST:
            G = max(16, 8 * n)
            t = (np.arange(BLOCK * G) + 0.5) / G
            W = sk.K_matrix(t, BLOCK, n, q, xi, centred=cen)
            K = W @ A @ W.T
            idx = np.floor(t).astype(int)
            F = A[np.ix_(idx, idx)]
            E2 = float(((K - F) ** 2).mean() * BLOCK * BLOCK)          # ||.||_{L2}^2
            bound = D * m2 * LA * np.sqrt(2 * BLOCK * BLOCK / n)
            rows_i.append(dict(operator=name, n=n, L2=np.sqrt(E2), bound=bound))
            # (iii) global cSSIM on the same grid
            c1, c2 = (0.01 * LA) ** 2, (0.03 * LA) ** 2
            mf, mg = F.mean(), K.mean()
            vf, vg = F.var(), K.var()
            cov = ((F - mf) * (K - mg)).mean()
            cssim = (2 * mf * mg + c1) / (mf ** 2 + mg ** 2 + c1) * (2 * cov + c2) / (vf + vg + c2)
            rows_iii.append(dict(operator=name, n=n, one_minus_cssim=1 - cssim,
                                 mse=E2 / BLOCK ** 2, bound=(1 / c1 + 1 / c2) * E2 / BLOCK ** 2))
    print(f"  {name}: done")

Ri, Riii = pd.DataFrame(rows_i), pd.DataFrame(rows_iii)
summary = []
fig, ax = plt.subplots(figsize=(6, 4))
for name, g in Ri.groupby("operator", sort=False):
    mean = g.groupby("n").L2.mean()
    slope = np.polyfit(np.log(mean.index[2:]), np.log(mean.values[2:]), 1)[0]
    summary.append(dict(operator=name, slope_L2=slope, bound_holds=bool((g.L2 <= g.bound).all()),
                        max_ratio_err_to_bound=float((g.L2 / g.bound).max())))
    ax.loglog(mean.index, mean.values, "o-", ms=3, label=f"{name} (slope {slope:.2f})")
n = np.array(N_LIST, float)
ax.loglog(n, Ri.groupby("n").L2.mean().iloc[0] * n ** -0.5, "k--", lw=1, label=r"$n^{-1/2}$")
ax.set_xlabel("n")
ax.set_ylabel(r"$\|K_n f_A - f_A\|_{L^2}$ (mean over patches)")
ax.set_title(f"{CFG}: L2 convergence to $f_A$")
ax.legend(fontsize=7)
FDIR.mkdir(exist_ok=True)
fig.savefig(FDIR / f"check_L2_rate_{CFG}.png", dpi=150, bbox_inches="tight")
plt.close(fig)

fig, ax = plt.subplots(figsize=(5, 4))
ax.loglog(Riii.mse, Riii.one_minus_cssim, ".", ms=3, alpha=0.5, label="patches, all n")
x = np.logspace(np.log10(Riii.mse.min()), np.log10(Riii.mse.max()), 50)
ax.set_xlabel(r"$\|K_nf_A-f_A\|_{L^2}^2/|Q|$")
ax.set_ylabel(r"$1-\mathrm{cSSIM}$")
ax.set_title(f"{CFG}: cSSIM vs L2 error")
fig.savefig(FDIR / f"check_cssim_{CFG}.png", dpi=150, bbox_inches="tight")
plt.close(fig)
cssim_ok = bool((Riii.one_minus_cssim <= Riii.bound * (1 + 1e-9)).all())

# (ii) truncation on one full patch
A = As[0]
t = sk.output_nodes(A.shape[0] * args.S, args.S, args.model)
rows_ii = []
for name, (typ, q, xi) in ops.items():
    cen = typ == "c"
    nsel = 4
    full = sk.K_matrix(t, A.shape[0], nsel, q, xi, None, cen)
    Kfull = full @ A @ full.T
    Bb, D, W = np.abs(A).max(), sk.Delta_numeric(q, xi), sk.W_const(q, xi)
    for R in [2, 3, 4, 6, 8, 10, 12]:
        WR = sk.K_matrix(t, A.shape[0], nsel, q, xi, R, cen)
        err = np.abs(WR @ A @ WR.T - Kfull).max()
        rows_ii.append(dict(operator=name, n=nsel, R=R, observed=err,
                            bound=2 * Bb * 2 * W * D ** 2 * np.exp(-2 * xi * R)))
Rii = pd.DataFrame(rows_ii)

TDIR.mkdir(exist_ok=True)
Ri.to_csv(TDIR / f"check_L2_{CFG}.csv", index=False)
Rii.to_csv(TDIR / f"check_truncation_{CFG}.csv", index=False)
Riii.to_csv(TDIR / f"check_cssim_{CFG}.csv", index=False)
pd.set_option("display.width", 200)
print("\n(i) L2 rate (theory: slope -0.5, bound must hold)\n", pd.DataFrame(summary).round(4).to_string(index=False))
print("\n(ii) truncation: observed <= bound for all R:", bool((Rii.observed <= Rii.bound).all()))
print(Rii.pivot_table(index="R", columns="operator", values="observed").to_string(float_format=lambda v: f"{v:.1e}"))
print("\n(iii) 1 - cSSIM <= (1/c1 + 1/c2) ||e||^2/|Q| for all patches and n:", cssim_ok)
print(f"\nSaved tables/check_*_{CFG}.csv and figures/check_*_{CFG}.png")
