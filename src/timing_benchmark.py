"""
Runtime of the truncated separable implementation (Theorem 4, Remark 6)
against the direct double sum of Definition 1 (the form used in
Costarelli-Piconi).

Usage (from src):   python timing_benchmark.py            (about 5-10 minutes)
Input: a 2048 x 2048 window of Berlin.tif (VV, dB), cut into the sizes below.
For S = 4 and input sizes m = 128 ... 2048 (output 512^2 ... 8192^2 pixels):
  * build:  sparse 1-D weight matrices with the radius R_eps of Theorem 4
  * apply:  W1 @ A @ W2^T with sparse W1, W2
The direct double sum is timed on a sample of output pixels and extrapolated
(its cost per pixel is proportional to the number of subcells, n^2 m^2).
Correctness: the sparse result equals the dense one up to eps = 1e-6.
Writes tables/timing.csv and figures/paper/fig_timing.pdf/.png
"""
import argparse
import logging
import time
from pathlib import Path
import numpy as np
import pandas as pd
import rasterio
from rasterio.windows import Window
from scipy import sparse
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import symkant as sk

logging.getLogger("fontTools").setLevel(logging.ERROR)
plt.rcParams.update({"font.family": "serif", "font.serif": ["cmr10", "DejaVu Serif"],
                     "mathtext.fontset": "cm", "axes.unicode_minus": False, "font.size": 9,
                     "legend.fontsize": 7.5, "pdf.fonttype": 42, "savefig.dpi": 300,
                     "axes.formatter.use_mathtext": True})
ap = argparse.ArgumentParser()
ap.add_argument("--max", type=int, default=2048, help="largest input size m (default 2048)")
ap.add_argument("--root", default="..")
args = ap.parse_args()
ROOT = Path(args.root).resolve()
OUT = ROOT / "figures" / "paper"
OUT.mkdir(parents=True, exist_ok=True)
S, EPS = 4, 1e-6
SIZES = [m for m in (128, 256, 512, 1024, 2048) if m <= args.max]
OPS = {r"$K_n^c$, $(n,q,\xi)=(6,50,2)$": (6, 50.0, 2.0, True),
       r"$K_n^s$, $(n,q,\xi)=(15,1,1)$": (15, 1.0, 1.0, False)}


def sparse_weights(t, m, n, q, xi, R, centred):
    """Row-normalized sparse matrix (len(t) x m) of K_n^s / K_n^c, kernel
    restricted to |n t - k - h| < R (Theorem 4). Cost O(len(t) * R)."""
    h = 0.5 if centred else 0.0
    x = n * np.asarray(t) - h
    L = int(np.ceil(2 * R)) + 2
    k = np.floor(x - R).astype(np.int64)[:, None] + np.arange(L)[None, :]
    arg = x[:, None] - k
    ok = (np.abs(arg) < R) & (k >= 0) & (k < n * m)
    w = np.where(ok, sk.phi(arg, q, xi), 0.0)
    rows = np.repeat(np.arange(len(t)), L).reshape(len(t), L)
    W = sparse.coo_matrix((w[ok], (rows[ok], (k[ok] // n))), shape=(len(t), m)).tocsr()
    W.sum_duplicates()
    return sparse.diags(1.0 / np.asarray(W.sum(axis=1)).ravel()) @ W


def bilinear_sparse(t, m):
    return sparse.csr_matrix(sk.interp_matrix(t, m, "bilinear"))


def timed(f, reps=3):
    best = []
    for _ in range(reps):
        a = time.perf_counter()
        out = f()
        best.append(time.perf_counter() - a)
    return out, float(np.median(best))


# ---- data: central 2048 x 2048 window of Berlin VV (band 2), in dB
with rasterio.open(ROOT / "data" / "raw" / "Berlin.tif") as ds:
    H, W_ = ds.height, ds.width
    mx = max(SIZES)
    win = Window((W_ - mx) // 2, (H - mx) // 2, mx, mx)
    X = 10 * np.log10(ds.read(2, window=win).astype(np.float64))
print(f"Berlin window {X.shape}, range {X.min():.1f} .. {X.max():.1f} dB")

rows = []
for name, (n, q, xi, cen) in OPS.items():
    R = sk.R_eps(q, xi, float(np.abs(X).max()), EPS)
    for m in SIZES:
        A = X[:m, :m]
        t = sk.output_nodes(m * S, S, "D2")
        Wm, tb = timed(lambda: sparse_weights(t, m, n, q, xi, R, cen))
        out, ta = timed(lambda: (Wm @ (Wm @ A).T).T)
        rows.append(dict(method=name, m=m, out_pixels=(m * S) ** 2, R=R, build_s=tb, apply_s=ta,
                         total_s=tb + ta, nnz_per_row=Wm.nnz / Wm.shape[0]))
        print(f"  {name:28s} m={m:5d} output {m * S}^2: build {tb:.3f} s, apply {ta:.3f} s")
        if m == 128:      # correctness against the dense separable form
            Wd = sk.K_matrix(t, m, n, q, xi, None, cen)
            err = np.abs(Wd @ A @ Wd.T - out).max()
            print(f"    max |sparse - dense| = {err:.1e} (must be <= {EPS})")
            assert err <= EPS
    # direct double sum (Definition 1) on a sample of 50 output pixels, m = 64
    m = 64
    A = X[:m, :m]
    t = sk.output_nodes(m * S, S, "D2")
    idx = np.random.default_rng(0).choice(m * S, size=50)
    h = 0.5 if cen else 0.0
    k = np.arange(n * m)
    C = A[k // n][:, k // n]
    a = time.perf_counter()
    for i in idx:
        w = np.outer(sk.phi(n * t[i] - k - h, q, xi), sk.phi(n * t[(i * 7) % len(t)] - k - h, q, xi))
        _ = (w * C).sum() / w.sum()
    per_pixel = (time.perf_counter() - a) / len(idx)
    for mm in SIZES:     # cost per pixel scales with the number of subcells (n m)^2
        est = per_pixel * (mm / m) ** 2 * (mm * S) ** 2
        rows.append(dict(method=name + " direct (extrapolated)", m=mm, out_pixels=(mm * S) ** 2,
                         R=np.nan, build_s=np.nan, apply_s=np.nan, total_s=est, nnz_per_row=np.nan))
for m in SIZES:
    A = X[:m, :m]
    t = sk.output_nodes(m * S, S, "D2")
    Wb, tb = timed(lambda: bilinear_sparse(t, m))
    _, ta = timed(lambda: (Wb @ (Wb @ A).T).T)
    rows.append(dict(method="Bilinear", m=m, out_pixels=(m * S) ** 2, R=np.nan, build_s=tb,
                     apply_s=ta, total_s=tb + ta, nnz_per_row=Wb.nnz / Wb.shape[0]))

T = pd.DataFrame(rows)
(ROOT / "tables").mkdir(exist_ok=True)
T.to_csv(ROOT / "tables" / "timing.csv", index=False)

fig, ax = plt.subplots(figsize=(4.2, 3.0))
style = {0: ("#d1495b", "s-"), 1: ("#2a9d8f", "^-")}
for i, name in enumerate(OPS):
    g = T[T.method == name]
    slope = np.polyfit(np.log(g.out_pixels), np.log(g.total_s), 1)[0]
    col, st = style[i]
    ax.loglog(g.out_pixels, g.total_s, st, ms=3.5, color=col, label=f"{name}, slope {slope:.2f}")
    g = T[T.method == name + " direct (extrapolated)"]
    ax.loglog(g.out_pixels, g.total_s, ":", color=col, lw=1, label=f"direct sum (extrapolated)")
g = T[T.method == "Bilinear"]
ax.loglog(g.out_pixels, g.total_s, "o--", ms=3, color="0.4", label="bilinear (sparse)")
ax.set_xlabel("number of output pixels")
ax.set_ylabel("time (s)")
ax.legend(frameon=False, fontsize=6.5)
fig.savefig(OUT / "fig_timing.pdf", bbox_inches="tight")
fig.savefig(OUT / "fig_timing.png", bbox_inches="tight")
pd.set_option("display.width", 200)
print("\n", T.pivot_table(index="m", columns="method", values="total_s").to_string(float_format=lambda v: f"{v:.3g}"))
for name in OPS:
    g = T[T.method == name]
    print(f"{name}: log-log slope of total time vs output pixels = "
          f"{np.polyfit(np.log(g.out_pixels), np.log(g.total_s), 1)[0]:.2f} (linear cost: 1)")
print("Saved tables/timing.csv and figures/paper/fig_timing.pdf/.png")
