"""
Runtime study for Section 7.6 (replaces timing_benchmark.py).

Usage (from src):   python timing_benchmark_v2.py               (about 5-10 minutes)
                    python timing_benchmark_v2.py --plot-only   (redraw Figures 4-5 from tables/timing_v2.csv)
Close other programs while it runs.

Implementation that is timed: the grouped separable form. For each output
coordinate the kernel weights of the retained subcells (|n t - k - h| < R,
R = R_eps of Theorem 4, eps = 1e-6) are summed per input pixel; the two
row-normalized 1-D weight matrices (sparse CSR) are applied to the original
pixel matrix A. This is algebraically equal to the truncated cell-based sum
with the same cut-off set (checked below on small images).

Protocol: 3 warm-up runs, then 10 timed runs; median and interquartile range.
Timed operations: construction and normalization of the weight matrices
("build") and the two products ("apply"); the weights of all methods,
bilinear included, are built directly as sparse matrices. Disk reading and plotting are not
timed. Peak memory: separate run under tracemalloc.

E1  size sweep:  S = 4, input m = 128 ... 2048, fixed (n, q, xi)
E2  n sweep:     S = 4, m = 1024, n = 2, 5, 10, 15, 20, 30, fixed (q, xi)
E3  direct double sum of Definition 1 over all subcells (expanded matrix C),
    timed on 50 output pixels drawn uniformly at random over the whole output
    grid (seed 20261213), 1 warm-up + 5 runs, for m = 64 ... 512. Full-image
    values are estimates: (median sample time / 50) x number of output pixels
    + one-time setup (constant mean cost per pixel assumed). No fitted
    extrapolation beyond the measured sizes.

Writes  ..\\tables\\timing_v2.csv, ..\\results\\timing_v2_record.json,
        ..\\figures\\paper\\fig_timing.pdf/.png, fig_timing_n.pdf/.png
"""
import argparse
import json
import logging
import os
import platform
import sys
import time
import tracemalloc
from pathlib import Path
import numpy as np
import pandas as pd
import scipy
import rasterio
from rasterio.windows import Window
from scipy import sparse
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import symkant as sk

ap = argparse.ArgumentParser()
ap.add_argument("--root", default="..")
ap.add_argument("--max", type=int, default=2048)
ap.add_argument("--reps", type=int, default=10)
ap.add_argument("--warmup", type=int, default=3)
ap.add_argument("--plot-only", action="store_true",
                help="only redraw Figures 4 and 5 from tables/timing_v2.csv (no timing, no data needed)")
args = ap.parse_args()
ROOT = Path(args.root).resolve()
OUT = ROOT / "figures" / "paper"
OUT.mkdir(parents=True, exist_ok=True)
(ROOT / "tables").mkdir(exist_ok=True)
(ROOT / "results").mkdir(exist_ok=True)
logging.getLogger("fontTools").setLevel(logging.ERROR)
plt.rcParams.update({"font.family": "serif", "font.serif": ["cmr10", "DejaVu Serif"],
                     "mathtext.fontset": "cm", "axes.unicode_minus": False, "font.size": 9,
                     "legend.fontsize": 7, "pdf.fonttype": 42, "savefig.dpi": 300,
                     "axes.formatter.use_mathtext": True})
S, EPS = 4, 1e-6
SIZES = [m for m in (128, 256, 512, 1024, 2048) if m <= args.max]
N_SWEEP = [2, 5, 10, 15, 20, 30]
DIRECT_M = [m for m in (64, 128, 256, 512) if m <= max(SIZES)]   # sampled direct-sum sizes
OPS = {"Kc_6_50_2": (6, 50.0, 2.0, True), "Ks_15_1_1": (15, 1.0, 1.0, False)}
LABEL = {"Kc_6_50_2": r"$K_n^c$, $(n,q,\xi)=(6,50,2)$", "Ks_15_1_1": r"$K_n^s$, $(n,q,\xi)=(15,1,1)$",
         "bilinear": "bilinear (sparse)"}


# ------------------------------------------------------------------ environment
def environment():
    env = dict(python=sys.version.split()[0], numpy=np.__version__, scipy=scipy.__version__,
               platform=platform.platform(), processor=platform.processor(),
               machine=platform.machine(), logical_cpus=os.cpu_count())
    try:
        import psutil
        env["physical_cpus"] = psutil.cpu_count(logical=False)
        env["ram_GB"] = round(psutil.virtual_memory().total / 2 ** 30, 1)
    except Exception:
        pass
    try:
        cfg = np.show_config(mode="dicts")
        env["blas"] = cfg.get("Build Dependencies", {}).get("blas", {}).get("name")
        env["lapack"] = cfg.get("Build Dependencies", {}).get("lapack", {}).get("name")
    except Exception:
        pass
    for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        env[v] = os.environ.get(v, "not set")
    try:
        from threadpoolctl import threadpool_info
        env["threadpools"] = [{k: d.get(k) for k in ("internal_api", "version", "num_threads", "threading_layer")}
                              for d in threadpool_info()]
    except Exception:
        env["threadpools"] = "threadpoolctl not installed"
    if sys.platform == "win32":
        try:
            import winreg
            k = winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0")
            env["cpu_model"] = winreg.QueryValueEx(k, "ProcessorNameString")[0].strip()
        except Exception:
            pass
    return env


# ------------------------------------------------------------------ operators
def sparse_weights(t, m, n, q, xi, R, centred):
    """Grouped, truncated, row-normalized weights (len(t) x m), CSR."""
    h = 0.5 if centred else 0.0
    x = n * np.asarray(t) - h
    L = int(np.ceil(2 * R)) + 2
    k = np.floor(x - R).astype(np.int64)[:, None] + np.arange(L)[None, :]
    arg = x[:, None] - k
    ok = (np.abs(arg) < R) & (k >= 0) & (k < n * m)
    w = np.where(ok, sk.phi(arg, q, xi), 0.0)
    rows = np.broadcast_to(np.arange(len(t))[:, None], k.shape)
    W = sparse.coo_matrix((w[ok], (rows[ok], k[ok] // n)), shape=(len(t), m)).tocsr()
    W.sum_duplicates()
    return sparse.diags(1.0 / np.asarray(W.sum(axis=1)).ravel()) @ W, int(ok.sum())


def bilinear_weights(t, m):
    """Bilinear weights of sk.interp_matrix(t, m, "bilinear"), built directly in
    sparse form (same border rule and normalization, no dense intermediate)."""
    x = np.asarray(t, float) + 0.5                 # pixel centres at integers j (1-based)
    base = np.floor(x).astype(np.int64)
    j = base[:, None] + np.arange(-1, 3)[None, :]
    w = sk.k_linear(x[:, None] - j)
    ok = w != 0
    rows = np.broadcast_to(np.arange(len(x))[:, None], j.shape)
    W = sparse.coo_matrix((w[ok], (rows[ok], np.clip(j[ok], 1, m) - 1)), shape=(len(x), m)).tocsr()
    W.sum_duplicates()
    return sparse.diags(1.0 / np.asarray(W.sum(axis=1)).ravel()) @ W, 0


def timed(build, A):
    """3 warm-up + reps timed runs; returns per-run build, apply, total times."""
    for _ in range(args.warmup):
        W, _ = build()
        _ = (W @ (W @ A).T).T
    b, a = [], []
    for _ in range(args.reps):
        t0 = time.perf_counter()
        W, cells = build()
        t1 = time.perf_counter()
        _ = (W @ (W @ A).T).T
        t2 = time.perf_counter()
        b.append(t1 - t0)
        a.append(t2 - t1)
    b, a = np.array(b), np.array(a)
    tot = b + a
    def stats(x, name):
        return {f"{name}_med": float(np.median(x)), f"{name}_q1": float(np.percentile(x, 25)),
                f"{name}_q3": float(np.percentile(x, 75))}
    tracemalloc.start()
    W, cells = build()
    _ = (W @ (W @ A).T).T
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    out = stats(b, "build") | stats(a, "apply") | stats(tot, "total")
    out.update(peak_MB=peak / 2 ** 20, nnz_per_row=W.nnz / W.shape[0], cells_per_row=cells / W.shape[0])
    return out


# ------------------------------------------------------------------ figures
def make_figures(T):
    """Figures 4 and 5 of the paper from tables/timing_v2.csv (also used by --plot-only)."""
    E1, E2, D = T[T.exp == "E1"], T[T.exp == "E2"], T[T.exp == "E3_direct_sample"]
    slopes = {k: float(np.polyfit(np.log(g.out_pixels), np.log(g.total_med), 1)[0]) for k, g in E1.groupby("method")}
    M_N = int(E2.m.iloc[0])
    NSAMP = int(D.sample_pixels.iloc[0])
    col = {"Kc_6_50_2": "#d1495b", "Ks_15_1_1": "#2a9d8f", "bilinear": "0.4"}
    short = {"Kc_6_50_2": r"$K_n^c$", "Ks_15_1_1": r"$K_n^s$"}
    fig, ax = plt.subplots(figsize=(4.6, 3.2))
    for key, g in E1.groupby("method"):
        ax.errorbar(g.out_pixels, g.total_med, yerr=[g.total_med - g.total_q1, g.total_q3 - g.total_med],
                    fmt="s-" if key != "bilinear" else "o--", ms=3, color=col[key], capsize=2,
                    label=f"{LABEL[key]}, slope {slopes[key]:.2f}")
    for key in OPS:
        g = D[D.method == key]
        ax.plot(g.out_pixels, g.full_image_estimate_s, "x:", color=col[key], ms=5, lw=0.8,
                label=f"direct double sum, {short[key]} (estimate from {NSAMP} sampled pixels)")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("number of output pixels")
    ax.set_ylabel("time (s)")
    fig.legend(*ax.get_legend_handles_labels(), loc="upper center", bbox_to_anchor=(0.5, 0.0),
               ncol=1, frameon=False, fontsize=6.5)
    fig.savefig(OUT / "fig_timing.pdf", bbox_inches="tight")
    fig.savefig(OUT / "fig_timing.png", bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(4.4, 2.8))
    for tag, g in E2.groupby("method"):
        lab = r"$K_n^c$, $(q,\xi)=(50,2)$" if tag.startswith("Kc") else r"$K_n^s$, $(q,\xi)=(1,1)$"
        ax.errorbar(g.n, g.total_med, yerr=[g.total_med - g.total_q1, g.total_q3 - g.total_med], fmt="o-", ms=3,
                    capsize=2, color=col["Kc_6_50_2" if tag.startswith("Kc") else "Ks_15_1_1"], label=lab)
    ax.set_xlabel("$n$")
    ax.set_ylabel("time (s)")
    ax.set_ylim(bottom=0)
    ax.set_title(f"$S=4$, input {M_N}$\\times${M_N}, output {M_N * S}$\\times${M_N * S}", fontsize=8)
    ax.legend(frameon=False)
    fig.savefig(OUT / "fig_timing_n.pdf", bbox_inches="tight")
    fig.savefig(OUT / "fig_timing_n.png", bbox_inches="tight")
    plt.close(fig)




if args.plot_only:
    make_figures(pd.read_csv(ROOT / "tables" / "timing_v2.csv"))
    print("Redrawn figures/paper/fig_timing(.pdf/.png), fig_timing_n(.pdf/.png) from tables/timing_v2.csv")
    sys.exit(0)

# ------------------------------------------------------------------ data
with rasterio.open(ROOT / "data" / "raw" / "Berlin.tif") as ds:
    mx = max(SIZES)
    win = Window((ds.width - mx) // 2, (ds.height - mx) // 2, mx, mx)
    X = 10 * np.log10(ds.read(2, window=win).astype(np.float64))
B = float(np.abs(X).max())
env = environment()
print("Environment:", json.dumps(env, indent=1))

# check: grouped sparse = truncated cell-based double sum (small image)
rng = np.random.default_rng(1)
A = X[:6, :7]
t1, t2 = sk.output_nodes(24, 4, "D2"), sk.output_nodes(28, 4, "D2")
for key, (n, q, xi, c) in OPS.items():
    R = sk.R_eps(q, xi, B, EPS)
    W1, _ = sparse_weights(t1, 6, n, q, xi, R, c)
    W2, _ = sparse_weights(t2, 7, n, q, xi, R, c)
    h = 0.5 if c else 0.0
    k1, k2 = np.arange(6 * n), np.arange(7 * n)
    C = A[k1 // n][:, k2 // n]
    D = np.empty((24, 28))
    for i, a in enumerate(t1):
        u = np.where(np.abs(n * a - k1 - h) < R, sk.phi(n * a - k1 - h, q, xi), 0)
        for l, b in enumerate(t2):
            v = np.where(np.abs(n * b - k2 - h) < R, sk.phi(n * b - k2 - h, q, xi), 0)
            D[i, l] = u @ C @ v / (u.sum() * v.sum())
    err = float(np.abs((W1 @ A @ W2.T) - D).max())
    print(f"check {key}: max |grouped - truncated cell sum| = {err:.1e}")
    assert err < 1e-10
    env[f"check_grouped_vs_cellsum_{key}"] = err

# check: sparse bilinear builder = dense reference sk.interp_matrix
for mm in (7, 64):
    tt = sk.output_nodes(mm * S, S, "D2")
    err = float(np.abs(bilinear_weights(tt, mm)[0].toarray() - sk.interp_matrix(tt, mm, "bilinear")).max())
    print(f"check bilinear m={mm}: max |sparse - dense| = {err:.1e}")
    assert err < 1e-12
    env[f"check_bilinear_sparse_vs_dense_m{mm}"] = err

rows = []
# ------------------------------------------------------------------ E1 size sweep
print("\nE1 size sweep")
for m in SIZES:
    A = X[:m, :m]
    t = sk.output_nodes(m * S, S, "D2")
    for key, (n, q, xi, c) in OPS.items():
        R = sk.R_eps(q, xi, B, EPS)
        r = timed(lambda: sparse_weights(t, m, n, q, xi, R, c), A)
        rows.append(dict(exp="E1", method=key, m=m, n=n, q=q, xi=xi, R=R, out_pixels=(m * S) ** 2) | r)
        print(f"  {key:10s} m={m:5d}: total {r['total_med']:.4f} s (IQR {r['total_q1']:.4f}-{r['total_q3']:.4f}), peak {r['peak_MB']:.0f} MB")
    r = timed(lambda: bilinear_weights(t, m), A)
    rows.append(dict(exp="E1", method="bilinear", m=m, out_pixels=(m * S) ** 2) | r)
    print(f"  bilinear   m={m:5d}: total {r['total_med']:.4f} s")

# ------------------------------------------------------------------ E2 n sweep
M_N = min(1024, max(SIZES))
print(f"\nE2 n sweep (m = {M_N})")
A = X[:M_N, :M_N]
t = sk.output_nodes(M_N * S, S, "D2")
for (q, xi, c, tag) in ((50.0, 2.0, True, "Kc_q50_xi2"), (1.0, 1.0, False, "Ks_q1_xi1")):
    R = sk.R_eps(q, xi, B, EPS)
    for n in N_SWEEP:
        r = timed(lambda: sparse_weights(t, M_N, n, q, xi, R, c), A)
        rows.append(dict(exp="E2", method=tag, m=M_N, n=n, q=q, xi=xi, R=R, out_pixels=(M_N * S) ** 2) | r)
        print(f"  {tag:11s} n={n:3d}: total {r['total_med']:.4f} s, build {r['build_med']:.4f}, "
              f"apply {r['apply_med']:.4f}, peak {r['peak_MB']:.0f} MB, pixels/row {r['nnz_per_row']:.1f}, "
              f"cells/row {r['cells_per_row']:.1f}")

# ------------------------------------------------------------------ E3 direct double sum
# No fitted extrapolation: full-image values are (sample time / sample size) x output pixels + setup.
NSAMP, E3_REPS = 50, 5
print(f"\nE3 direct double sum ({NSAMP} sampled output pixels, 1 warm-up + {E3_REPS} runs)")
direct = []
rs = np.random.default_rng(20261213)
for key, (n, q, xi, c) in OPS.items():
    h = 0.5 if c else 0.0
    for m in DIRECT_M:
        A = X[:m, :m]
        t = sk.output_nodes(m * S, S, "D2")
        t0 = time.perf_counter()
        k = np.arange(n * m)
        C = A[k // n][:, k // n]                       # expanded cell matrix, (n m)^2 entries
        setup = time.perf_counter() - t0
        idx = rs.integers(0, m * S, size=(NSAMP, 2))   # output pixels, uniform over the whole image
        border = int(((idx < S) | (idx >= m * S - S)).any(axis=1).sum())

        def run():
            t0 = time.perf_counter()
            for i, l in idx:
                u = sk.phi(n * t[i] - k - h, q, xi)
                v = sk.phi(n * t[l] - k - h, q, xi)
                _ = u @ C @ v / (u.sum() * v.sum())   # all (n m)^2 terms of the double sum
            return time.perf_counter() - t0
        run()                                          # warm-up
        reps = np.array([run() for _ in range(E3_REPS)]) / NSAMP
        pp, q1, q3 = float(np.median(reps)), float(np.percentile(reps, 25)), float(np.percentile(reps, 75))
        direct.append(dict(method=key, m=m, n=n, out_pixels=(m * S) ** 2, cells=(n * m) ** 2, setup_s=setup,
                           per_pixel_s=pp, per_pixel_q1=q1, per_pixel_q3=q3, sample_pixels=NSAMP,
                           sample_border_pixels=border,
                           full_image_estimate_s=pp * (m * S) ** 2 + setup))
        print(f"  {key:10s} m={m:4d}: per pixel {pp * 1e3:.3f} ms (IQR {q1 * 1e3:.3f}-{q3 * 1e3:.3f}), "
              f"setup {setup:.3f} s, estimate {pp * (m * S) ** 2 + setup:.0f} s")
D = pd.DataFrame(direct)
T = pd.concat([pd.DataFrame(rows), D.assign(exp="E3_direct_sample")], ignore_index=True)
T.to_csv(ROOT / "tables" / "timing_v2.csv", index=False)

# ------------------------------------------------------------------ summary + record
E1 = T[T.exp == "E1"]
E2 = T[T.exp == "E2"]
slopes = {k: float(np.polyfit(np.log(g.out_pixels), np.log(g.total_med), 1)[0]) for k, g in E1.groupby("method")}
big = E1[E1.m == max(SIZES)].set_index("method").total_med.to_dict()
mD = max(DIRECT_M)
ratio = {}
for key in OPS:
    est = D[(D.method == key) & (D.m == mD)].full_image_estimate_s.iloc[0]
    sepv = E1[(E1.method == key) & (E1.m == mD)].total_med.iloc[0]
    ratio[key] = dict(m=mD, direct_estimate_s=float(est), separable_measured_s=float(sepv), ratio=float(est / sepv))
cols = ["method", "m", "n", "build_med", "apply_med", "total_med", "total_q1", "total_q3", "peak_MB",
        "nnz_per_row", "cells_per_row"]
record = dict(environment=env,
              protocol=dict(warmup=args.warmup, reps=args.reps, statistic="median, IQR", S=S, eps=EPS,
                            timed="weight construction + normalization (build), two sparse products (apply); no disk I/O",
                            dtype="float64", representation="scipy.sparse CSR weights, dense A and output",
                            peak_memory="tracemalloc, separate run",
                            direct_sample=f"{NSAMP} output pixels uniform at random over the whole output grid, "
                                          f"seed 20261213, 1 warm-up + {E3_REPS} runs, median",
                            direct_estimate="(median sample time / sample size) x number of output pixels + one-time setup;"
                                            " assumes a constant mean cost per pixel; not a measured full-image run"),
              E1_slopes=slopes, E1_total_at_max_s=big,
              E1=E1[cols].to_dict(orient="records"),
              E2_n_sweep=E2[cols].to_dict(orient="records"),
              E3_direct=D.to_dict(orient="records"),
              direct_vs_separable_at_largest_direct_size=ratio)
(ROOT / "results" / "timing_v2_record.json").write_text(json.dumps(record, indent=2))

make_figures(T)
print("\nSlopes (E1):", {k: round(v, 3) for k, v in slopes.items()})
print("Totals at largest size (s):", {k: round(v, 4) for k, v in big.items()})
print(f"Direct sum vs separable at m = {mD}:",
      {k: f"{v['direct_estimate_s']:.0f} s vs {v['separable_measured_s']:.4f} s (x{v['ratio']:.1e})" for k, v in ratio.items()})
print("Saved tables/timing_v2.csv, results/timing_v2_record.json, figures/paper/fig_timing(.pdf/.png), fig_timing_n(.pdf/.png)")
