"""
Experiment 1a: rescaling of Sentinel-1 patches (Sections 7.2-7.4).

Usage (from src):
    python run_rescaling.py --model D1 --S 2 --band VV
Options:
    --reselect      redo the parameter search even if a locked selection exists
    --quick         small grid, for a first trial run only

Stage 1 (validation scenes only): score every candidate by mean SSIM and select
    * K_n^s, full family (q, xi, n)
    * K_n^s with q = xi = 1 (operator of Costarelli-Piconi), n only
    * K_n^c (cell-centred kernel phi(nt-k-1/2)), full family and q = xi = 1
    * sampling Kantorovich, w
    * the best classical method (reference for the statistical tests)
  The selection is written to results/selected_<config>.json and LOCKED: later
  runs reuse it unless --reselect is given.
Stage 2 (test scenes): evaluate every method once with the locked parameters.

Selection score: mean over validation scenes of the per-scene mean SSIM.
Ties (difference < 1e-6): smallest n, then smallest q, then smallest xi
(smallest w for sampling Kantorovich).
"""
import argparse
import json
import time
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
import symkant as sk

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="D1", choices=["D1", "D2"])
ap.add_argument("--S", type=int, default=2, choices=[2, 3, 4])
ap.add_argument("--band", default="VV", choices=["VV", "VH"])
ap.add_argument("--reselect", action="store_true")
ap.add_argument("--quick", action="store_true")
ap.add_argument("--root", default="..")
args = ap.parse_args()

ROOT = Path(args.root).resolve()
PDIR, RDIR, TDIR = ROOT / "data" / "patches", ROOT / "results", ROOT / "tables"
for d in (RDIR, TDIR):
    d.mkdir(exist_ok=True)
CFG = f"{args.model}_S{args.S}_{args.band}"
EPS = 1e-6
TIE = 1e-6

if args.quick:
    N_GRID, Q_GRID, XI_GRID, W_GRID = [1, 2, 3, 5, 8, 15], [1, 5, 50], [0.5, 1, 2], [2, 4, 8, 16]
else:
    N_GRID = list(range(1, 13)) + [15, 20, 25, 30]
    Q_GRID = [1, 1.5, 2, 3, 5, 10, 20, 50]
    XI_GRID = [0.25, 0.5, 1, 2]
    W_GRID = list(range(2, 31))
CLASSICAL = ["nearest", "bilinear", "bicubic", "lanczos3"]


# ---------------------------------------------------------------- data
def load(split):
    """Reference patches B (dB), low-resolution A (dB), scene labels."""
    ch = 0 if args.band == "VV" else 1
    Bs, scenes, ids = [], [], []
    for f in sorted(PDIR.glob("*.npz")):
        d = np.load(f)
        meta = pd.read_csv(RDIR / "patch_list.csv")
        sp = meta.loc[meta.scene == f.stem, "split"].iloc[0]
        if sp != split:
            continue
        lin = d["sigma0"][:, ch].astype(np.float64)
        Bs.append(10 * np.log10(lin))
        scenes += [f.stem] * len(lin)
        ids += list(range(len(lin)))
    B = np.concatenate(Bs)
    deg = sk.degrade_D1 if args.model == "D1" else sk.degrade_D2
    A = np.stack([deg(b, args.S) for b in B])
    return B, A, np.array(scenes), np.array(ids)


def nodes(B):
    M, N = B.shape[1:]
    return sk.output_nodes(M, args.S, args.model), sk.output_nodes(N, args.S, args.model)


def scene_mean(values, scenes):
    """Mean over scenes of the per-scene mean (each scene has equal weight)."""
    return float(np.mean([values[scenes == s].mean() for s in np.unique(scenes)]))


# ---------------------------------------------------------------- methods
def matrices(method, params, t1, t2, m1, m2, Bbound):
    if method in ("K", "Kc"):
        n, q, xi = params["n"], params["q"], params["xi"]
        R = sk.R_eps(q, xi, Bbound, EPS)
        c = method == "Kc"
        return sk.K_matrix(t1, m1, n, q, xi, R, c), sk.K_matrix(t2, m2, n, q, xi, R, c)
    if method == "SK":
        return sk.sk_matrix(t1, m1, params["w"]), sk.sk_matrix(t2, m2, params["w"])
    return sk.interp_matrix(t1, m1, method), sk.interp_matrix(t2, m2, method)


def run(method, params, A, t1, t2, Bbound):
    W1, W2 = matrices(method, params, t1, t2, A.shape[1], A.shape[2], Bbound)
    return sk.apply_sep(W1, A, W2)


# ---------------------------------------------------------------- stage 1
sel_file = RDIR / f"selected_{CFG}.json"
if sel_file.exists() and not args.reselect:
    selected = json.loads(sel_file.read_text())
    print(f"Using LOCKED selection {sel_file.name}")
else:
    Bv, Av, sv, _ = load("val")
    t1, t2 = nodes(Bv)
    Bbound = float(np.abs(Av).max())        # B of Theorem 4, conservative over all patches
    print(f"[{CFG}] validation: {len(Bv)} patches from {sorted(set(sv))}")
    rows = []
    t0 = time.time()
    c = 0
    total = 2 * len(N_GRID) * len(Q_GRID) * len(XI_GRID)
    for meth in ("K", "Kc"):
        for q in Q_GRID:
            for xi in XI_GRID:
                for n in N_GRID:
                    out = run(meth, dict(n=n, q=q, xi=xi), Av, t1, t2, Bbound)
                    ss = sk.ssim_batch(Bv, out)
                    rows.append(dict(method=meth, n=n, q=q, xi=xi, w=np.nan,
                                     bimodal=bool(sk.is_bimodal(q, xi)),
                                     own_weight=sk.effective_own_weight(n, q, xi, centred=meth == "Kc"),
                                     phi0=sk.phi0(q, xi),
                                     score=scene_mean(ss, sv),
                                     psnr=scene_mean(sk.psnr_batch(Bv, out), sv)))
                    c += 1
                print(f"  K, K^c: {c}/{total} candidates, {time.time() - t0:.0f} s", end="\r")
    print()
    for w in W_GRID:
        out = run("SK", dict(w=w), Av, t1, t2, Bbound)
        rows.append(dict(method="SK", w=w, score=scene_mean(sk.ssim_batch(Bv, out), sv),
                         psnr=scene_mean(sk.psnr_batch(Bv, out), sv)))
    for m in CLASSICAL:
        out = run(m, {}, Av, t1, t2, Bbound)
        rows.append(dict(method=m, score=scene_mean(sk.ssim_batch(Bv, out), sv),
                         psnr=scene_mean(sk.psnr_batch(Bv, out), sv)))
    V = pd.DataFrame(rows)
    V.to_csv(RDIR / f"val_scores_{CFG}.csv", index=False)

    def pick(df, keys):
        best = df.score.max()
        cand = df[df.score >= best - TIE].sort_values(keys)
        r = cand.iloc[0]
        return {k: (int(r[k]) if k in ("n", "w") else float(r[k])) for k in keys} | {"val_ssim": float(r.score)}

    K = V[V.method == "K"]
    Kc = V[V.method == "Kc"]
    cl = V[V.method.isin(CLASSICAL)].sort_values("score", ascending=False)
    selected = dict(
        config=CFG,
        K_selected=pick(K, ["n", "q", "xi"]),
        K_cp_selected=pick(K[(K.q == 1) & (K.xi == 1)], ["n", "q", "xi"]),
        K_cp_n15=dict(n=15, q=1.0, xi=1.0),
        Kc_selected=pick(Kc, ["n", "q", "xi"]),
        Kc_11_selected=pick(Kc[(Kc.q == 1) & (Kc.xi == 1)], ["n", "q", "xi"]),
        SK_selected=pick(V[V.method == "SK"], ["w"]),
        best_classical=str(cl.iloc[0].method),
        grids=dict(n=N_GRID, q=Q_GRID, xi=XI_GRID, w=W_GRID),
        rule="mean over validation scenes of per-scene mean SSIM; ties <1e-6 -> smallest n, q, xi (w)",
        epsilon=EPS, quick=args.quick,
        created=time.strftime("%Y-%m-%d %H:%M:%S"))
    sel_file.write_text(json.dumps(selected, indent=2))
    print(f"Selection LOCKED in {sel_file.name}:")
    print(json.dumps({k: v for k, v in selected.items() if k != "grids"}, indent=2))

# ---------------------------------------------------------------- stage 2
Bt, At, st, it = load("test")
t1, t2 = nodes(Bt)
Bbound = float(np.abs(At).max())
methods = {
    "Nearest neighbour": ("nearest", {}),
    "Bilinear": ("bilinear", {}),
    "Bicubic": ("bicubic", {}),
    "Lanczos-3": ("lanczos3", {}),
    "Sampling Kantorovich": ("SK", selected["SK_selected"]),
    "K, q=xi=1, n=15": ("K", selected["K_cp_n15"]),
    "K, q=xi=1, selected n": ("K", selected["K_cp_selected"]),
    "K, selected (q,xi,n)": ("K", selected["K_selected"]),
    "K^c, q=xi=1, selected n": ("Kc", selected["Kc_11_selected"]),
    "K^c, selected (q,xi,n)": ("Kc", selected["Kc_selected"]),
}
print(f"\n[{CFG}] test: {len(Bt)} patches from {sorted(set(st))}")

# homogeneous regions for ENL, from the reference only
regions = [sk.enl_region(10 ** (b / 10)) for b in Bt]
enl_ref = np.array([sk.enl(10 ** (b[r] / 10)) for b, r in zip(Bt, regions)])

recs = []
for name, (m, p) in methods.items():
    out = run(m, p, At, t1, t2, Bbound)
    ss, ps = sk.ssim_batch(Bt, out), sk.psnr_batch(Bt, out)
    er = np.array([sk.enl(10 ** (o[r] / 10)) for o, r in zip(out, regions)]) / enl_ref
    # runtime on one patch, median of 5 after one warm-up run:
    # setup = building the two 1-D weight matrices, apply = W1 @ A @ W2^T
    setup, apply_ = [], []
    for rep in range(6):
        a = time.perf_counter()
        W1, W2 = matrices(m, p, t1, t2, At.shape[1], At.shape[2], Bbound)
        b = time.perf_counter()
        _ = W1 @ At[0] @ W2.T
        c = time.perf_counter()
        setup.append(b - a)
        apply_.append(c - b)
    setup_ms, apply_ms = 1000 * np.median(setup[1:]), 1000 * np.median(apply_[1:])
    for k in range(len(Bt)):
        recs.append(dict(config=CFG, scene=st[k], patch=it[k], method=name,
                         params=json.dumps(p), PSNR=ps[k], SSIM=ss[k], ENL_ratio=er[k], setup_ms=setup_ms, apply_ms=apply_ms))
T = pd.DataFrame(recs)
T.to_csv(RDIR / f"test_patch_metrics_{CFG}.csv", index=False)

# ---------------------------------------------------------------- tables
order = list(methods)
summ = T.groupby("method").agg(PSNR_mean=("PSNR", "mean"), PSNR_sd=("PSNR", "std"),
                               SSIM_mean=("SSIM", "mean"), SSIM_sd=("SSIM", "std"),
                               ENL_ratio_mean=("ENL_ratio", "mean"), ENL_ratio_sd=("ENL_ratio", "std"),
                               setup_ms=("setup_ms", "first"), apply_ms=("apply_ms", "first")).reindex(order)
summ["params"] = [json.dumps(methods[k][1]) for k in order]
summ.to_csv(TDIR / f"table_{CFG}.csv")
scene_tab = T.pivot_table(index="method", columns="scene", values="SSIM", aggfunc="mean").reindex(order)
scene_tab.to_csv(TDIR / f"table_scene_SSIM_{CFG}.csv")


# paired tests (patch level) with Holm correction, against two references
def holm(p):
    p = np.asarray(p)
    o = np.argsort(p)
    adj = np.empty_like(p)
    run_max = 0
    for r, i in enumerate(o):
        run_max = max(run_max, (len(p) - r) * p[i])
        adj[i] = min(1.0, run_max)
    return adj


best_cl = {"nearest": "Nearest neighbour", "bilinear": "Bilinear",
           "bicubic": "Bicubic", "lanczos3": "Lanczos-3"}[selected["best_classical"]]
stat_rows = []
for ref in (best_cl, "K, q=xi=1, selected n", "K^c, q=xi=1, selected n"):
    for metric in ("SSIM", "PSNR"):
        others = [m for m in order if m != ref]
        base = T[T.method == ref].sort_values(["scene", "patch"])[metric].to_numpy()
        ps, ds = [], []
        for m in others:
            x = T[T.method == m].sort_values(["scene", "patch"])[metric].to_numpy()
            dlt = x - base
            ps.append(wilcoxon(dlt).pvalue if np.any(dlt != 0) else 1.0)
            ds.append(dlt.mean())
        for m, p, padj, dm in zip(others, ps, holm(ps), ds):
            stat_rows.append(dict(reference=ref, metric=metric, method=m,
                                  mean_diff=dm, p=p, p_holm=padj))
pd.DataFrame(stat_rows).to_csv(TDIR / f"stats_{CFG}.csv", index=False)

pd.set_option("display.width", 200)
print("\n", summ.round(4).to_string())
print("\nScene-level mean SSIM:\n", scene_tab.round(4).to_string())
print(f"\nSaved: results/val_scores_{CFG}.csv, results/test_patch_metrics_{CFG}.csv,")
print(f"       tables/table_{CFG}.csv, tables/table_scene_SSIM_{CFG}.csv, tables/stats_{CFG}.csv")
print("NOTE: patches of one scene are not independent; read the scene-level table first.")
