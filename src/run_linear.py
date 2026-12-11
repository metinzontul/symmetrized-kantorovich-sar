"""
Experiment 1c: rescaling in the linear power domain (sigma0, not dB).

Usage (from src):
    python run_linear.py --S 2            (D2 degradation, both bands)
    python run_linear.py --S 2 --model D1
Options: --reselect, --root

Why: K_n^s and K_n^c are positive operators whose weights sum to one, so on
linear sigma0 >= 0 their output is a convex combination of input pixels
(Proposition on positivity / (3.1)): it can never be negative and never leaves
[min A, max A]; for the vector (VV, VH) it stays in the convex hull of the input
vectors. Bicubic and Lanczos-3 have negative lobes and can violate all three.
Under D2 the low-resolution pixel is a block mean of linear power, which is the
same kind of local mean that the Kantorovich coefficients use.

Stage 1 (validation scenes): for each band select, by mean SSIM in dB,
    K^s and K^c over a reduced grid, and w for sampling Kantorovich.
    Locked in results/selected_linear_<cfg>.json.
Stage 2 (test scenes): every method on linear sigma0. Reported per method:
    neg_pct          % of output pixels with sigma0 <= 0
    patches_neg_pct  % of patches with at least one such pixel
    range_viol_pct   % of output pixels outside [min A, max A] of their patch
    overshoot_db     mean over patches of 10 log10(max out / max A), >= 0
    bias_pct         mean over patches of 100 (mean out - mean B) / mean B
    ratio_err_db     median |10 log10(VH/VV)_out - 10 log10(VH/VV)_ref|,
                     pixels where both outputs are > 0
    ratio_invalid_pct % of pixels where VH/VV of the output is undefined
    SSIM_dB, PSNR_dB SSIM / PSNR after conversion to dB; values <= 0 are set
                     to the smallest positive pixel of A (same rule for all methods)
"""
import argparse
import json
import time
from pathlib import Path
import numpy as np
import pandas as pd
import symkant as sk

ap = argparse.ArgumentParser()
ap.add_argument("--S", type=int, default=2, choices=[2, 3, 4])
ap.add_argument("--model", default="D2", choices=["D1", "D2"])
ap.add_argument("--reselect", action="store_true")
ap.add_argument("--root", default="..")
args = ap.parse_args()

ROOT = Path(args.root).resolve()
PDIR, RDIR, TDIR = ROOT / "data" / "patches", ROOT / "results", ROOT / "tables"
CFG = f"{args.model}_S{args.S}"
EPS = 1e-6
TIE = 1e-6
N_GRID = [1, 2, 3, 4, 5, 6, 8, 10, 12, 15, 20, 30]
Q_GRID = [1, 2, 5, 10, 20, 50]
XI_GRID = [0.5, 1, 2]
W_GRID = list(range(2, 31))
BANDS = ("VV", "VH")


def load(split):
    meta = pd.read_csv(RDIR / "patch_list.csv")
    L, scenes = [], []
    for f in sorted(PDIR.glob("*.npz")):
        if meta.loc[meta.scene == f.stem, "split"].iloc[0] != split:
            continue
        x = np.load(f)["sigma0"].astype(np.float64)      # (K, 2, M, N), channel 0 VV, 1 VH
        L.append(x)
        scenes += [f.stem] * len(x)
    return np.concatenate(L), np.array(scenes)


def degrade(B):
    S = args.S
    if args.model == "D1":
        s0 = sk.s0_of(S)
        return B[:, s0 - 1::S, s0 - 1::S]
    P, M, N = B.shape
    return B.reshape(P, M // S, S, N // S, S).mean(axis=(2, 4))


def to_db(X, A):
    floor = np.array([a[a > 0].min() for a in A])[:, None, None]
    return 10 * np.log10(np.maximum(X, floor))


def mats(method, p, t1, t2, m1, m2, Bbound):
    if method in ("K", "Kc"):
        R = sk.R_eps(p["q"], p["xi"], Bbound, EPS)
        c = method == "Kc"
        return (sk.K_matrix(t1, m1, p["n"], p["q"], p["xi"], R, c),
                sk.K_matrix(t2, m2, p["n"], p["q"], p["xi"], R, c))
    if method == "SK":
        return sk.sk_matrix(t1, m1, p["w"]), sk.sk_matrix(t2, m2, p["w"])
    return sk.interp_matrix(t1, m1, method), sk.interp_matrix(t2, m2, method)


def run(method, p, A, t1, t2, Bbound):
    W1, W2 = mats(method, p, t1, t2, A.shape[1], A.shape[2], Bbound)
    return sk.apply_sep(W1, A, W2)


def scene_mean(v, scenes):
    return float(np.mean([v[scenes == s].mean() for s in np.unique(scenes)]))


# ------------------------------------------------------------------ stage 1
sel_file = RDIR / f"selected_linear_{CFG}.json"
if sel_file.exists() and not args.reselect:
    selected = json.loads(sel_file.read_text())
    print(f"Using LOCKED selection {sel_file.name}")
else:
    X, sv = load("val")
    selected = {"config": CFG, "domain": "linear sigma0", "rule": "validation mean SSIM in dB, "
                "ties < 1e-6 -> smallest n, q, xi (w)",
                "grids": dict(n=N_GRID, q=Q_GRID, xi=XI_GRID, w=W_GRID)}
    rows = []
    t0 = time.time()
    for b, band in enumerate(BANDS):
        B = X[:, b]
        A = degrade(B)
        t1 = sk.output_nodes(B.shape[1], args.S, args.model)
        t2 = sk.output_nodes(B.shape[2], args.S, args.model)
        Bbound = float(A.max())
        Bdb = 10 * np.log10(B)
        for meth in ("K", "Kc"):
            for q in Q_GRID:
                for xi in XI_GRID:
                    for n in N_GRID:
                        out = run(meth, dict(n=n, q=q, xi=xi), A, t1, t2, Bbound)
                        rows.append(dict(band=band, method=meth, n=n, q=q, xi=xi,
                                         score=scene_mean(sk.ssim_batch(Bdb, to_db(out, A)), sv)))
            print(f"  [{CFG} {band}] {meth} done, {time.time() - t0:.0f} s")
        for w in W_GRID:
            out = run("SK", dict(w=w), A, t1, t2, Bbound)
            rows.append(dict(band=band, method="SK", w=w,
                             score=scene_mean(sk.ssim_batch(Bdb, to_db(out, A)), sv)))
    V = pd.DataFrame(rows)
    V.to_csv(RDIR / f"val_scores_linear_{CFG}.csv", index=False)

    def pick(df, keys):
        c = df[df.score >= df.score.max() - TIE].sort_values(keys).iloc[0]
        return {k: (int(c[k]) if k in ("n", "w") else float(c[k])) for k in keys} | {"val_ssim": float(c.score)}

    for band in BANDS:
        Vb = V[V.band == band]
        selected[band] = dict(
            K=pick(Vb[Vb.method == "K"], ["n", "q", "xi"]),
            K11=pick(Vb[(Vb.method == "K") & (Vb.q == 1) & (Vb.xi == 1)], ["n", "q", "xi"]),
            Kc=pick(Vb[Vb.method == "Kc"], ["n", "q", "xi"]),
            SK=pick(Vb[Vb.method == "SK"], ["w"]))
    selected["created"] = time.strftime("%Y-%m-%d %H:%M:%S")
    sel_file.write_text(json.dumps(selected, indent=2))
    print(f"Selection LOCKED in {sel_file.name}")
    print(json.dumps({b: selected[b] for b in BANDS}, indent=1))

# ------------------------------------------------------------------ stage 2
X, st = load("test")
names = {"Nearest neighbour": ("nearest", None), "Bilinear": ("bilinear", None),
         "Bicubic": ("bicubic", None), "Lanczos-3": ("lanczos3", None),
         "Sampling Kantorovich": ("SK", "SK"), "K, q=xi=1, selected n": ("K", "K11"),
         "K, selected (q,xi,n)": ("K", "K"), "K^c, selected (q,xi,n)": ("Kc", "Kc")}
outs, As, Bs = {}, {}, {}
for b, band in enumerate(BANDS):
    B = X[:, b]
    A = degrade(B)
    Bs[band], As[band] = B, A
    t1 = sk.output_nodes(B.shape[1], args.S, args.model)
    t2 = sk.output_nodes(B.shape[2], args.S, args.model)
    for name, (m, key) in names.items():
        p = selected[band][key] if key else {}
        outs[(name, band)] = run(m, p, A, t1, t2, float(A.max()))

recs = []
for name in names:
    for band in BANDS:
        O, A, B = outs[(name, band)], As[band], Bs[band]
        amin = A.min(axis=(1, 2))[:, None, None]
        amax = A.max(axis=(1, 2))[:, None, None]
        neg = O <= 0
        viol = (O < amin * (1 - 1e-12)) | (O > amax * (1 + 1e-12))
        Bdb = 10 * np.log10(B)
        Odb = to_db(O, A)
        recs.append(dict(config=CFG, method=name, band=band,
                         neg_pct=100 * neg.mean(),
                         patches_neg_pct=100 * neg.any(axis=(1, 2)).mean(),
                         range_viol_pct=100 * viol.mean(),
                         overshoot_db=float(np.mean(10 * np.log10(np.maximum(O.max(axis=(1, 2)), 1e-300)
                                                                  / amax[:, 0, 0]).clip(min=0))),
                         bias_pct=float(np.mean(100 * (O.mean(axis=(1, 2)) - B.mean(axis=(1, 2)))
                                                / B.mean(axis=(1, 2)))),
                         SSIM_dB=float(sk.ssim_batch(Bdb, Odb).mean()),
                         PSNR_dB=float(sk.psnr_batch(Bdb, Odb).mean())))
    vv, vh = outs[(name, "VV")], outs[(name, "VH")]
    ok = (vv > 0) & (vh > 0)
    ref = 10 * np.log10(Bs["VH"] / Bs["VV"])
    err = np.abs(10 * np.log10(np.where(ok, vh, 1) / np.where(ok, vv, 1)) - ref)[ok]
    for r in recs[-2:]:
        r["ratio_err_db"] = float(np.median(err))
        r["ratio_invalid_pct"] = 100 * float((~ok).mean())

    # theorem check: positive operators can never produce these violations
    if name.startswith("K"):
        last = recs[-2:]
        assert all(r["neg_pct"] == 0 and r["range_viol_pct"] == 0 for r in last), \
            f"{name}: positivity violated - check the implementation"

T = pd.DataFrame(recs)
TDIR.mkdir(exist_ok=True)
T.to_csv(TDIR / f"linear_{CFG}.csv", index=False)
pd.set_option("display.width", 220)
cols = ["neg_pct", "patches_neg_pct", "range_viol_pct", "overshoot_db", "bias_pct",
        "ratio_err_db", "ratio_invalid_pct", "SSIM_dB", "PSNR_dB"]
for band in BANDS:
    print(f"\n[{CFG}, linear sigma0, test scenes] band {band}")
    print(T[T.band == band].set_index("method")[cols].round(4).to_string())
print(f"\nSaved tables/linear_{CFG}.csv")
print("Positivity check passed: K^s and K^c produced no negative value and no range violation.")
