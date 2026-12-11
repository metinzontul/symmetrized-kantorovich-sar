"""
Summarize all finished configurations (run after run_rescaling.py).

Usage (from src):   python analyze_results.py
Reads   ..\\results\\selected_*.json, val_scores_*.csv, test_patch_metrics_*.csv
Writes  ..\\tables\\summary_all_configs.csv      test SSIM/PSNR of every method, every config
        ..\\tables\\selection_report.csv         selected parameters, grid-boundary flags,
                                               plateau width, gain over q=xi=1
        ..\\figures\\heatmap_<method>_<cfg>.png  best validation SSIM over n for each (q, xi)
        ..\\figures\\score_vs_n_<cfg>.png        best validation SSIM as a function of n
        ..\\figures\\score_vs_phi0_<cfg>.png     K^s: best SSIM against the edge asymmetry phi(0)
Only validation scores are used for every statement about the parameters.
"""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path("..").resolve()
RDIR, TDIR, FDIR = ROOT / "results", ROOT / "tables", ROOT / "figures"
TDIR.mkdir(exist_ok=True)
FDIR.mkdir(exist_ok=True)
PLATEAU = 1e-3      # candidates within this SSIM distance of the best form the "plateau"

cfgs = sorted(p.stem.replace("selected_", "") for p in RDIR.glob("selected_D*.json"))   # main experiment only, not selected_linear_*
print(f"Configurations found: {cfgs}")
rep, summ = [], []

for cfg in cfgs:
    sel = json.loads((RDIR / f"selected_{cfg}.json").read_text())
    vf, tf = RDIR / f"val_scores_{cfg}.csv", RDIR / f"test_patch_metrics_{cfg}.csv"
    if not vf.exists():
        print(f"  {cfg}: no validation scores, skipped")
        continue
    V = pd.read_csv(vf)
    V["bimodal"] = V["bimodal"].astype(str) == "True"
    grid = sel["grids"]
    classical = V[V.method.isin(["nearest", "bilinear", "bicubic", "lanczos3"])].set_index("method").score

    for meth, key in (("K", "K_selected"), ("Kc", "Kc_selected")):
        if key not in sel:
            continue
        D = V[V.method == meth]
        s = sel[key]
        best = D.score.max()
        plat = D[D.score >= best - PLATEAU]
        base11 = D[(D.q == 1) & (D.xi == 1)].score.max()
        rep.append(dict(
            config=cfg, operator="K^s" if meth == "K" else "K^c",
            n=s["n"], q=s["q"], xi=s["xi"], val_ssim=s["val_ssim"],
            n_at_boundary=s["n"] in (min(grid["n"]), max(grid["n"])),
            q_at_boundary=s["q"] == max(grid["q"]) and s["q"] != 1,
            xi_at_boundary=s["xi"] in (min(grid["xi"]), max(grid["xi"])),
            gain_over_q1xi1=best - base11,
            gap_to_best_classical=best - classical.max(),
            best_classical=classical.idxmax(),
            plateau_size=len(plat),
            plateau_q=f"{plat.q.min()}-{plat.q.max()}", plateau_xi=f"{plat.xi.min()}-{plat.xi.max()}",
            plateau_n=f"{int(plat.n.min())}-{int(plat.n.max())}",
            bimodal_best=D[D.bimodal].score.max(), unimodal_best=D[~D.bimodal].score.max()))

        # heat map: best validation SSIM over n, for each (q, xi)
        H = D.groupby(["xi", "q"]).score.max().unstack("q")
        fig, ax = plt.subplots(figsize=(7, 3))
        im = ax.imshow(H.values, aspect="auto", cmap="viridis")
        ax.set_xticks(range(H.shape[1]), [f"{c:g}" for c in H.columns])
        ax.set_yticks(range(H.shape[0]), [f"{r:g}" for r in H.index])
        ax.set_xlabel("q")
        ax.set_ylabel(r"$\xi$")
        ax.set_title(f"{cfg}: {'K^s' if meth == 'K' else 'K^c'}, best validation SSIM over n")
        for i in range(H.shape[0]):
            for j in range(H.shape[1]):
                ax.text(j, i, f"{H.values[i, j]:.4f}", ha="center", va="center", fontsize=6, color="w")
        fig.colorbar(im, ax=ax)
        fig.savefig(FDIR / f"heatmap_{meth}_{cfg}.png", dpi=150, bbox_inches="tight")
        plt.close(fig)

    # score vs n
    fig, ax = plt.subplots(figsize=(6, 3.5))
    for meth, lab in (("K", "K^s, best (q,xi)"), ("Kc", "K^c, best (q,xi)")):
        D = V[V.method == meth]
        if len(D):
            ax.plot(*zip(*D.groupby("n").score.max().items()), "o-", ms=3, label=lab)
    D = V[(V.method == "K") & (V.q == 1) & (V.xi == 1)]
    ax.plot(D.n, D.score, "s--", ms=3, label="K^s, q=xi=1 (Costarelli-Piconi)")
    for m, ls in (("bilinear", ":"), ("bicubic", "-.")):
        ax.axhline(classical[m], ls=ls, c="gray", lw=1, label=m)
    ax.set_xlabel("n")
    ax.set_ylabel("validation SSIM")
    ax.set_title(cfg)
    ax.legend(fontsize=7)
    fig.savefig(FDIR / f"score_vs_n_{cfg}.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # mechanism of Proposition (edge limits): best K^s score over n against phi_{q,xi}(0)
    D = V[V.method == "K"]
    if len(D) and "phi0" in D:
        B = D.loc[D.groupby(["q", "xi"]).score.idxmax()]
        fig, ax = plt.subplots(figsize=(5, 3.5))
        sc = ax.scatter(B.phi0, B.score, c=np.log10(B.q), cmap="plasma", s=25)
        Dc = V[V.method == "Kc"]
        if len(Dc):
            ax.axhline(Dc.score.max(), c="tab:orange", lw=1, label="K^c, best")
        ax.set_xlabel(r"$\phi_{q,\xi}(0)$  (edge asymmetry of $K_n^s$)")
        ax.set_ylabel("validation SSIM (best over n)")
        ax.set_title(cfg)
        fig.colorbar(sc, ax=ax, label=r"$\log_{10} q$")
        ax.legend(fontsize=7)
        fig.savefig(FDIR / f"score_vs_phi0_{cfg}.png", dpi=150, bbox_inches="tight")
        plt.close(fig)
        rho = np.corrcoef(B.phi0, B.score)[0, 1]
        for r in rep:
            if r["config"] == cfg and r["operator"] == "K^s":
                r["corr_score_phi0"] = rho

    if tf.exists():
        T = pd.read_csv(tf)
        g = T.groupby("method")[["SSIM", "PSNR", "ENL_ratio"]].mean()
        for m, r in g.iterrows():
            summ.append(dict(config=cfg, method=m, SSIM=r.SSIM, PSNR=r.PSNR, ENL_ratio=r.ENL_ratio))

R = pd.DataFrame(rep)
R.to_csv(TDIR / "selection_report.csv", index=False)
S = pd.DataFrame(summ)
if len(S):
    W = S.pivot_table(index="method", columns="config", values="SSIM")
    W.to_csv(TDIR / "summary_all_configs.csv")
    pd.set_option("display.width", 250)
    print("\nTest SSIM, all configurations:\n", W.round(4).to_string())
cols = ["config", "operator", "n", "q", "xi", "val_ssim", "n_at_boundary", "q_at_boundary",
        "gain_over_q1xi1", "gap_to_best_classical", "plateau_size", "corr_score_phi0"]
cols = [c for c in cols if c in R]
print("\nSelection report:\n", R[cols].round(5).to_string(index=False))
print(f"\nSaved tables/selection_report.csv, tables/summary_all_configs.csv and figures in {FDIR}")
print("Read a selection as an optimum only if it is off the grid boundary and the plateau is small.")
