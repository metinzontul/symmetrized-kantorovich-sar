"""
Publication figures for Section 7.6 (vector PDF + PNG, Computer Modern fonts,
no LaTeX installation needed).

Usage (from src):   python make_paper_figures.py
Reads   ..\\results\\val_scores_D1_S2_VV.csv, val_scores_D1_S2_VH.csv,
        val_scores_D1_S4_VV.csv, val_scores_D2_S2_VV.csv,
        ..\\tables\\check_L2_D2_S2_VV.csv
Writes  ..\\figures\\paper\\fig_phi0.pdf/.png    (Figure 1, two panels: VV, VH)
        ..\\figures\\paper\\fig_n.pdf/.png       (Figure 2, two panels: D1 S=4, D2 S=2)
        ..\\figures\\paper\\fig_L2rate.pdf/.png  (Figure 3)
Copy the three PDF files into the folder "figures" next to main.tex.
"""
import logging
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, NullFormatter, ScalarFormatter
logging.getLogger("fontTools").setLevel(logging.ERROR)

ROOT = Path("..").resolve()
RDIR, TDIR = ROOT / "results", ROOT / "tables"
OUT = ROOT / "figures" / "paper"
OUT.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["cmr10", "DejaVu Serif"],
    "mathtext.fontset": "cm", "axes.formatter.use_mathtext": True,
    "axes.unicode_minus": False, "font.size": 9, "axes.labelsize": 9,
    "axes.titlesize": 9, "legend.fontsize": 7.5, "xtick.labelsize": 8,
    "ytick.labelsize": 8, "axes.linewidth": 0.6, "lines.linewidth": 1.1,
    "pdf.fonttype": 42, "savefig.dpi": 300,
})
C = {"Ks": "#1f5fa6", "Kc": "#d1495b", "CP": "#2a9d8f", "bil": "0.45", "bic": "0.2", "lan": "0.6"}
TEXTW = 6.1      # inches, about the MDPI text width


def phi0(q, xi):
    return np.sinh(2 * xi) / (q + 1 / q + 2 * np.cosh(2 * xi))


def load_val(cfg):
    f = RDIR / f"val_scores_{cfg}.csv"
    if not f.exists():
        print(f"  missing {f.name}, panel skipped")
        return None
    V = pd.read_csv(f)
    return V


def save(fig, name):
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(OUT / f"{name}.png", bbox_inches="tight")
    plt.close(fig)
    print(f"  wrote figures/paper/{name}.pdf and .png")


# ---------------------------------------------------------------- Figure 1
def panel_phi0(ax, V, title):
    D = V[V.method == "K"]
    B = D.loc[D.groupby(["q", "xi"]).score.idxmax()].copy()
    B["phi0"] = phi0(B.q, B.xi)
    markers = {0.25: "v", 0.5: "s", 1: "o", 2: "^"}
    sc = None
    for xi, g in B.groupby("xi"):
        sc = ax.scatter(g.phi0, g.score, c=np.log10(g.q), cmap="viridis", vmin=0, vmax=np.log10(50),
                        marker=markers.get(xi, "o"), s=18, edgecolors="k", linewidths=0.3,
                        label=rf"$\xi={xi:g}$")
    kc = V[V.method == "Kc"].score.max()
    ax.axhline(kc, color=C["Kc"], lw=1, ls="--", label=r"$K_n^c$, best")
    rho = np.corrcoef(B.phi0, B.score)[0, 1]
    ax.set_xlabel(r"$\phi_{q,\xi}(0)$")
    ax.set_title(f"{title}  (correlation ${rho:.2f}$)")
    return sc


Vvv, Vvh = load_val("D1_S2_VV"), load_val("D1_S2_VH")
panels = [(V, t) for V, t in ((Vvv, "VV"), (Vvh, "VH")) if V is not None]
if panels:
    fig, axes = plt.subplots(1, len(panels), figsize=(TEXTW, 2.5), squeeze=False)
    for ax, (V, t) in zip(axes[0], panels):
        sc = panel_phi0(ax, V, t)
    axes[0, 0].set_ylabel("validation SSIM (best over $n$)")
    axes[0, -1].legend(loc="lower left", frameon=False, ncol=1)
    cb = fig.colorbar(sc, ax=axes[0].tolist(), pad=0.02, fraction=0.03)
    cb.set_label(r"$\log_{10} q$")
    save(fig, "fig_phi0")


# ---------------------------------------------------------------- Figure 2
def panel_n(ax, V, title):
    K, Kc = V[V.method == "K"], V[V.method == "Kc"]
    curves = []
    s = K.groupby("n").score.max()
    ax.plot(s.index, s.values, "o-", ms=2.5, color=C["Ks"], label=r"$K_n^s$, best $(q,\xi)$")
    curves.append(s)
    s = Kc.groupby("n").score.max()
    ax.plot(s.index, s.values, "s-", ms=2.5, color=C["Kc"], label=r"$K_n^c$, best $(q,\xi)$")
    curves.append(s)
    cp = K[(K.q == 1) & (K.xi == 1)].sort_values("n").set_index("n").score
    ax.plot(cp.index, cp.values, "^--", ms=2.5, color=C["CP"], label=r"$K_n^s$, $q=\xi=1$ (Costarelli-Piconi)")
    curves.append(cp)
    cl = V.set_index("method").score
    levels = []
    for m, lab, ls, col in (("bilinear", "bilinear", ":", C["bil"]), ("bicubic", "bicubic", "-.", C["bic"]),
                            ("lanczos3", "Lanczos-3", (0, (5, 2)), C["lan"])):
        if m in cl:
            ax.axhline(cl[m], ls=ls, color=col, lw=0.9, label=lab)
            levels.append(cl[m])
    vals = np.concatenate([c[c.index >= 3].values for c in curves] + [np.array(levels)])
    lo, hi = vals.min(), vals.max()
    pad = 0.08 * (hi - lo)
    ax.set_ylim(lo - pad, hi + pad)
    ax.set_xlabel("$n$")
    ax.set_title(title)
    ax.set_xlim(0, 31)


V1, V2 = load_val("D1_S4_VV"), load_val("D2_S2_VV")
panels = [(V, t) for V, t in ((V1, r"(D1), $S=4$, VV"), (V2, r"(D2), $S=2$, VV")) if V is not None]
if panels:
    fig, axes = plt.subplots(1, len(panels), figsize=(TEXTW, 2.5), squeeze=False)
    for ax, (V, t) in zip(axes[0], panels):
        panel_n(ax, V, t)
    axes[0, 0].set_ylabel("validation SSIM")
    fig.tight_layout(rect=(0, 0.13, 1, 1))
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=6, frameon=False, bbox_to_anchor=(0.5, 0.0),
               handlelength=2.2, columnspacing=1.2)
    save(fig, "fig_n")


# ---------------------------------------------------------------- Figure 3
f = TDIR / "check_L2_D2_S2_VV.csv"
if f.exists():
    R = pd.read_csv(f)
    fig, ax = plt.subplots(figsize=(3.6, 2.7))
    style = {"K^s, q=xi=1": (C["CP"], "^--", r"$K_n^s$, $q=\xi=1$"),
             "K^c, q=xi=1": (C["Kc"], "s--", r"$K_n^c$, $q=\xi=1$"),
             "K^s, selected (q,xi)": (C["Ks"], "o-", r"$K_n^s$, selected $(q,\xi)$"),
             "K^c, selected (q,xi)": ("#e9a03b", "d-", r"$K_n^c$, selected $(q,\xi)$")}
    for name, g in R.groupby("operator", sort=False):
        m = g.groupby("n").L2.mean()
        slope = np.polyfit(np.log(m.index[2:]), np.log(m.values[2:]), 1)[0]   # fit on n = 4, ..., 32
        col, st, lab = style.get(name, ("k", "o-", name))
        ax.loglog(m.index, m.values, st, ms=3, color=col, label=f"{lab}: ${slope:.2f}$")
    n = np.array(sorted(R.n.unique()), float)
    ref = R.groupby("n").L2.mean().iloc[-1] * (n / n[-1]) ** -0.5 * 0.8
    ax.loglog(n, ref, "k-", lw=0.8, label=r"slope $-\frac{1}{2}$")
    ax.set_xlabel("$n$")
    ax.set_ylabel(r"$\|K_n^\ast f_{A_c} - f_{A_c}\|_{L^2(Q_c)}$")
    ax.xaxis.set_major_locator(FixedLocator(n))
    ax.xaxis.set_major_formatter(ScalarFormatter())
    ax.xaxis.set_minor_formatter(NullFormatter())
    ymin, ymax = ax.get_ylim()
    ticks = [t for t in (1, 2, 3, 5, 7, 10, 15, 20, 30, 50, 70, 100) if ymin <= t <= ymax]
    ax.yaxis.set_major_locator(FixedLocator(ticks))
    ax.yaxis.set_major_formatter(ScalarFormatter())
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.legend(frameon=False, fontsize=7)
    save(fig, "fig_L2rate")
else:
    print(f"  missing {f.name}, Figure 3 skipped")
print(f"Done. Copy the PDF files from {OUT} to the folder 'figures' next to main.tex.")
