"""
Regenerates the numerical tables of the paper from the files in results/ and
tables/ (no Sentinel-1 data needed) and writes their LaTeX rows to
tables/paper_tables.tex.

  Table 2  constant Delta_{q,xi} and its two bounds           (symkant only)
  Table 3  test SSIM in all settings, Delta, scenes, (n,q,xi)  (summary_all_configs, table_scene_SSIM_*, selected_*)
  Table 4  test results for (D1), S = 4, band VV               (table_D1_S4_VV, selected_D1_S4_VV)
  Table 5  rescaling in the linear power domain                (linear_D2_S*)

Usage (from src):  python make_tables.py
"""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import symkant as sk

ROOT = Path(__file__).resolve().parent.parent
T, RS = ROOT / "tables", ROOT / "results"
out = []


def num(x):
    """q or xi as printed in the paper: 50, 2, 0.5, 0.25"""
    return f"{x:g}"


# ---------------------------------------------------------------- Table 2: Delta
out.append("% Table: constant Delta_{q,xi} (tab:Delta)")
for q, xi in [(1, 1), (1, 2), (3, 2), (10, 1), (10, 0.25), (20, 2), (50, 0.5), (50, 2)]:
    c = abs(sk.c_q(q, xi))
    r = max(c, abs(2 - c))
    D = sk.Delta_numeric(q, xi)
    b1 = 1 / sk.mu1(2 + c, xi)
    b2 = 2 / sk.mu1(r, xi)
    f = lambda v: f"{v:#.4g}" if v < 1000 else f"{v:.0f}"
    out.append(f"{q} & {num(xi)} & {'0' if c == 0 else f'{c:.3f}'} & {f(D)} & {f(b1)} & {f(b2)}\\\\")

# ---------------------------------------------------------------- Table 3: summary
S = pd.read_csv(T / "summary_all_configs.csv").set_index("method")
CLS = {"bilinear": ("bilinear", "Bilinear"), "bicubic": ("bicubic", "Bicubic"), "lanczos3": ("Lanczos-3", "Lanczos-3")}
out.append("\n% Table: test SSIM in all settings (tab:summary)")
for deg in ("D1", "D2"):
    for s in (2, 3, 4):
        for band in ("VH", "VV"):
            cfg = f"{deg}_S{s}_{band}"
            sel = json.loads((RS / f"selected_{cfg}.json").read_text())
            name, row = CLS[sel["best_classical"]]
            cp, kc, best = (S.loc["K, q=xi=1, n=15", cfg], S.loc["K^c, selected (q,xi,n)", cfg], S.loc[row, cfg])
            sc = pd.read_csv(T / f"table_scene_SSIM_{cfg}.csv").set_index("method")
            wins = int((sc.loc["K^c, selected (q,xi,n)"] > sc.loc[row]).sum())
            d = kc - best
            ds = f"${d:+.4f}$"
            if wins == 4:
                ds = f"\\textbf{{{ds}}}"
            k = sel["Kc_selected"]
            out.append(f"{deg} & {s} & {band} & {cp:.4f} & {kc:.4f} & {name} & {best:.4f} & {ds} & {wins}/4 & "
                       f"$({k['n']},{num(k['q'])},{num(k['xi'])})$ \\\\")

# ---------------------------------------------------------------- Table 4: D1, S=4, VV
R = pd.read_csv(T / "table_D1_S4_VV.csv").set_index("method")
sel = json.loads((RS / "selected_D1_S4_VV.json").read_text())
p = lambda k: f"$({sel[k]['n']},{num(sel[k]['q'])},{num(sel[k]['xi'])})$"
rows = [("Nearest neighbour", "Nearest neighbour", ""), ("Bilinear", "Bilinear", ""), ("Bicubic", "Bicubic", ""),
        ("Lanczos-3", "Lanczos-3", ""),
        ("Sampling Kantorovich~\\cite{costarelli2020}", "Sampling Kantorovich", f"$w={sel['SK_selected']['w']}$"),
        ("$K_n^s$, $q=\\xi=1$, $n=15$~\\cite{costarelli2026}", "K, q=xi=1, n=15", p("K_cp_n15")),
        ("$K_n^s$, $q=\\xi=1$, selected $n$", "K, q=xi=1, selected n", p("K_cp_selected")),
        ("$K_n^s$, selected $(q,\\xi,n)$", "K, selected (q,xi,n)", p("K_selected")),
        ("$K_n^c$, $q=\\xi=1$, selected $n$", "K^c, q=xi=1, selected n", p("Kc_11_selected")),
        ("$K_n^c$, selected $(q,\\xi,n)$", "K^c, selected (q,xi,n)", p("Kc_selected"))]
out.append("\n% Table: test results (D1), S=4, VV (tab:results)")
for lab, key, par in rows:
    r = R.loc[key]
    out.append(f"{lab} & {par} & ${r.PSNR_mean:.2f}\\pm{r.PSNR_sd:.2f}$ & ${r.SSIM_mean:.4f}\\pm{r.SSIM_sd:.4f}$ & "
               f"${r.ENL_ratio_mean:.2f}\\pm{r.ENL_ratio_sd:.2f}$ \\\\")

# ---------------------------------------------------------------- Table 5: linear domain
out.append("\n% Table: linear power domain (tab:linear); percentages before correction")
for s in (2, 3, 4):
    L = pd.read_csv(T / f"linear_D2_S{s}.csv")
    for band in ("VV", "VH"):
        g = L[L.band == band].set_index("method")
        bic, lan = g.loc["Bicubic"], g.loc["Lanczos-3"]
        ss = [g.loc[m, "SSIM_dB"] for m in ("Bicubic", "Lanczos-3", "Nearest neighbour", "K^c, selected (q,xi,n)")]
        mx = max(round(v, 4) for v in ss)
        cells = [f"\\textbf{{{v:.4f}}}" if round(v, 4) == mx else f"{v:.4f}" for v in ss]
        out.append(f"{s} & {band} & {bic.patches_neg_pct:.1f} & {lan.patches_neg_pct:.1f} & {bic.neg_pct:.2f} & "
                   f"{lan.neg_pct:.2f} & {lan.ratio_invalid_pct:.2f} & " + " & ".join(cells) + " \\\\")

# ---------------------------------------------------------------- text values of Section 7.4
out.append("\n% Text: K^c against the best classical method, test patches (descriptive)")
for deg in ("D1", "D2"):
    for s in (2, 3, 4):
        for band in ("VH", "VV"):
            cfg = f"{deg}_S{s}_{band}"
            sel = json.loads((RS / f"selected_{cfg}.json").read_text())
            row = CLS[sel["best_classical"]][1]
            P = pd.read_csv(RS / f"test_patch_metrics_{cfg}.csv")
            W = P.pivot_table(index=["scene", "patch"], columns="method", values=["SSIM", "PSNR"])
            dS = W["SSIM"]["K^c, selected (q,xi,n)"] - W["SSIM"][row]
            dP = W["PSNR"]["K^c, selected (q,xi,n)"] - W["PSNR"][row]
            out.append(f"% {cfg}: K^c better SSIM on {100 * (dS > 0).mean():.1f}% of {len(dS)} patches; "
                       f"mean SSIM diff {dS.mean():+.4f}; mean PSNR diff {dP.mean():+.2f} dB (vs {row}); "
                       f"PSNR of bilinear minus K^c {(W['PSNR']['Bilinear'] - W['PSNR']['K^c, selected (q,xi,n)']).mean():+.2f} dB")

(T / "paper_tables.tex").write_text("\n".join(out) + "\n")
print("\n".join(out))
print("\nSaved tables/paper_tables.tex")
