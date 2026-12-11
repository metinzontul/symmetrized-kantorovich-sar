"""
Visual comparison figure for Section 7.6 (test scenes only, locked parameters).

Usage (from src):   python make_visual_figure.py
Rows: (D1) S=4 VV and (D2) S=2 VV.  Columns: reference B, input A, bilinear,
Lanczos-3, K^s with q=xi=1 and n=15 (Costarelli-Piconi), K^c with the selected
parameters.  Each panel shows the central 96 x 96 crop of the patch; SSIM on the
whole patch is printed under the panel.

Patch choice (fixed rule, no cherry-picking): among the 160 test patches of the
setting, the patch whose SSIM gain of K^c over bilinear interpolation is the
median gain.  Written to figures/paper/fig_visual.pdf/.png and the chosen
patches to tables/visual_patches.csv.
"""
import json
import logging
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import symkant as sk

logging.getLogger("fontTools").setLevel(logging.ERROR)
plt.rcParams.update({"font.family": "serif", "font.serif": ["cmr10", "DejaVu Serif"],
                     "mathtext.fontset": "cm", "axes.unicode_minus": False, "font.size": 8,
                     "pdf.fonttype": 42, "savefig.dpi": 300})
ROOT = Path("..").resolve()
RDIR, TDIR = ROOT / "results", ROOT / "tables"
OUT = ROOT / "figures" / "paper"
OUT.mkdir(parents=True, exist_ok=True)
CROP = 96
SETTINGS = [("D1", 4, "VV"), ("D2", 2, "VV")]
COLS = [("Reference $B$", None), ("Input $A$", "input"), ("Bilinear", "bilinear"),
        ("Lanczos-3", "lanczos3"), (r"$K_n^s$, $q=\xi=1$, $n=15$", "CP"), (r"$K_n^c$, selected", "Kc")]


def test_patches(band):
    meta = pd.read_csv(RDIR / "patch_list.csv")
    ch = 0 if band == "VV" else 1
    out = {}
    for f in sorted((ROOT / "data" / "patches").glob("*.npz")):
        if meta.loc[meta.scene == f.stem, "split"].iloc[0] != "test":
            continue
        x = np.load(f)["sigma0"][:, ch].astype(np.float64)
        for p in range(len(x)):
            out[(f.stem, p)] = 10 * np.log10(x[p])
    return out


def reconstruct(A, M, S, model, key, sel):
    t = sk.output_nodes(M, S, model)
    m = A.shape[0]
    if key in ("bilinear", "lanczos3"):
        W = sk.interp_matrix(t, m, key)
    elif key == "CP":
        W = sk.K_matrix(t, m, 15, 1.0, 1.0)
    else:
        p = sel["Kc_selected"]
        W = sk.K_matrix(t, m, p["n"], p["q"], p["xi"], centred=True)
    return W @ A @ W.T


fig, axes = plt.subplots(len(SETTINGS), len(COLS), figsize=(6.3, 2.75))
rows = []
for r, (model, S, band) in enumerate(SETTINGS):
    cfg = f"{model}_S{S}_{band}"
    sel = json.loads((RDIR / f"selected_{cfg}.json").read_text())
    T = pd.read_csv(RDIR / f"test_patch_metrics_{cfg}.csv")
    a = T[T.method == "K^c, selected (q,xi,n)"].set_index(["scene", "patch"]).SSIM
    b = T[T.method == "Bilinear"].set_index(["scene", "patch"]).SSIM
    gain = (a - b).sort_values()
    scene, patch = gain.index[len(gain) // 2]
    rows.append(dict(config=cfg, scene=scene, patch=int(patch), gain=float(gain.iloc[len(gain) // 2])))
    B = test_patches(band)[(scene, patch)]
    A = (sk.degrade_D1 if model == "D1" else sk.degrade_D2)(B, S)
    M = B.shape[0]
    c0 = (M - CROP) // 2
    vmin, vmax = np.percentile(B, [1, 99])
    for c, (title, key) in enumerate(COLS):
        ax = axes[r, c]
        if key is None:
            img, txt = B, ""
        elif key == "input":
            img = np.kron(A, np.ones((S, S)))          # pixel replication, for display only
            txt = f"{A.shape[0]}$\\times${A.shape[1]}"
        else:
            img = reconstruct(A, M, S, model, key, sel)
            txt = f"SSIM {sk.ssim(B, img):.3f}"
        ax.imshow(img[c0:c0 + CROP, c0:c0 + CROP], cmap="gray", vmin=vmin, vmax=vmax,
                  interpolation="nearest")
        ax.set_xticks([])
        ax.set_yticks([])
        if r == 0:
            ax.set_title(title, fontsize=7.5)
        ax.set_xlabel(txt, fontsize=7)
    label = f"({model}), $S={S}$\n{scene}"
    axes[r, 0].set_ylabel(label, fontsize=7.5)
fig.tight_layout(pad=0.3, w_pad=0.2, h_pad=0.4)
fig.savefig(OUT / "fig_visual.pdf", bbox_inches="tight")
fig.savefig(OUT / "fig_visual.png", bbox_inches="tight")
pd.DataFrame(rows).to_csv(TDIR / "visual_patches.csv", index=False)
print(pd.DataFrame(rows).to_string(index=False))
print("Wrote figures/paper/fig_visual.pdf and .png")
