"""
Extract 252 x 252 patches from the RETINA GeoTIFFs (Section 7.1).

Usage (from src):   python prepare_patches.py ..\\data\\raw
Outputs:
  ..\\data\\patches\\<scene>.npz      sigma0 (linear, float32), shape (K, 2, 252, 252),
                                     channel 0 = VV, channel 1 = VH
  ..\\results\\patch_list.csv          scene, split, patch id, row, col, statistics
  ..\\results\\patch_rejections.csv    per scene: candidates, rejected, kept
  ..\\figures\\quicklook_<scene>.png   scene in dB with the selected patches

Rules (fixed before any experiment; report them in Section 7.1):
  * non-overlapping 252 x 252 grid from the upper-left corner; incomplete
    border strips are discarded (no padding);
  * a patch is rejected if any pixel in either band is non-finite or <= 0, or if
    more than 1 % of its pixels are below FLOOR_DB (fill / no-data border);
  * at most K_PER_SCENE patches per scene, drawn with a fixed seed.

BAND ORDER: the files carry no band descriptions. The script reports the median
of each band; on land VV is normally several dB above VH.  Set BAND_VV / BAND_VH
below after checking the printed medians.
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import rasterio
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

PATCH = 252
K_PER_SCENE = 40
SEED = 20261211
FLOOR_DB = -50.0
MAX_FLOOR_FRAC = 0.01
BAND_VV, BAND_VH = 2, 1          # 1-based GeoTIFF band numbers (see BAND ORDER)

SPLIT = {"Berlin": "test", "Granada": "test", "Lisbon": "test", "Rome": "test",
         "Madrid": "val", "Normandy": "val", "Paris": "val", "Yorkshire_Dales": "val"}

raw = Path(sys.argv[1] if len(sys.argv) > 1 else "../data/raw")
raw = raw.resolve()
root = raw.parent.parent
pdir = root / "data" / "patches"
rdir = root / "results"
fdir = root / "figures"
for d in (pdir, rdir, fdir):
    d.mkdir(parents=True, exist_ok=True)

rng = np.random.default_rng(SEED)
rows, rej = [], []

for f in sorted(raw.glob("*.tif")):
    scene = f.stem
    if scene not in SPLIT:
        print(f"skip {f.name}: not in SPLIT")
        continue
    with rasterio.open(f) as ds:
        vv = ds.read(BAND_VV).astype(np.float64)
        vh = ds.read(BAND_VH).astype(np.float64)
    H, W = vv.shape
    nr, nc = H // PATCH, W // PATCH
    print(f"\n{scene}: {W} x {H}, median VV {10*np.log10(np.median(vv)):.1f} dB, "
          f"median VH {10*np.log10(np.median(vh)):.1f} dB, {nr*nc} candidate patches")

    def blocks(x):
        return x[:nr * PATCH, :nc * PATCH].reshape(nr, PATCH, nc, PATCH).swapaxes(1, 2)

    bad, floor = np.zeros((nr, nc), bool), np.zeros((nr, nc))
    for x in (vv, vh):
        b = blocks(x)
        bad |= ~np.all(np.isfinite(b) & (b > 0), axis=(2, 3))
        with np.errstate(divide="ignore", invalid="ignore"):
            fr = np.mean(10 * np.log10(np.where(b > 0, b, np.nan)) < FLOOR_DB, axis=(2, 3))
        floor = np.maximum(floor, fr)
    ok = ~bad & (floor <= MAX_FLOOR_FRAC)
    cand = np.argwhere(ok)
    k = min(K_PER_SCENE, len(cand))
    sel = cand[np.sort(rng.choice(len(cand), size=k, replace=False))]
    rej.append(dict(scene=scene, split=SPLIT[scene], candidates=nr * nc,
                    rejected_invalid=int(bad.sum()),
                    rejected_floor=int((~bad & (floor > MAX_FLOOR_FRAC)).sum()),
                    valid=len(cand), kept=k))

    data = np.empty((k, 2, PATCH, PATCH), np.float32)
    for p, (i, j) in enumerate(sel):
        r0, c0 = i * PATCH, j * PATCH
        data[p, 0] = vv[r0:r0 + PATCH, c0:c0 + PATCH]
        data[p, 1] = vh[r0:r0 + PATCH, c0:c0 + PATCH]
        for ch, name in ((0, "VV"), (1, "VH")):
            db = 10 * np.log10(data[p, ch].astype(np.float64))
            rows.append(dict(scene=scene, split=SPLIT[scene], patch=p, row0=r0, col0=c0,
                             band=name, mean_db=db.mean(), std_db=db.std(),
                             min_db=db.min(), max_db=db.max(), range_db=db.max() - db.min()))
    np.savez_compressed(pdir / f"{scene}.npz", sigma0=data, rows=sel[:, 0] * PATCH,
                        cols=sel[:, 1] * PATCH, channels=np.array(["VV", "VH"]))
    print(f"  kept {k} of {len(cand)} valid patches -> {pdir / (scene + '.npz')}")

    # quicklook (every s-th pixel, VV in dB) with patch outlines
    s = max(1, max(H, W) // 2000)
    q = 10 * np.log10(vv[::s, ::s])
    fig, ax = plt.subplots(figsize=(10, 10 * H / W))
    ax.imshow(q, cmap="gray", vmin=np.percentile(q, 1), vmax=np.percentile(q, 99))
    for r0, c0 in zip(sel[:, 0] * PATCH, sel[:, 1] * PATCH):
        ax.add_patch(plt.Rectangle((c0 / s, r0 / s), PATCH / s, PATCH / s,
                                   fill=False, ec="red", lw=0.8))
    ax.set_title(f"{scene} (VV, dB) - {k} patches, {SPLIT[scene]}")
    ax.axis("off")
    fig.savefig(fdir / f"quicklook_{scene}.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    del vv, vh

pd.DataFrame(rows).to_csv(rdir / "patch_list.csv", index=False)
pd.DataFrame(rej).to_csv(rdir / "patch_rejections.csv", index=False)
print("\n", pd.DataFrame(rej).to_string(index=False))
print(f"\nSaved {rdir / 'patch_list.csv'} and {rdir / 'patch_rejections.csv'}")
