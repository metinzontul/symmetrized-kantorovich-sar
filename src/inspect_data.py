"""
Inspect the RETINA GeoTIFF files before any experiment.
Usage (from the src folder):  python inspect_data.py ..\\data\\raw
Writes ..\\results\\data_inventory.csv
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import rasterio

raw = Path(sys.argv[1] if len(sys.argv) > 1 else "../data/raw")
rows = []
for f in sorted(raw.glob("*.tif*")):
    with rasterio.open(f) as ds:
        print(f"\n== {f.name}: {ds.width} x {ds.height}, {ds.count} bands, dtype {ds.dtypes}, CRS {ds.crs}")
        print(f"   band descriptions: {ds.descriptions}, nodata: {ds.nodata}")
        for b in range(1, ds.count + 1):
            x = ds.read(b).astype(np.float64)
            valid = np.isfinite(x)
            if ds.nodata is not None:
                valid &= x != ds.nodata
            pos = valid & (x > 0)
            v = x[valid]
            info = dict(file=f.name, band=b, description=ds.descriptions[b - 1],
                        width=ds.width, height=ds.height,
                        n_invalid=int((~valid).sum()), n_nonpositive=int((valid & (x <= 0)).sum()),
                        min=float(v.min()), max=float(v.max()), median=float(np.median(v)),
                        full_patches_252=(ds.height // 252) * (ds.width // 252))
            # Linear sigma0 is >= 0 and mostly < 1; dB values are mostly negative.
            info["looks_like"] = "dB" if np.median(v) < 0 else "linear"
            rows.append(info)
            print(f"   band {b}: min {info['min']:.4g}, max {info['max']:.4g}, median {info['median']:.4g}, "
                  f"invalid {info['n_invalid']}, <=0 {info['n_nonpositive']} -> looks {info['looks_like']}")

out = Path("../results")
out.mkdir(exist_ok=True)
pd.DataFrame(rows).to_csv(out / "data_inventory.csv", index=False)
print(f"\nSaved {out / 'data_inventory.csv'} ({len(rows)} rows)")
