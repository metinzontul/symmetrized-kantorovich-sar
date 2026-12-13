"""
Looks for polarization information (VV / VH) stored inside the RETINA GeoTIFF
files: band descriptions, GDAL metadata of every namespace, and all raw TIFF
tags (SNAP writes its DIMAP header, with band names such as Sigma0_VV, into a
private TIFF tag). Also prints the median of each band in dB.

Usage (from src):   python check_band_metadata.py
Writes ..\\results\\band_metadata.txt
"""
import re
from pathlib import Path
import numpy as np
import rasterio

import sys
ROOT = Path(sys.argv[1] if len(sys.argv) > 1 else "..").resolve()
RAW = ROOT / "data" / "raw"
out = []
def log(s=""):
    s = str(s).replace(str(RAW) + "\\", "data\\raw\\").replace(str(RAW) + "/", "data/raw/")   # no local paths in the record
    print(s)
    out.append(s)
PAT = re.compile(r"(Sigma0_[A-Za-z]{2}|\bV[VH]\b|\bH[HV]\b|polari[sz]ation[^<\n]{0,60}|band_?name[^<\n]{0,60})",
                 re.IGNORECASE)

try:
    import tifffile
except ImportError:
    tifffile = None
    log("tifffile not installed: raw TIFF tags skipped (pip install tifffile)")

for f in sorted(RAW.glob("*.tif")):
    log(f"\n===== {f.name}")
    with rasterio.open(f) as ds:
        log(f"bands {ds.count}, dtype {ds.dtypes}, descriptions {ds.descriptions}")
        for ns in [None] + list(ds.tag_namespaces() or []):
            log(f"dataset tags [{ns}]: {ds.tags(ns=ns) if ns else ds.tags()}")
        for b in range(1, ds.count + 1):
            log(f"band {b} tags: {ds.tags(b)}  namespaces: {ds.tag_namespaces(b)}")
            x = ds.read(b, out_shape=(ds.height // 8, ds.width // 8)).astype(np.float64)
            x = x[x > 0]
            log(f"band {b} median {10 * np.log10(np.median(x)):.2f} dB")
    if tifffile:
        with tifffile.TiffFile(f) as tf:
            page = tf.pages[0]
            for tag in page.tags.values():
                v = tag.value
                txt = v.decode("latin-1", "ignore") if isinstance(v, (bytes, bytearray)) else str(v)
                short = txt if len(txt) < 200 else txt[:200] + f" ... ({len(txt)} characters)"
                log(f"tag {tag.code} {tag.name}: {short}")
                hits = sorted(set(m.group(0) for m in PAT.finditer(txt)))
                if hits:
                    log(f"   -> polarization-related strings in tag {tag.code}: {hits[:30]}")
                    for m in re.finditer(r"<BAND_NAME>([^<]+)</BAND_NAME>|<BAND_INDEX>(\d+)</BAND_INDEX>", txt):
                        log(f"      {m.group(0)}")

(ROOT / "results").mkdir(exist_ok=True)
(ROOT / "results" / "band_metadata.txt").write_text("\n".join(out), encoding="utf-8")
print("\nSaved results/band_metadata.txt")
