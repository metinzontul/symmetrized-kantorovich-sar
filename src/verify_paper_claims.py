"""
Recomputes every numerical statement of Section 7 of the paper from the files
in results/ and tables/ (no Sentinel-1 data needed) and checks it against the
value written in the paper. Each line: PASS/FAIL, paper location, statement,
value computed from the records.

Usage (from src):  python verify_paper_claims.py
Writes ..\\results\\claims_check.txt
"""
import json
import re
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
R, T = ROOT / "results", ROOT / "tables"
CFGS = [f"{d}_S{s}_{b}" for d in ("D1", "D2") for s in (2, 3, 4) for b in ("VH", "VV")]
KC, KS, CP = "K^c, selected (q,xi,n)", "K, selected (q,xi,n)", "K, q=xi=1, n=15"
CLS = {"bilinear": "Bilinear", "bicubic": "Bicubic", "lanczos3": "Lanczos-3"}
CLASSICAL = ["Nearest neighbour", "Bilinear", "Bicubic", "Lanczos-3"]
out, nfail = [], 0


def check(where, claim, ok, value):
    global nfail
    nfail += not ok
    line = f"{'PASS' if ok else 'FAIL'}  [{where}] {claim}  ->  {value}"
    print(line)
    out.append(line)


def rng(x, d):
    return f"{min(x):.{d}f} .. {max(x):.{d}f}"


sel = {c: json.loads((R / f"selected_{c}.json").read_text()) for c in CFGS}
P = {c: pd.read_csv(R / f"test_patch_metrics_{c}.csv") for c in CFGS}
SC = {c: pd.read_csv(T / f"table_scene_SSIM_{c}.csv").set_index("method") for c in CFGS}
SUM = pd.read_csv(T / "summary_all_configs.csv").set_index("method")
V = {c: pd.read_csv(R / f"val_scores_{c}.csv") for c in CFGS}


def wide(c, metric):
    return P[c].pivot_table(index=["scene", "patch"], columns="method", values=metric)


# ------------------------------------------------------------ 7.1 data
inv = pd.read_csv(R / "data_inventory.csv")
check("7.1", "no pixel missing or sigma0 <= 0", int(inv.n_invalid.sum() + inv.n_nonpositive.sum()) == 0,
      f"invalid {inv.n_invalid.sum()}, nonpositive {inv.n_nonpositive.sum()}")
med = inv.pivot(index="file", columns="band", values="median")
dd = 10 * np.log10(med[2] / med[1])
check("7.1", "median of band 2 exceeds band 1 by 5.9-7.5 dB in every scene",
      bool((dd.round(1) >= 5.9).all() and (dd.round(1) <= 7.5).all()), rng(dd, 2) + " dB")
meta = (R / "band_metadata.txt").read_text(encoding="utf-8")
blocks = meta.split("=====")[1:]
okb = all(re.search(r"<BAND_INDEX>0</BAND_INDEX>\s*<BAND_NAME>Sigma0_VH</BAND_NAME>", b) and
          re.search(r"<BAND_INDEX>1</BAND_INDEX>\s*<BAND_NAME>Sigma0_VV</BAND_NAME>", b) for b in blocks)
check("7.1", "SNAP header: band index 0 = Sigma0_VH, 1 = Sigma0_VV in all 8 scenes", okb and len(blocks) == 8,
      f"{len(blocks)} scenes")
rej = pd.read_csv(R / "patch_rejections.csv")
check("7.1", "fill-region rule removed two patches in total", int(rej.rejected_floor.sum() + rej.rejected_invalid.sum()) == 2,
      int(rej.rejected_floor.sum() + rej.rejected_invalid.sum()))
pl = pd.read_csv(R / "patch_list.csv").drop_duplicates(["scene", "patch"])
check("7.1", "40 patches per scene, 320 in all", bool((pl.groupby("scene").size() == 40).all()) and len(pl) == 320,
      len(pl))
sp = pl.groupby("split").scene.unique().apply(sorted).to_dict()
check("7.1", "validation: Madrid, Normandy, Paris, Yorkshire_Dales; test: Berlin, Granada, Lisbon, Rome",
      sp.get("val") == ["Madrid", "Normandy", "Paris", "Yorkshire_Dales"] and sp.get("test") == ["Berlin", "Granada", "Lisbon", "Rome"],
      sp)
check("7.5", "160 test patches per setting", all(len(wide(c, "SSIM")) == 160 for c in CFGS),
      sorted({len(wide(c, 'SSIM')) for c in CFGS}))

# ------------------------------------------------------------ comparison with CP
g = {c: SUM.loc[KC, c] - SUM.loc[CP, c] for c in CFGS}
check("7.6", "K^c >= CP (n=15) in all twelve settings", all(v >= -5e-5 for v in g.values()), rng(g.values(), 4))
d1 = [g[c] for c in CFGS if c.startswith("D1")]
check("7.6", "(D1) SSIM gain over CP 0.012 .. 0.033", round(min(d1), 3) == 0.012 and round(max(d1), 3) == 0.033, rng(d1, 4))
w = [int((SC[c].loc[KC] > SC[c].loc[CP]).sum()) for c in CFGS if c.startswith("D1")]
check("7.6", "(D1) larger scene mean than CP on all four scenes", min(w) == 4, w)
d2 = [g[c] for c in CFGS if c.startswith("D2")]
check("7.6", "(D2) gain over CP at most 0.004", round(max(d2), 3) <= 0.004, rng(d2, 4))
pg = [wide(c, "PSNR")[KC].mean() - wide(c, "PSNR")[CP].mean() for c in CFGS if c.startswith("D1")]
check("7.6", "(D1) PSNR gain over CP 0.5 .. 1.1 dB", round(min(pg), 1) == 0.5 and round(max(pg), 1) == 1.1, rng(pg, 2))

# ------------------------------------------------------------ Figure 1 (phi0)
for b in ("VV", "VH"):
    v = V[f"D1_S2_{b}"]
    K = v[v.method == "K"]
    best = K.loc[K.groupby(["q", "xi"]).score.idxmax()]
    r = np.corrcoef(best.phi0, best.score)[0, 1]
    check("7.6/Fig.1", f"(D1) S=2 {b}: correlation of best score with phi0 is -0.96", round(r, 2) == -0.96, f"{r:.3f} ({len(best)} pairs)")
check("7.6/Fig.1", "32 pairs (q, xi)", len(best) == 32, len(best))
for b in ("VV", "VH"):
    v = V[f"D1_S2_{b}"]
    kc = v[v.method == "Kc"]
    nn = int((kc.score >= kc.score.max() - 1e-3).sum())
    check("7.6", f"(D1) S=2 {b}: more than 200 of 512 K^c candidates within 1e-3 of the best", nn > 200 and len(kc) == 512,
          f"{nn} of {len(kc)}")
for b in ("VV", "VH"):
    c = f"D1_S2_{b}"
    check("7.6", f"(D1) S=2 {b}: K^c and bilinear equal SSIM to 4 decimals",
          round(SUM.loc[KC, c], 4) == round(SUM.loc['Bilinear', c], 4), f"{SUM.loc[KC, c]:.5f} vs {SUM.loc['Bilinear', c]:.5f}")
for c in [x for x in CFGS if x.startswith("D2")]:
    K = V[c][V[c].method == "K"]
    best = K.loc[K.groupby(["q", "xi"]).score.idxmax()]
    r = np.corrcoef(best.phi0, best.score)[0, 1]
    check("7.6", f"{c}: correlation weak and positive under (D2)", 0 < r < 0.5, f"{r:.3f}")

# ------------------------------------------------------------ classical
s3 = [c for c in CFGS if c.startswith("D1") and "S2" not in c]
check("7.6", "(D1) S>=3: K^c has the largest mean SSIM of all methods",
      all(SUM[c].idxmax() == KC for c in s3), [SUM[c].idxmax() for c in s3])
gain = [SUM.loc[KC, c] - SUM.loc[CLS[sel[c]["best_classical"]], c] for c in s3]
check("7.6/Abstract", "mean SSIM gain over best classical 0.0065 .. 0.0102",
      round(min(gain), 4) == 0.0065 and round(max(gain), 4) == 0.0102, rng(gain, 4))
check("Concl.", "(D1) S>=3: K^c highest SSIM of all methods on every test scene",
      all((SC[c].idxmax() == KC).all() for c in s3), {c: SC[c].idxmax().tolist().count(KC) for c in s3})
best_cl = [SUM.loc[CLASSICAL, c].max() for c in s3]
check("7.6", "best classical (in the table) is the best of all classical methods on test",
      all(abs(SUM.loc[CLS[sel[c]['best_classical']], c] - m) < 1e-12 for c, m in zip(s3, best_cl)), "")
sd = np.concatenate([(SC[c].loc[KC] - SC[c].loc[CLASSICAL].max()).values for c in s3])
check("7.6", "scene-level differences positive, 0.0042 .. 0.0121",
      sd.min() > 0 and round(sd.min(), 4) == 0.0042 and round(sd.max(), 4) == 0.0121, rng(sd, 5))
win = [100 * ((wide(c, "SSIM")[KC] - wide(c, "SSIM")[CLS[sel[c]['best_classical']]]) > 0).mean() for c in s3]
check("7.6", "K^c better on 97 .. 100 % of test patches", round(min(win)) == 97 and round(max(win)) == 100, rng(win, 1))
ps = [wide(c, "PSNR")["Bilinear"].mean() - wide(c, "PSNR")[KC].mean() for c in s3]
check("7.6/Abstract", "bilinear PSNR higher by 0.08 .. 0.21 dB", round(min(ps), 2) == 0.08 and round(max(ps), 2) == 0.21, rng(ps, 3))
E = wide("D1_S4_VV", "ENL_ratio").mean()
check("7.6", "ENL ratio K^c 1.71, bilinear 2.09 (D1 S4 VV)", round(E[KC], 2) == 1.71 and round(E["Bilinear"], 2) == 2.09,
      f"{E[KC]:.3f}, {E['Bilinear']:.3f}")
check("7.6", "(D1) S=2: bicubic best classical", all(sel[c]["best_classical"] == "bicubic" for c in ("D1_S2_VH", "D1_S2_VV")), "")
d2c = [c for c in CFGS if c.startswith("D2")]
lan = [c for c in d2c if SUM[c].idxmax() == "Lanczos-3"]
check("7.6/Abstract", "(D2) Lanczos-3 largest mean SSIM in 5 of 6 settings", len(lan) == 5, lan)
c = "D2_S4_VH"
check("7.6", "(D2) S=4 VH: K^c larger by 0.0008 on 2 of 4 scenes",
      round(SUM.loc[KC, c] - SUM.loc["Lanczos-3", c], 4) == 0.0008 and int((SC[c].loc[KC] > SC[c].loc["Lanczos-3"]).sum()) == 2,
      f"{SUM.loc[KC, c] - SUM.loc['Lanczos-3', c]:+.5f}, {(SC[c].loc[KC] > SC[c].loc['Lanczos-3']).sum()}/4")
nsel = [sel[c]["Kc_selected"]["n"] for c in d2c]
check("7.6/Rem.", "(D2) selected n of K^c 8 .. 12", min(nsel) == 8 and max(nsel) == 12, nsel)
cpnn = [SUM.loc[CP, c] - SUM.loc["Nearest neighbour", c] for c in d2c]
kcnn = [SUM.loc[KC, c] - SUM.loc["Nearest neighbour", c] for c in d2c]
check("7.6/Rem.", "(D2) CP exceeds NN by at most 0.0030", round(max(cpnn), 4) <= 0.0030, rng(cpnn, 4))
check("7.6/Rem.", "(D2) K^c exceeds NN by at most 0.0064", round(max(kcnn), 4) == 0.0064, rng(kcnn, 4))
c = "D2_S2_VH"
vals = [round(SUM.loc[m, c], 4) for m in (CP, KC, "Nearest neighbour")]
check("7.6/Rem.", "(D2) S=2 VH: CP, K^c, NN all 0.6947", vals == [0.6947] * 3, vals)

# ------------------------------------------------------------ Figure 2
v = V["D1_S4_VV"]
cl = v[v.method.isin(["bilinear", "bicubic", "lanczos3"])].score.max()
kc = v[v.method == "Kc"].groupby("n").score.max()
check("7.6/Fig.2", "(D1) S=4: K^c above classical for n >= 3 (and not for n < 3)",
      bool((kc[kc.index >= 3] > cl).all() and (kc[kc.index < 3] <= cl).all()), f"first n above: {kc[kc > cl].index.min()}")
k11 = v[(v.method == "K") & (v.q == 1) & (v.xi == 1)].set_index("n").score
check("7.6/Fig.2", "(D1) S=4: K^s with q=xi=1 peaks at n=6", int(k11.idxmax()) == 6, int(k11.idxmax()))
v = V["D2_S2_VV"]
bic = v[v.method == "bicubic"].score.max()
nnop = v[v.method.isin(["K", "Kc"])].groupby("n").score.max()
check("7.6/Fig.2", "(D2) S=2: all NN operators below bicubic for every n", bool((nnop < bic).all()), f"max {nnop.max():.4f} < {bic:.4f}")

# ------------------------------------------------------------ Figure 3
for c, scene_expected in (("D1_S4_VV", "Lisbon"), ("D2_S2_VV", "Granada")):
    G = (wide(c, "SSIM")[KC] - wide(c, "SSIM")["Bilinear"]).sort_values()
    sc, pa = G.index[len(G) // 2]
    check("7.6/Fig.3", f"{c}: median-gain patch is from {scene_expected}", sc == scene_expected, f"{sc} patch {pa}")

# ------------------------------------------------------------ parameters
imp_c, imp_s = [], []
for c in CFGS:
    s = sel[c]
    imp_c.append(s["Kc_selected"]["val_ssim"] - s["Kc_11_selected"]["val_ssim"])
    if c.startswith("D1"):
        imp_s.append(s["K_selected"]["val_ssim"] - s["K_cp_selected"]["val_ssim"])
check("7.6", "K^c: (q,xi,n) improves validation SSIM over n only by at most 0.0023", round(max(imp_c), 4) == 0.0023, rng(imp_c, 4))
check("7.6", "K^s: improvement under (D1) 0.007 .. 0.022", round(min(imp_s), 3) == 0.007 and round(max(imp_s), 3) == 0.022, rng(imp_s, 4))
q50 = [c for c in CFGS if sel[c]["Kc_selected"]["q"] == 50]
check("7.6", "q = 50 in four of twelve settings, all (D1) S>=3", sorted(q50) == sorted(s3), q50)
s = sel["D1_S4_VV"]["K_selected"]
check("7.6", "K^s in Table 4: n=30, xi=0.25", s["n"] == 30 and s["xi"] == 0.25, s)
n3 = sorted({sel[c]["Kc_selected"]["n"] for c in CFGS if "_S3_" in c and c.startswith("D1")})
check("Rem.", "(D1) S=3: selected n of K^c is 7 or 25", n3 == [7, 25], n3)
alln = [sel[c]["Kc_selected"]["n"] for c in CFGS]
check("7.7", "selected n in Table 3 between 6 and 25, most between 6 and 12",
      min(alln) == 6 and max(alln) == 25 and sum(6 <= n <= 12 for n in alln) > len(alln) / 2, sorted(alln))
Tr = pd.read_csv(T / "table_D1_S4_VV.csv").set_index("method").SSIM_mean
check("7.7", "tuning (q,xi) raised test SSIM of K^c from 0.5169 to 0.5185",
      round(Tr["K^c, q=xi=1, selected n"], 4) == 0.5169 and round(Tr[KC], 4) == 0.5185,
      f"{Tr['K^c, q=xi=1, selected n']:.4f} -> {Tr[KC]:.4f}")

# ------------------------------------------------------------ linear domain
L = pd.concat([pd.read_csv(T / f"linear_D2_S{s}.csv") for s in (2, 3, 4)])
bl = L[L.method.isin(["Bicubic", "Lanczos-3"])]
check("7.6", "bicubic/Lanczos-3 nonpositive values in 81 .. 100 % of patches",
      round(bl.patches_neg_pct.min()) == 81 and round(bl.patches_neg_pct.max()) == 100, rng(bl.patches_neg_pct, 1))
pos = L[~L.method.isin(["Bicubic", "Lanczos-3"])]
check("7.6", "positive methods: no nonpositive value", float(pos.neg_pct.max()) == 0 and float(pos.patches_neg_pct.max()) == 0, "")
check("7.6", "bicubic/Lanczos-3 maximum exceeds max A by 0.03 .. 0.14 dB on average",
      round(bl.overshoot_db.min(), 2) == 0.03 and round(bl.overshoot_db.max(), 2) == 0.14, rng(bl.overshoot_db, 3))
sub = ["Bicubic", "Lanczos-3", "Nearest neighbour", "K^c, selected (q,xi,n)"]
for s, b, expect in ((3, "VV", "Kc"), (4, "VV", "Kc"), (3, "VH", "tie"), (4, "VH", "NN+0.0001"), (2, "VV", "Lan"), (2, "VH", "Lan")):
    x = L[(L.config == f"D2_S{s}") & (L.band == b)].set_index("method").SSIM_dB[sub].round(4)
    if expect == "Kc":
        ok = x.idxmax() == sub[3] and x[sub[3]] > x.drop(sub[3]).max()
    elif expect == "tie":
        ok = x[sub[3]] == x[sub[2]] == x.max()
    elif expect == "NN+0.0001":
        ok = round(x[sub[2]] - x[sub[3]], 4) == 0.0001 and x.idxmax() == sub[2]
    else:
        ok = x.idxmax() == "Lanczos-3"
    check("7.6", f"linear S={s} {b}: {expect}", bool(ok), x.to_dict())

# ------------------------------------------------------------ runtime
rec = json.loads((R / "timing_v2_record.json").read_text())
E1 = pd.DataFrame(rec["E1"])
sl = rec["E1_slopes"]
check("7.6", "slopes 1.06 / 1.05 / 1.11", [round(sl[k], 2) for k in ("Kc_6_50_2", "Ks_15_1_1", "bilinear")] == [1.06, 1.05, 1.11], sl)
big = E1[E1.m == E1.m.max()].set_index("method")
check("7.6", "largest output: 0.37 / 0.36 / 0.34 s",
      [round(big.total_med[k], 2) for k in ("Kc_6_50_2", "Ks_15_1_1", "bilinear")] == [0.37, 0.36, 0.34], big.total_med.round(4).to_dict())
iqr = ((E1.total_q3 - E1.total_q1) / E1.total_med * 100)
check("7.6", "IQR below 2 % of the median (largest output)", bool((iqr[E1.m == E1.m.max()] < 2).all()),
      f"largest: {iqr[E1.m == E1.m.max()].round(2).tolist()}, all sizes: max {iqr.max():.1f} %")
frac = big.apply_med / big.total_med * 100
check("7.6", "largest output: more than 95 % of the time in the sparse products", bool((frac > 95).all()), frac.round(1).to_dict())
check("7.6", "nonzero weights per row about 3.5 / 2.7 / 2", [round(big.nnz_per_row[k], 1) for k in ("Kc_6_50_2", "Ks_15_1_1", "bilinear")] == [3.5, 2.7, 2.0],
      big.nnz_per_row.round(2).to_dict())
check("7.6", "peak memory about 770 MB", bool((abs(big.peak_MB - 768) < 5).all()), big.peak_MB.round(0).to_dict())
env = rec["environment"]
check("7.6", "hardware/software as stated", env["cpu_model"].endswith("i9-12900") and env["physical_cpus"] == 16 and env["logical_cpus"] == 24
      and round(env["ram_GB"]) == 128 and env["python"] == "3.11.18" and env["numpy"] == "2.4.6" and env["scipy"] == "1.17.1",
      f"{env['cpu_model']}, {env['physical_cpus']}/{env['logical_cpus']}, {env['ram_GB']} GB")
check("7.6", "bilinear sparse = dense reference", max(v for k, v in env.items() if k.startswith("check_bilinear")) == 0, "")
check("Alg.1", "grouped = truncated cell sum below 1e-14", max(v for k, v in env.items() if k.startswith("check_grouped")) < 1e-14, "")
E2 = pd.DataFrame(rec["E2_n_sweep"])
for tag, cells, build, t0, t1 in (("Kc_q50_xi2", 16, 4, 0.091, 0.070), ("Ks_q1_xi1", 28, 6, 0.110, 0.074)):
    e = E2[E2.method == tag].set_index("n")
    ok = (abs(e.cells_per_row - cells) < 1.1).all() and (abs(e.build_med * 1e3 - build) < 0.6).all() \
        and round(e.total_med.iloc[0], 3) == t0 and round(e.total_med.iloc[-1], 3) == t1 and (e.total_med.diff().dropna() < 0.002).all()
    check("7.6/Fig.5", f"n sweep {tag}: cells ~{cells}, build ~{build} ms, total {t0} -> {t1} s, not increasing", bool(ok),
          f"cells {e.cells_per_row.min():.1f}-{e.cells_per_row.max():.1f}, build {e.build_med.min() * 1e3:.1f}-{e.build_med.max() * 1e3:.1f} ms, "
          f"total {e.total_med.iloc[0]:.3f} -> {e.total_med.iloc[-1]:.3f}")
D = pd.DataFrame(rec["E3_direct"])
check("7.6", "direct sum: 50 sampled pixels, 0 .. 3 at the border", bool((D.sample_pixels == 50).all()) and D.sample_border_pixels.min() == 0
      and D.sample_border_pixels.max() == 3, D.sample_border_pixels.tolist())
r = rec["direct_vs_separable_at_largest_direct_size"]
check("7.6", "direct estimate 6.6e3 s / 4.0e4 s vs 0.014 s for both, factors ~5e5 / ~3e6",
      f"{r['Kc_6_50_2']['direct_estimate_s']:.1e}" == "6.6e+03" and f"{r['Ks_15_1_1']['direct_estimate_s']:.1e}" == "4.0e+04"
      and round(r["Kc_6_50_2"]["separable_measured_s"], 3) == 0.014 and round(r["Ks_15_1_1"]["separable_measured_s"], 3) == 0.014
      and round(r["Kc_6_50_2"]["ratio"], -5) == 5e5 and round(r["Ks_15_1_1"]["ratio"], -6) == 3e6,
      {k: (round(v["direct_estimate_s"]), round(v["separable_measured_s"], 4), f"{v['ratio']:.1e}") for k, v in r.items()})

# ------------------------------------------------------------ theory checks
L2 = pd.read_csv(T / "check_L2_D2_S2_VV.csv")
sl = []
for o, g2 in L2.groupby("operator"):
    m = g2.groupby("n").L2.mean()
    sl.append(np.polyfit(np.log(m.index[2:]), np.log(m.values[2:]), 1)[0])
check("7.6/Fig.6", "slopes for n >= 4 between -0.494 and -0.501", round(max(sl), 3) == -0.494 and round(min(sl), 3) == -0.501, rng(sl, 3))
check("7.6/Fig.6", "20 patches, n in {1,2,4,8,16,32}", len(L2) == 4 * 20 * 6 and sorted(L2.n.unique()) == [1, 2, 4, 8, 16, 32], len(L2))
check("7.6", "L2 bound holds; errors at most 6e-4 times the bound", bool((L2.L2 <= L2.bound).all()) and (L2.L2 / L2.bound).max() < 6e-4,
      f"{(L2.L2 / L2.bound).max():.2e}")
Tc = pd.read_csv(T / "check_truncation_D2_S2_VV.csv")
check("7.6", "truncation error below bound for R in {2,3,4,6,8,10,12}",
      bool((Tc.observed <= Tc.bound).all()) and sorted(Tc.R.unique()) == [2, 3, 4, 6, 8, 10, 12], sorted(Tc.R.unique()))
Cs = pd.read_csv(T / "check_cssim_D2_S2_VV.csv")
check("7.6", "cSSIM inequality holds for all patches and n", bool((Cs.one_minus_cssim <= Cs.bound).all()), len(Cs))

print(f"\n{len(out) - nfail} PASS, {nfail} FAIL")
out.append(f"\n{len(out) - nfail} PASS, {nfail} FAIL")
(R / "claims_check.txt").write_text("\n".join(out) + "\n", encoding="utf-8")
