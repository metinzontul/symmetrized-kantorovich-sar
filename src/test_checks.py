"""
Sanity checks to run before any experiment.  Usage:  python test_checks.py
Every line must end with PASS.
"""
import numpy as np
import symkant as sk

rng = np.random.default_rng(20261211)
results = []


def check(name, ok, info=""):
    results.append(ok)
    print(f"{'PASS' if ok else 'FAIL'}  {name}  {info}")


# 1. q = xi = 1 equals the Costarelli-Piconi tanh density (Remark 2)
t = np.linspace(-10, 10, 2001)
err = np.max(np.abs(sk.phi(t, 1, 1) - 0.25 * (np.tanh(t + 1) - np.tanh(t - 1))))
check("phi_{1,1} = tanh density", err < 1e-15, f"max diff {err:.1e}")

# 2. evenness, q <-> 1/q, partition of unity, integral one (Prop. 1)
for q, xi in [(1, 1), (5, 0.5), (50, 1), (20, 2)]:
    tt = rng.uniform(-3, 3, 50)
    e1 = np.max(np.abs(sk.phi(tt, q, xi) - sk.phi(-tt, q, xi)))
    e2 = np.max(np.abs(sk.phi(tt, q, xi) - sk.phi(tt, 1 / q, xi)))
    k = np.arange(-400, 401)
    e3 = np.max(np.abs(sk.phi(tt[:, None] - k[None, :], q, xi).sum(1) - 1))
    x = np.linspace(-200, 200, 400001)
    e4 = abs(np.trapezoid(sk.phi(x, q, xi), x) - 1)
    check(f"kernel properties q={q}, xi={xi}", max(e1, e2, e3, e4) < 1e-9,
          f"even {e1:.0e}, 1/q {e2:.0e}, PU {e3:.0e}, int {e4:.0e}")

# 3. bimodality threshold (Prop. 2): local min at 0 iff q + 1/q > kappa
for q, xi in [(4, 0.5), (5, 0.5), (8, 1), (9, 1), (50, 2), (60, 2)]:
    h = 1e-3
    convex_at_0 = sk.phi(h, q, xi) > sk.phi(0, q, xi)
    check(f"bimodality q={q}, xi={xi}", convex_at_0 == sk.is_bimodal(q, xi),
          f"bimodal={sk.is_bimodal(q, xi)}")

# 4. Delta: numeric value <= explicit bound (2.5)
for q, xi in [(1, 0.5), (10, 1), (50, 2)]:
    dn, db = sk.Delta_numeric(q, xi), sk.Delta_bound(q, xi)
    check(f"Delta numeric <= bound q={q}, xi={xi}", dn <= db * (1 + 1e-12), f"{dn:.3f} <= {db:.3f}")

# 5. separable implementation = direct double sum (small image)
A = rng.normal(-12, 4, (6, 5))
for S, model in [(2, "D1"), (3, "D2"), (4, "D2")]:
    t1 = sk.output_nodes(6 * S, S, model)
    t2 = sk.output_nodes(5 * S, S, model)
    for (n, q, xi) in [(1, 1, 1), (3, 10, 0.5), (5, 2, 2)]:
        a = sk.K_sym(A, t1, t2, n, q, xi, truncate=False)
        b = sk.K_sym_direct(A, t1, t2, n, q, xi)
        e = np.max(np.abs(a - b))
        check(f"separable = direct S={S} {model} n={n} q={q} xi={xi}", e < 1e-10, f"{e:.1e}")

# 6. truncation error <= eps (Theorem 4)
A = rng.normal(-15, 5, (63, 63))
t = sk.output_nodes(252, 4, "D2")
for (n, q, xi) in [(2, 1, 1), (4, 50, 0.5), (8, 20, 2)]:
    full = sk.K_sym(A, t, t, n, q, xi, truncate=False)
    trunc = sk.K_sym(A, t, t, n, q, xi, eps=1e-6)
    e = np.max(np.abs(full - trunc))
    check(f"truncation <= 1e-6 n={n} q={q} xi={xi}", e <= 1e-6, f"{e:.1e}")

# 7. constants reproduced; output between min and max (positivity)
A = rng.normal(-15, 5, (40, 40))
t = sk.output_nodes(80, 2, "D1")
c = sk.K_sym(np.full((40, 40), -7.3), t, t, 3, 10, 0.5)
check("constant image reproduced", np.max(np.abs(c + 7.3)) < 1e-12)
o = sk.K_sym(A, t, t, 2, 50, 0.5)
check("output inside [min A, max A]", (o.min() >= A.min() - 1e-12) and (o.max() <= A.max() + 1e-12))

# 8. large n -> nearest neighbour (Remark 4), D2 nodes avoid pixel edges
t = sk.output_nodes(80, 2, "D2")
e = np.max(np.abs(sk.K_sym(A, t, t, 200, 1, 1) - sk.interp_classical(A, t, t, "nearest")))
check("n=200 close to nearest neighbour", e < 1e-6, f"{e:.1e}")

# 9. nearest-neighbour tie rule: A=(10,20), node t=1 gives 10
check("NN tie rule", sk.interp_classical(np.array([[10.0, 20.0]]), np.array([0.5]),
                                          np.array([1.0]), "nearest")[0, 0] == 10.0)

# 10. D1: interpolators return B exactly at retained pixels
B = rng.normal(-15, 5, (252, 252))
for S in (2, 3, 4):
    A = sk.degrade_D1(B, S)
    t = sk.output_nodes(252, S, "D1")
    keep = np.arange(sk.s0_of(S) - 1, 252, S)
    for meth in ("nearest", "bilinear", "bicubic", "lanczos3"):
        Bh = sk.interp_classical(A, t, t, meth)
        e = np.max(np.abs(Bh[np.ix_(keep, keep)] - A))
        check(f"D1 exact at kept pixels S={S} {meth}", e < 1e-10, f"{e:.1e}")

# 11. classical methods reproduce constants
for meth in ("nearest", "bilinear", "bicubic", "lanczos3"):
    t = sk.output_nodes(84, 3, "D2")
    e = np.max(np.abs(sk.interp_classical(np.full((28, 28), 4.2), t, t, meth) - 4.2))
    check(f"constant reproduced {meth}", e < 1e-12)

# 12. metrics: identity, and SSIM equals scikit-image with paper settings
B = rng.normal(-15, 5, (64, 64))
check("MSE=0, PSNR=inf, SSIM=1 for identical images",
      sk.mse(B, B) == 0 and sk.psnr(B, B) == np.inf and abs(sk.ssim(B, B) - 1) < 1e-12)
try:
    from skimage.metrics import structural_similarity
    Bh = B + rng.normal(0, 2, B.shape)
    L = B.max() - B.min()
    ref = structural_similarity(B, Bh, data_range=L, gaussian_weights=True, sigma=1.5,
                                use_sample_covariance=False)
    e = abs(sk.ssim(B, Bh) - ref)
    check("SSIM = scikit-image", e < 1e-10, f"{e:.1e}")
except ImportError:
    print("SKIP  scikit-image not installed")

# 13. cell-centred operator K_n^c: separable = direct, truncation, bounds
A = rng.normal(-12, 4, (6, 5))
for S, model in [(2, "D1"), (3, "D2")]:
    t1, t2 = sk.output_nodes(6 * S, S, model), sk.output_nodes(5 * S, S, model)
    for (n, q, xi) in [(1, 1, 1), (3, 10, 0.5)]:
        e = np.max(np.abs(sk.K_sym(A, t1, t2, n, q, xi, truncate=False, centred=True)
                          - sk.K_sym_direct(A, t1, t2, n, q, xi, centred=True)))
        check(f"centred: separable = direct S={S} {model} n={n} q={q} xi={xi}", e < 1e-10, f"{e:.1e}")
A = rng.normal(-15, 5, (63, 63))
t = sk.output_nodes(252, 4, "D2")
for (n, q, xi) in [(1, 1, 1), (4, 50, 0.5), (8, 20, 2)]:
    e = np.max(np.abs(sk.K_sym(A, t, t, n, q, xi, truncate=False, centred=True)
                      - sk.K_sym(A, t, t, n, q, xi, centred=True)))
    check(f"centred: truncation <= 1e-6 n={n} q={q} xi={xi}", e <= 1e-6, f"{e:.1e}")
o = sk.K_sym(A, t, t, 2, 50, 0.5, centred=True)
check("centred: constants and range", (o.min() >= A.min() - 1e-12) and (o.max() <= A.max() + 1e-12)
      and np.max(np.abs(sk.K_sym(np.full((63, 63), 3.0), t, t, 2, 1, 1, centred=True) - 3)) < 1e-12)
# denominator lower bound Delta^{-d}, all nodes incl. boundary (proof of Prop. c-uniform)
for (n, q, xi) in [(1, 1, 1), (2, 10, 0.5), (3, 50, 2)]:
    tt = np.linspace(0, 63, 2001)
    G = sk._pixel_weights(tt, 63, n, q, xi, centred=True).sum(1)
    check(f"centred: S_n^c >= 1/Delta n={n} q={q} xi={xi}", G.min() >= 1 / sk.Delta_numeric(q, xi) - 1e-12,
          f"{G.min():.4f} >= {1 / sk.Delta_numeric(q, xi):.4f}")

# 14. edge limits (Proposition on pixel edges): K^s -> ((1-phi0) a + (1+phi0) b)/2, K^c -> (a+b)/2
a_, b_ = 1.0, 3.0
Aedge = np.array([[a_] * 5 + [b_] * 5])            # 1 x 10, edge between pixels 5 and 6 at t = 5
for q, xi in [(1, 1), (50, 1), (5, 0.5)]:
    n = 60
    ks = sk.K_sym(Aedge.T, np.array([5.0]), np.array([0.5]), n, q, xi, truncate=False)[0, 0]
    kc = sk.K_sym(Aedge.T, np.array([5.0]), np.array([0.5]), n, q, xi, truncate=False, centred=True)[0, 0]
    p0 = sk.phi0(q, xi)
    lim_s = ((1 - p0) * a_ + (1 + p0) * b_) / 2
    check(f"edge limit q={q} xi={xi}", abs(ks - lim_s) < 1e-6 and abs(kc - (a_ + b_) / 2) < 1e-6
          and abs(p0 - sk.phi(0, q, xi)) < 1e-15, f"K^s {ks:.4f} vs {lim_s:.4f}, K^c {kc:.4f}")

print(f"\n{sum(results)}/{len(results)} checks passed")
