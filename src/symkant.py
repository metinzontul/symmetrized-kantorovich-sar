"""
symkant.py - Symmetrized Kantorovich NN operators on boxes (d = 2) and the
reference methods / metrics of Section 7 of
Anastassiou, Karateke, Zontul (2026).

All formula numbers refer to the manuscript version of 11 Dec 2026.
Every array is float64. Image indices are 0-based in code, 1-based in the paper.
"""
import numpy as np
from scipy.ndimage import correlate1d

# ---------------------------------------------------------------------------
# 1. Kernel (Section 2)
# ---------------------------------------------------------------------------

def mu1(t, xi):
    """mu_{1,xi}(t), eq. (2.3). Overflow of cosh gives mu = 0, which is correct."""
    t = np.asarray(t, dtype=float)
    with np.errstate(over="ignore"):
        return np.sinh(2 * xi) / (2.0 * (np.cosh(2 * xi * t) + np.cosh(2 * xi)))


def c_q(q, xi):
    """c_{q,xi} = log(q)/(2 xi), eq. (2.1)."""
    return np.log(q) / (2.0 * xi)


def phi(t, q, xi):
    """Symmetrized density phi_{q,xi}, Proposition 1(b)."""
    c = c_q(q, xi)
    return 0.5 * (mu1(np.asarray(t, float) - c, xi) + mu1(np.asarray(t, float) + c, xi))


def kappa(xi):
    """Bimodality threshold of Proposition 2."""
    a = np.cosh(2 * xi)
    return a + np.sqrt(a * a + 8.0)


def is_bimodal(q, xi):
    return q + 1.0 / q > kappa(xi)


def W_const(q, xi):
    """W_{q,xi} = (q + 1/q) e^{2 xi}, Lemma 1."""
    return (q + 1.0 / q) * np.exp(2 * xi)


def Delta_numeric(q, xi, npts=40001):
    """Delta_{q,xi} = max_{|t|<=2} 1/phi(t), eq. (2.5), on a fine grid."""
    t = np.linspace(-2.0, 2.0, npts)
    return float(np.max(1.0 / phi(t, q, xi)))


def Delta_bound(q, xi):
    """Explicit upper bound in (2.5)."""
    c = abs(c_q(q, xi))
    return 2.0 * (np.cosh(2 * xi * (2 + c)) + np.cosh(2 * xi)) / np.sinh(2 * xi)


def R_eps(q, xi, B, eps=1e-6, d=2, delta=None):
    """Truncation radius of Theorem 4."""
    if B <= 0:
        return 2.0
    if delta is None:
        delta = Delta_numeric(q, xi)
    val = np.log(2 * B * d * W_const(q, xi) * delta ** d / eps) / (2 * xi)
    return max(2.0, val)


# ---------------------------------------------------------------------------
# 2. Degradation models and output nodes (Sections 7.2-7.3)
# ---------------------------------------------------------------------------

def s0_of(S):
    return int(np.ceil(S / 2))


def degrade_D1(B, S):
    """Decimation: keep pixel (j-1)S+s0 of every block (1-based)."""
    s0 = s0_of(S)
    return B[s0 - 1::S, s0 - 1::S].copy()


def degrade_D2(B, S):
    """Block average in linear power, result in dB."""
    M, N = B.shape
    P = 10.0 ** (B / 10.0)
    P = P.reshape(M // S, S, N // S, S).mean(axis=(1, 3))
    return 10.0 * np.log10(P)


def output_nodes(M, S, model):
    """t_i^{(1)}, i = 1..M, in the coordinates of Q_A (Section 7.3)."""
    i = np.arange(1, M + 1, dtype=float)
    if model == "D2":
        return (i - 0.5) / S
    if model == "D1":
        return (i - s0_of(S)) / S + 0.5
    raise ValueError(model)


# ---------------------------------------------------------------------------
# 3. Symmetrized Kantorovich operator K_n^s (Definition 1(b), Remark 6)
# ---------------------------------------------------------------------------

def _pixel_weights(t, m, n, q, xi, R=None, centred=False):
    """Matrix G (len(t) x m): G[i,j] = sum over subcells k of pixel j of
    phi(n t_i - k), restricted to |n t_i - k| < R (R=None: no truncation).
    Subcells of pixel j (0-based) are k = n j, ..., n j + n - 1, cf. (3.3).
    centred=True: kernel phi(n t - k - 1/2), centred at the cell centre
    (k + 1/2)/n (cell-centred operator K_n^c)."""
    k = np.arange(n * m, dtype=float) + (0.5 if centred else 0.0)
    arg = n * np.asarray(t, float)[:, None] - k[None, :]
    P = phi(arg, q, xi)
    if R is not None:
        P = np.where(np.abs(arg) < R, P, 0.0)
    return P.reshape(len(t), m, n).sum(axis=2)


def K_sym(A, t1, t2, n, q=1.0, xi=1.0, eps=1e-6, truncate=True, centred=False):
    """K_n^s(f_A; t_{i,l}) on the tensor grid t1 x t2.
    Coefficients are the pixel values (3.3); separable form of Remark 6.
    With truncate=True the radius R_eps of Theorem 4 is used with
    B = max |a_{j,k}| (absolute value: dB values can be negative)."""
    A = np.asarray(A, float)
    m1, m2 = A.shape
    R = R_eps(q, xi, float(np.max(np.abs(A))), eps) if truncate else None
    G1 = _pixel_weights(t1, m1, n, q, xi, R, centred)
    G2 = _pixel_weights(t2, m2, n, q, xi, R, centred)
    r, s = G1.sum(1), G2.sum(1)
    return (G1 @ A @ G2.T) / np.outer(r, s)


def K_sym_direct(A, t1, t2, n, q=1.0, xi=1.0, centred=False):
    """Direct double sum of Definition 1(b). Only for small test images."""
    A = np.asarray(A, float)
    m1, m2 = A.shape
    k1 = np.arange(n * m1)
    k2 = np.arange(n * m2)
    C = A[k1 // n][:, k2 // n]                     # cell means, (3.3)
    h = 0.5 if centred else 0.0
    out = np.empty((len(t1), len(t2)))
    for i, a in enumerate(t1):
        for l, b in enumerate(t2):
            w = np.outer(phi(n * a - k1 - h, q, xi), phi(n * b - k2 - h, q, xi))
            out[i, l] = (w * C).sum() / w.sum()
    return out


def phi0(q, xi):
    """phi_{q,xi}(0) = sinh(2 xi) / (q + 1/q + 2 cosh(2 xi))."""
    return np.sinh(2 * xi) / (q + 1.0 / q + 2 * np.cosh(2 * xi))


def effective_own_weight(n, q, xi, m=20, centred=False):
    """Weight of the own pixel at a pixel centre (diagnostic, see notes)."""
    t = np.array([m / 2 + 0.5])
    G = _pixel_weights(t, m, n, q, xi, centred=centred)[0]
    return G[m // 2] / G.sum()


# ---------------------------------------------------------------------------
# 4. Classical interpolation (Section 7.3), border replication
# ---------------------------------------------------------------------------

def k_linear(t):
    return np.maximum(1.0 - np.abs(t), 0.0)


def k_cubic(t, a=-0.5):
    t = np.abs(t)
    out = np.zeros_like(t)
    m1 = t <= 1
    m2 = (t > 1) & (t < 2)
    out[m1] = (a + 2) * t[m1] ** 3 - (a + 3) * t[m1] ** 2 + 1
    out[m2] = a * t[m2] ** 3 - 5 * a * t[m2] ** 2 + 8 * a * t[m2] - 4 * a
    return out


def k_lanczos3(t):
    t = np.asarray(t, float)
    return np.where(np.abs(t) < 3, np.sinc(t) * np.sinc(t / 3.0), 0.0)


_SUPPORT = {"bilinear": (k_linear, 1), "bicubic": (k_cubic, 2), "lanczos3": (k_lanczos3, 3)}


def _interp_matrix(t, m, kernel, supp):
    """Row i: weights on input pixels (0-based) for output node t_i.
    Input pixel j (1-based) has centre j - 1/2; out-of-range pixels are
    replaced by the nearest border pixel."""
    t = np.asarray(t, float)
    Wm = np.zeros((len(t), m))
    x = t + 0.5                                  # pixel centres at integers j
    base = np.floor(x).astype(int)
    for off in range(-supp, supp + 2):
        j = base + off                           # 1-based index
        w = kernel(x - j)
        jj = np.clip(j, 1, m) - 1
        np.add.at(Wm, (np.arange(len(t)), jj), w)
    return Wm / Wm.sum(1, keepdims=True)


def interp_classical(A, t1, t2, method):
    A = np.asarray(A, float)
    if method == "nearest":
        i1 = np.clip(np.ceil(t1), 1, A.shape[0]).astype(int) - 1   # ties -> smaller index
        i2 = np.clip(np.ceil(t2), 1, A.shape[1]).astype(int) - 1
        return A[np.ix_(i1, i2)]
    kernel, supp = _SUPPORT[method]
    W1 = _interp_matrix(t1, A.shape[0], kernel, supp)
    W2 = _interp_matrix(t2, A.shape[1], kernel, supp)
    return W1 @ A @ W2.T


# ---------------------------------------------------------------------------
# 5. Metrics (Section 7.4)
# ---------------------------------------------------------------------------

def mse(B, Bh):
    return float(np.mean((B - Bh) ** 2))


def psnr(B, Bh):
    L = float(B.max() - B.min())
    e = mse(B, Bh)
    return np.inf if e == 0 else 10.0 * np.log10(L * L / e)


def _gauss_window(size=11, sigma=1.5):
    r = np.arange(size) - size // 2
    g = np.exp(-r ** 2 / (2 * sigma ** 2))
    return g / g.sum()


def ssim(B, Bh, size=11, sigma=1.5):
    """Mean SSIM over pixels whose 11x11 window lies inside the patch;
    weighted biased moments, C1=(0.01L)^2, C2=(0.03L)^2, L = range of B."""
    B = np.asarray(B, float)
    Bh = np.asarray(Bh, float)
    L = float(B.max() - B.min())
    C1, C2 = (0.01 * L) ** 2, (0.03 * L) ** 2
    g = _gauss_window(size, sigma)
    h = size // 2

    def filt(X):
        Y = correlate1d(correlate1d(X, g, axis=0, mode="reflect"), g, axis=1, mode="reflect")
        return Y[h:-h, h:-h]

    mx, my = filt(B), filt(Bh)
    sxx = filt(B * B) - mx * mx
    syy = filt(Bh * Bh) - my * my
    sxy = filt(B * Bh) - mx * my
    S = ((2 * mx * my + C1) * (2 * sxy + C2)) / ((mx ** 2 + my ** 2 + C1) * (sxx + syy + C2))
    return float(S.mean())


# ---------------------------------------------------------------------------
# 6. Matrix forms used by the experiments (all methods are separable:
#    output = W1 @ A @ W2.T, W depends only on the nodes and the parameters)
# ---------------------------------------------------------------------------

def K_matrix(t, m, n, q, xi, R=None, centred=False):
    """Row-normalized matrix of K_n^s (or K_n^c if centred) in one coordinate
    (Remark 6). Since the denominator factorizes (r_i s_l), K = W1 A W2^T exactly."""
    G = _pixel_weights(t, m, n, q, xi, R, centred)
    return G / G.sum(1, keepdims=True)


def interp_matrix(t, m, method):
    if method == "nearest":
        Wm = np.zeros((len(t), m))
        Wm[np.arange(len(t)), np.clip(np.ceil(t), 1, m).astype(int) - 1] = 1.0
        return Wm
    kernel, supp = _SUPPORT[method]
    return _interp_matrix(t, m, kernel, supp)


def M3(v):
    v = np.abs(np.asarray(v, float))
    return np.where(v <= 0.5, 0.75 - v ** 2, np.where(v < 1.5, 0.5 * (1.5 - v) ** 2, 0.0))


def sk_matrix(t, m, w):
    """Sampling Kantorovich operator S_w with chi = M3 x M3 (Section 7.3).
    w integer: cell [k/w,(k+1)/w] lies in pixel floor(k/w); cells outside Q_A
    take the nearest border pixel (projection onto Q_A)."""
    t = np.asarray(t, float)
    Wm = np.zeros((len(t), m))
    kc = np.floor(w * t).astype(int)
    for off in range(-2, 3):
        k = kc + off
        wt = M3(w * t - k)
        j = np.clip(np.floor(k / w).astype(int), 0, m - 1)
        np.add.at(Wm, (np.arange(len(t)), j), wt)
    return Wm


def apply_sep(W1, A, W2):
    """W1 @ A @ W2.T for one image (m1, m2) or a stack (P, m1, m2)."""
    A = np.asarray(A, float)
    if A.ndim == 2:
        return W1 @ A @ W2.T
    return np.einsum("im,pmn,ln->pil", W1, A, W2, optimize=True)


def ssim_batch(B, Bh, size=11, sigma=1.5):
    """ssim() for stacks (P, M, N); L, C1, C2 per patch from B. Returns (P,)."""
    B = np.asarray(B, float)
    Bh = np.asarray(Bh, float)
    L = B.max(axis=(1, 2)) - B.min(axis=(1, 2))
    C1 = ((0.01 * L) ** 2)[:, None, None]
    C2 = ((0.03 * L) ** 2)[:, None, None]
    g = _gauss_window(size, sigma)
    h = size // 2

    def filt(X):
        Y = correlate1d(correlate1d(X, g, axis=1, mode="reflect"), g, axis=2, mode="reflect")
        return Y[:, h:-h, h:-h]

    mx, my = filt(B), filt(Bh)
    sxx = filt(B * B) - mx * mx
    syy = filt(Bh * Bh) - my * my
    sxy = filt(B * Bh) - mx * my
    S = ((2 * mx * my + C1) * (2 * sxy + C2)) / ((mx ** 2 + my ** 2 + C1) * (sxx + syy + C2))
    return S.mean(axis=(1, 2))


def psnr_batch(B, Bh):
    L = B.max(axis=(1, 2)) - B.min(axis=(1, 2))
    e = np.mean((B - Bh) ** 2, axis=(1, 2))
    with np.errstate(divide="ignore"):
        return 10 * np.log10(L ** 2 / e)


def enl_region(Blin, size=15, margin=5):
    """Homogeneous block of one reference patch (linear intensity): the size x size
    block, at least `margin` pixels from the border, with the smallest coefficient
    of variation. Uses only the reference, never a method output."""
    from numpy.lib.stride_tricks import sliding_window_view
    X = Blin[margin:-margin, margin:-margin]
    win = sliding_window_view(X, (size, size))
    cv = win.std(axis=(2, 3)) / win.mean(axis=(2, 3))
    i, j = np.unravel_index(np.argmin(cv), cv.shape)
    return (slice(margin + i, margin + i + size), slice(margin + j, margin + j + size))


def enl(Ilin):
    return float(Ilin.mean() ** 2 / Ilin.var())
