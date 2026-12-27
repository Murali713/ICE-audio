"""Published hum-frequency estimators, all given the same clip, the same frames (1 s hop) and the same +-0.1 Hz search band.

Each returns the frequency deviation from 50 Hz, one value per second, and a per-second confidence. Every method below was
written from the equations and algorithm listings of the full paper. Where a paper gives several forms of its method, or a
setting that matters, each form is a separate entry (name in brackets) and the development days choose among them.

A real narrow-band signal sampled at a multiple of its centre frequency gives, sample by sample, projections of its complex
baseband. The robust losses of the papers are therefore computed on the baseband without changing them.
"""
import itertools

from functools import lru_cache

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.stats import chi2

from implied_clock.method import HUM

FB = 4
BH = np.arange(2, 8)                       # harmonics 2-7, as in the published multi-harmonic methods
GF = np.arange(-0.1, 0.1001, 0.001)        # deviation grid at 50 Hz


def frames(z, w):
    n = int(w * FB)
    return np.stack([z[:, s:s + n] for s in range(0, z.shape[1] - n + 1, FB)], 1)


def spectra(F, harmonics):
    t = np.arange(F.shape[2]) / FB
    return np.stack([np.abs(F[a] @ np.exp(-2j * np.pi * h * np.outer(t, GF))) ** 2 for a, h in enumerate(harmonics)])


def snr_weights(P):
    s = np.abs(GF) <= 0.0201
    w = P[:, :, s].sum(2) / np.maximum(P[:, :, ~s].sum(2), 1e-30)
    return w / np.linalg.norm(w, axis=0, keepdims=True)


def refine(S, j):
    """Parabolic interpolation around grid maxima j."""
    r, q = np.arange(len(S)), j.clip(1, S.shape[1] - 2)
    a, b, c = S[r, q - 1], S[r, q], S[r, q + 1]
    k = a - 2 * b + c
    d = np.where(k < 0, 0.5 * (a - c) / np.where(k < 0, k, 1), 0).clip(-.5, .5)
    return np.where(q == j, GF[q] + d * 0.001, GF[j])


def peak(S):
    return refine(S, S.argmax(1)), S.max(1) / S.mean(1)


def clique(P):
    """Harmonics whose frequency tracks agree with one another (Hua 2021, without its closed-source filter)."""
    f = GF[P.argmax(2)]
    K = len(f)
    cc = np.nan_to_num(np.corrcoef(f))
    for th in (0.8, 0.6, 0.4, 0.2):
        best = None
        for r in range(K, 1, -1):
            for c in itertools.combinations(range(K), r):
                q = cc[np.ix_(c, c)][np.triu_indices(r, 1)]
                if q.min() >= th and (best is None or q.sum() > best[0]):
                    best = (q.sum(), c)
        if best:
            return list(best[1])
    return [0]


def viterbi(S, lam=0.15, J=15):
    S = np.log(S / S.mean(1, keepdims=True) + 1e-9)
    N = S.shape[1]
    d = np.arange(-J, J + 1)
    D, back = S[0].copy(), []
    for q in range(1, len(S)):
        pad = np.pad(D, J, constant_values=-1e18)
        M = np.stack([pad[J + x:J + x + N] for x in d]) - lam * np.abs(d)[:, None]
        a = M.argmax(0)
        back.append(np.arange(N) + d[a])
        D = S[q] + M.max(0)
    p = [int(D.argmax())]
    for x in back[::-1]:
        p.append(int(x[p[-1]]))
    return GF[np.array(p[::-1])]


@lru_cache(maxsize=512)
def _response(tau, h, n):
    """Response of the published filter around harmonic h (see awhr.kernel), at the n FFT frequencies of a baseband clip."""
    from baselines.awhr import AF, kernel
    g, N = kernel(tau, h)
    return np.exp(-2j * np.pi * np.outer(50 * h + np.fft.fftfreq(n, 1 / FB), np.arange(-N, N + 1)) / AF) @ g


def enhanced(z, tau, harmonics=BH, rounds=2):
    """Harmonic robust filtering (HRFA) with a fixed window of tau samples at 800 Hz, two rounds as published."""
    n = 2 * z.shape[1]
    return np.stack([np.fft.ifft(np.fft.fft(x, n) * _response(tau, int(h), n) ** rounds)[: z.shape[1]] for x, h in zip(z, harmonics)])


def narrow(z, half, edge):
    """Band-pass of +-half Hz with cosine edges."""
    n = 2 * z.shape[-1]
    f = np.abs(np.fft.fftfreq(n, 1 / FB))
    g = 0.5 + 0.5 * np.cos(np.pi * ((f - half) / edge).clip(0, 1))
    return np.fft.ifft(np.fft.fft(z, n) * g)[: z.shape[-1]]


def lad(F, harmonics, f, w=None, rounds=2, inner=8):
    """Alternating LAD fit (Korgialas 2024, Algorithm 1): amplitudes by reweighted least squares at a fixed frequency, then a grid
    search of the summed absolute error over frequency at fixed amplitudes. F: harmonics x frames x samples; f: starting track."""
    t = np.arange(F.shape[2]) / FB
    w = np.ones(F.shape[:2]) if w is None else w
    for _ in range(rounds):
        cost = 0
        for X, h, v in zip(F, harmonics, w):
            e = np.exp(2j * np.pi * h * f[:, None] * t)
            Y, W = X * np.conj(e), np.ones(X.shape)
            for _ in range(inner):
                a = (W * Y).sum(1, keepdims=True) / W.sum(1, keepdims=True)
                r = np.abs(Y - a)
                W = 1 / np.maximum(r, 1e-3 * np.median(r, 1, keepdims=True) + 1e-12)
            E = np.exp(2j * np.pi * h * np.outer(GF, t))
            cost = cost + v[:, None] * np.stack([np.abs(x - q * E).sum(1) for x, q in zip(X, a)])
        f = refine(-cost, cost.argmin(1))
    return f


CH = 1.345
MU = 0.5 * CH ** 2 * (1 - chi2.cdf(CH ** 2, 1)) + 0.5 * chi2.cdf(CH ** 2, 3)


def huber(X, h=2, rounds=6, inner=8):
    """Huber regression with a joint scale (Korgialas 2023, eqs. 4-11), used here as an estimator. At 400 samples/s and 100 Hz the
    samples are the in-phase and quadrature parts of the baseband in turn, so the loss is taken over both parts."""
    t = np.arange(X.shape[1]) / FB
    f = peak(np.abs(X @ np.exp(-2j * np.pi * h * np.outer(t, GF))) ** 2)[0]
    E = np.exp(2j * np.pi * h * np.outer(GF, t))
    rho = lambda k: np.where(np.abs(k) <= CH, 0.5 * k * k, CH * np.abs(k) - 0.5 * CH ** 2)
    I, Q = X.real, X.imag
    S = np.sqrt((np.abs(X) ** 2).mean(1, keepdims=True) / 2) + 1e-20
    for _ in range(rounds):
        a = 2 * np.pi * h * f[:, None] * t
        c, s, u, v = np.cos(a), np.sin(a), np.ones(X.shape), np.ones(X.shape)
        for _ in range(inner):
            A, B, D = (u * c * c + v * s * s).sum(1), (u * s * s + v * c * c).sum(1), ((v - u) * c * s).sum(1)
            p, q = (u * I * c + v * Q * s).sum(1), (v * Q * c - u * I * s).sum(1)
            z = A * B - D * D
            x, y = ((B * p - D * q) / z)[:, None], ((A * q - D * p) / z)[:, None]
            ri, rq = I - x * c + y * s, Q - x * s - y * c
            S = S * np.sqrt((np.minimum(np.abs(ri) / S, CH) ** 2 + np.minimum(np.abs(rq) / S, CH) ** 2).mean(1, keepdims=True) / 2 / (2 * MU)) + 1e-20
            u, v = (np.minimum(1, CH * S / np.maximum(np.abs(r), 1e-30)) for r in (ri, rq))
        J = np.stack([(rho((k.real - (d * E).real) / g) + rho((k.imag - (d * E).imag) / g)).sum(1) for k, d, g in zip(X, (x + 1j * y), S)])
        g = refine(-J, J.argmin(1))
        done = np.abs(g - f).max() < 1e-5
        f = g
        if done:
            break
    return f


def relax(F, harmonics, tones=10, rounds=3):
    """RELAX (Korgialas 2024, Algorithm 1): ten superimposed sources, each with its own harmonics, re-estimated in turn after the
    others are subtracted. The strongest source inside the search band is the hum. Subtraction is done on the correlations."""
    H, N, n = F.shape
    G = np.arange(-0.25, 0.25001, 0.001)
    t = np.arange(n) / FB
    C = np.stack([F[k] @ np.exp(-2j * np.pi * h * np.outer(t, G)) / n for k, h in enumerate(harmonics)])        # H x N x G
    d = np.arange(-(len(G) - 1), len(G)) * 0.001
    K = np.stack([np.exp(2j * np.pi * h * np.outer(d, t)).mean(1) for h in harmonics])                          # leak of a tone at distance d
    r, L = np.arange(N), len(G) - 1
    at, amp = np.zeros((tones, N), int), np.zeros((tones, H, N), complex)
    where = L + np.arange(len(G))
    leak = lambda i: amp[i][:, :, None] * np.conj(K[:, where[None] - at[i][:, None]])
    for used in range(1, tones + 1):
        for _ in range(rounds if used > 1 else 1):
            before = at[:used].copy()
            for i in [used - 1, *range(used - 1)]:
                R = C + leak(i)
                at[i] = (np.abs(R) ** 2).sum(0).argmax(1)
                amp[i] = R[:, r, at[i]]
                C = R - leak(i)
            if (before == at[:used]).all():
                break
    P = np.where(np.abs(G[at]) <= 0.1001, (np.abs(amp) ** 2).sum(1), 0)
    b = P.argmax(0)
    S = (np.abs(C + leak_of(amp, at, K, where, b)) ** 2).sum(0)
    q = at[b, r].clip(1, len(G) - 2)
    a, m, c = S[r, q - 1], S[r, q], S[r, q + 1]
    k = a - 2 * m + c
    return np.where(P.max(0) > 0, G[at[b, r]] + np.where(k < 0, .5 * (a - c) / np.where(k < 0, k, 1), 0).clip(-.5, .5) * 0.001, 0)


def leak_of(amp, at, K, where, b):
    r = np.arange(len(b))
    return amp[b, :, r].T[:, :, None] * np.conj(K[:, where[None] - at[b, r][:, None]])


def hilbert(z, w, h=2):
    """Instantaneous frequency of the analytic signal (Wyton 2026, section IV-D), averaged over the window."""
    n = int(w * FB)
    d = z * np.conj(np.r_[z[:1], z[:-1]])
    return np.angle(np.convolve(d, np.ones(n) / n, 'valid')[::FB]) * FB / 2 / np.pi / h


class Track(np.ndarray):
    """A frequency track whose first frame starts `lead` seconds before the clip, or whose outer frames are shorter (`sizes`)."""
    lead, sizes = 0, None


def smooth_harmonic(P, seg=10):
    """In every 10 s segment keep the harmonic whose track has the smallest sum of absolute first differences (Xu 2023)."""
    f, c = GF[P.argmax(2)], P.max(2) / P.mean(2)
    out, conf = f[0].copy(), c[0].copy()
    for a in range(0, f.shape[1], seg):
        q = f[:, a: a + seg]
        k = np.abs(np.diff(q, axis=1)).sum(1).argmin() if q.shape[1] > 1 else 0
        out[a: a + seg], conf[a: a + seg] = q[k], c[k, a: a + seg]
    return out, conf


class Mask(np.ndarray):
    """Useful samples of a track; `reach` tells the matcher to mask the reference by the same rule."""
    reach = None


LIMITS = [0.1, 0.0075]       # T1 and T2 of the paper for the Wuhan grid; second_grid.py raises them for grids that move more


def useful(f, reach):
    """Vatansever 2022, Algorithm 1: samples within T1 of nominal and with a step below T2; the final mask also drops `reach`
    samples (half the window) on both sides of every rejected one."""
    t1, t2 = LIMITS
    m = (np.abs(f) < t1 + 1e-9) & (np.abs(np.diff(f, prepend=f[:1])) < t2)
    if reach:
        m = np.convolve(~m, np.ones(2 * reach + 1), "same")[: len(m)] < .5 if len(m) > 2 * reach else np.convolve(~m, np.ones(2 * reach + 1))[reach: reach + len(m)] < .5
    return m


def reliable(P, w, final):
    f, c = peak(P)
    m = useful(f, w // 2 if final else 0)
    if m.sum() < 3:                                    # nothing useful is left: the early mask, then all samples
        m = useful(f, 0)
        m = m if m.sum() >= 3 else np.ones(len(f), bool)
    m = m.view(Mask)
    m.reach = w // 2 if final else 0
    return f, c, m


def extended(z, w, least, both, h=2):
    """Yalinkilic 2024, Algorithm 1: extra windows at both ends, each 2 s shorter than the next and touching the end of the clip.
    both: the reference is cut in the same way (Algorithm 2); otherwise it keeps its usual windows (their Tables 4-6)."""
    f, c = peak(spectra(frames(z[None], w), [h])[0])
    sizes = list(range(w - 2, least - 1, -2))[::-1]
    ends = [[peak(spectra(q[None, None], [h])[0]) for q in (z[: v * FB], z[-v * FB:])] for v in sizes]
    a, b = [e[0] for e in ends], [e[1] for e in ends][::-1]
    f = np.r_[[x[0][0] for x in a], f, [x[0][0] for x in b]].view(Track)
    c = np.r_[[x[1][0] for x in a], c, [x[1][0] for x in b]]
    if both:
        f.sizes = sizes
    else:
        f.lead = len(sizes)
    return f, c


def _spline(x, bad):
    good = np.flatnonzero(~bad)
    return x if len(good) < 4 or not bad.any() else np.where(bad, CubicSpline(good, x[good])(np.arange(len(x)).clip(good[0], good[-1])), x)


def _box(x):
    """Quadratic box plot (Huang 2025, eqs. 24-27): the wider of the 1.5 IQR limits and the first gap larger than the IQR."""
    s = np.sort(x)
    q1, q3 = np.quantile(s, (.25, .75))
    r, l, u = q3 - q1, int(len(s) * .25), int(np.ceil(len(s) * .75))
    a, b = np.flatnonzero(np.abs(np.diff(s[: l + 1])) > r), np.flatnonzero(np.abs(np.diff(s[u:])) > r)
    lo = min(q1 - 1.5 * r, s[a.max() + 1] if len(a) else np.inf)
    hi = max(q3 + 1.5 * r, s[u + b.min()] if len(b) else -np.inf)
    return (x < lo) | (x > hi)


def _wavelet(x, modes=3):
    """Empirical wavelet filter: split the spectrum between its three largest peaks and drop the highest mode."""
    n, m = len(x), x.mean()
    S = np.fft.rfft(np.r_[x, x[::-1]] - m)
    A = np.abs(S)
    p = np.flatnonzero((A[1:-1] >= A[:-2]) & (A[1:-1] > A[2:])) + 1
    p = np.sort(p[np.argsort(A[p])[::-1][:modes]])
    if len(p) < modes:
        return x
    edge = (p[-1] + p[-2]) / 2
    v = ((np.arange(len(S)) / edge - 0.8) / 0.4).clip(0, 1)
    return np.fft.irfft(S * np.cos(np.pi / 2 * v ** 4 * (35 - 84 * v + 70 * v ** 2 - 20 * v ** 3)), 2 * n)[:n] + m


def matrix_pencil(X, h=2, order=None, wavelet=True):
    """Huang 2025: Hankel matrix with L = N/3, order at the largest drop of log singular values (eqs. 5-8), poles by eqs. 9-22; the
    strongest pole in the band is the hum. Then the box plot twice with cubic splines, and the empirical wavelet filter.
    Written for grid signals, the order rule finds no clear drop in noisy audio: `order` fixes it instead."""
    n = X.shape[1]
    L, f, amp = n // 3, np.zeros(len(X)), np.zeros(len(X))
    for i, x in enumerate(X):
        U, s, V = np.linalg.svd(np.lib.stride_tricks.sliding_window_view(x, L + 1), full_matrices=False)
        q = np.log10(s + 1e-30)
        M = order or int((q[:-1] - q[1:])[: L // 2].argmax()) + 1
        V = V[:M].T
        g = np.angle(np.linalg.eigvals(np.linalg.pinv(V[:-1]) @ V[1:])) * FB / 2 / np.pi
        a = np.abs(np.linalg.lstsq(np.exp(2j * np.pi * np.outer(np.arange(n) / FB, g)), x, rcond=None)[0])
        a = np.where(np.abs(g) <= 0.1 * h, a, 0)
        f[i], amp[i] = g[a.argmax()] / h, a.max()
    bad = amp <= 0
    if (~bad).sum() < 4:
        return np.where(bad, 0, f)
    f = np.interp(np.arange(len(f)), np.flatnonzero(~bad), f[~bad])
    for _ in range(2):
        f = _spline(f, _box(f))
    return _wavelet(f) if wavelet else f


def trust_region(X, half, h=2, rounds=20):
    """TR-ENF (Korgialas 2026). The amplitudes are eliminated in closed form (their eq. 20), which leaves the same minimiser; the
    frequency is then found by trust-region steps with exact derivatives, a box of +-half Hz and 18 starting points."""
    n = X.shape[1]
    t = (np.arange(n) - (n - 1) / 2) / FB
    e = np.exp(-2j * np.pi * np.outer(t, np.linspace(-half, half, 201) * h))
    top = np.linspace(-half, half, 201)[np.abs(X @ e).argmax(1)] * h
    f = np.concatenate([np.repeat(np.linspace(-half, half, 17)[None] * h, len(X), 0), top[:, None]], 1)           # frames x starts
    scale = (np.abs(X) ** 2).sum(1)[:, None] * n
    T1, T2 = -2j * np.pi * t, (-2j * np.pi * t) ** 2

    def value(f):
        Y = X[:, None] * np.exp(-2j * np.pi * f[:, :, None] * t)
        s, a, b = Y.sum(2), Y @ T1, Y @ T2
        return -np.abs(s) ** 2 / scale, -2 * np.real(np.conj(s) * a) / scale, -2 * (np.abs(a) ** 2 + np.real(np.conj(s) * b)) / scale

    J, g, B = value(f)
    R = np.full(f.shape, 0.25 * FB / n)
    for _ in range(rounds):
        p = np.where(B > 0, -g / np.where(B > 0, B, 1), -np.sign(g) * R).clip(-R, R)
        p = (f + p).clip(-half * h, half * h) - f
        want = -(g * p + 0.5 * B * p * p)
        J1, g1, B1 = value(f + p)
        gain = (J - J1) / np.maximum(want, 1e-30)
        ok = (gain >= 0.1) & (want > 0)
        R = np.where(gain >= 0.75, np.maximum(2 * np.abs(p), R), np.where(gain < 0.1, 0.25 * np.abs(p), R))
        f, J, g, B = f + np.where(ok, p, 0), np.where(ok, J1, J), np.where(ok, g1, g), np.where(ok, B1, B)
        if np.abs(np.where(ok, p, 0)).max() < 1e-6:
            break
    return f[np.arange(len(X)), J.argmin(1)] / h


NEW = ('Reliable samples 2022', 'Smooth harmonic 2023', 'Huber 2023', 'Extended STFT 2024', 'Matrix pencil 2025', 'Trust region 2026',
       'LAD 2024', 'RELAX 2024', 'Hilbert 2026')
CLASSIC = ('Single tone', 'MLE 2013', 'WMLE 2013', 'Harmonic selection 2021', 'Trace tracking 2021')
TAUS = (1600, 4000)          # samples at 800 Hz, windows of the harmonic robust filter


def published(Z, w, need=None):
    """Z: baseband of harmonics 1..30. `need`: names to compute (all when None)."""
    z = Z[BH - 1]
    F = frames(z, w)
    P = spectra(F, BH)
    conf2 = peak(P[0])[1]
    memo = {}

    def filtered(tau):
        """Frames and spectra after the harmonic filter, and the harmonics chosen by the clique rule (the P- scheme)."""
        if tau not in memo:
            G = F if tau is None else frames(enhanced(z, tau), w)
            Q = P if tau is None else spectra(G, BH)
            memo[tau] = G, Q, clique(Q)
        return memo[tau]

    def scheme(tau):
        G, Q, c = filtered(tau)
        return peak(Q[c].sum(0))

    def lad_scheme(tau):
        G, Q, c = filtered(tau)
        f, conf = peak(Q[c].sum(0))
        return lad(G[c], BH[c], f), conf

    def relax_scheme(tau):
        G, Q, c = filtered(tau)
        return relax(G[c], BH[c]), peak(Q[c].sum(0))[1]

    def snr():
        W = snr_weights(P)
        return peak((W[:, :, None] ** 2 * P).sum(0))

    def trace():
        Q = (P / np.median(P, 2, keepdims=True)).sum(0)
        return viterbi(Q), peak(Q)[1]

    o = {'Single tone': lambda: peak(P[0]), 'MLE 2013': lambda: peak(P.sum(0)), 'WMLE 2013': snr, 'Trace tracking 2021': trace,
         'Harmonic selection 2021 (no filter)': lambda: scheme(None), 'LAD 2024 (no filter)': lambda: lad_scheme(None),
         'LAD 2024 (second harmonic)': lambda: (lad(F[:1], BH[:1], peak(P[0])[0]), conf2),
         'RELAX 2024 (no filter)': lambda: relax_scheme(None), 'RELAX 2024 (second harmonic)': lambda: (relax(F[:1], BH[:1]), conf2),
         'Smooth harmonic 2023': lambda: smooth_harmonic(P), 'Matrix pencil 2025 (their order)': lambda: (matrix_pencil(F[0]), conf2), 'Matrix pencil 2025 (order 4)': lambda: (matrix_pencil(F[0], order=4), conf2),
         'Matrix pencil 2025 (their order, no wavelet)': lambda: (matrix_pencil(F[0], wavelet=False), conf2),
         'Matrix pencil 2025 (order 4, no wavelet)': lambda: (matrix_pencil(F[0], order=4, wavelet=False), conf2),
         'Reliable samples 2022 (early mask)': lambda: reliable(P[0], w, False), 'Reliable samples 2022 (final mask)': lambda: reliable(P[0], w, True),
         'Huber 2023 (their band)': lambda: (huber(frames(narrow(z[0], 0.1, 0.1)[None], w)[0]), conf2), 'Huber 2023 (wide band)': lambda: (huber(F[0]), conf2),
         'Trust region 2026 (their box)': lambda: (trust_region(F[0], 0.25), conf2), 'Trust region 2026 (0.1 Hz box)': lambda: (trust_region(F[0], 0.1), conf2),
         'Hilbert 2026 (wide band)': lambda: (hilbert(z[0], w)[:F.shape[1]], conf2),
         'Hilbert 2026 (narrow band)': lambda: (hilbert(narrow(z[0], 0.2, 0.1), w)[:F.shape[1]], conf2)}
    for tau in TAUS:
        o[f'Harmonic selection 2021 (filter {tau})'] = lambda tau=tau: scheme(tau)
        o[f'LAD 2024 (filter {tau})'] = lambda tau=tau: lad_scheme(tau)
        o[f'RELAX 2024 (filter {tau})'] = lambda tau=tau: relax_scheme(tau)
    for least in (w // 2, 3 * w // 4):
        for both in (True, False):
            o[f"Extended STFT 2024 ({'both' if both else 'clip only'}, {least} s)"] = lambda least=least, both=both: extended(z[0], w, least, both)
    if need == "names":
        return list(o)
    return {k: v() for k, v in o.items() if need is None or k in need}


NAMES = sorted({n for w in (8, 16, 32) for n in published(np.ones((30, 160), complex), w, "names")})


def strengthened(Z, w, harmonics=np.array(HUM)):
    """Not published: the same frequency-first idea given our wider set of harmonics, as a control."""
    P = spectra(frames(Z[harmonics - 1], w), harmonics)
    W = snr_weights(P)
    return {'Strengthened MLE': peak(P.sum(0)), 'Strengthened WMLE': peak((W[:, :, None] ** 2 * P).sum(0)),
            'Strengthened normalised': peak((P / np.median(P, 2, keepdims=True)).sum(0))}
