"""AWHR (Zuo et al., IEEE TIFS 2025, doi 10.1109/TIFS.2025.3601405), written from the paper's equations (4)-(7), (11), (18)-(23).

Not stated in the paper and set by us: working rate 800 Hz; chirp segments of one STFT hop in eq. (18); parabolic peak interpolation.
Also here: ANCC-type matching (keep only samples that pass eq. (4)) and RFA-type enhancement with a fixed window.
"""
import numpy as np
import scipy.fft as sf
from functools import lru_cache

AF = 800                  # Hz
AM = range(2, 8)          # harmonics
T0, T1 = 0.057, 0.005     # thresholds given in the paper for the Central China grid
WIN = 16                  # s


def to_800(x, rate, normalise=True):
    n = int(len(x) // rate * rate)
    X = sf.rfft(x[:n] - np.mean(x[:n]))
    m = n * AF // rate
    X = X[: m // 2 + 1]
    f = np.arange(len(X)) * rate / n
    y = sf.irfft(X * ((f > 60) & (f < 390)), m) * m / n
    return (y / y.std() if normalise else y).astype(np.float32)


@lru_cache(maxsize=4096)
def kernel(tau, h, f0=50.0):
    """The phase of the kernel product in eqs. (7) and (11) is a weighted sum of samples, so the filter is exactly linear."""
    i = np.arange(1, tau + 1)
    th = np.pi * h * f0 * i / AF
    q = int(round(AF / (4 * f0 * h)))
    N = tau + q + 1
    w = np.zeros(N + 1)
    w[i] += th * np.sin(2 * th)
    w[i + q] += th * np.cos(2 * th)
    c = np.cumsum(w[::-1])[::-1]                                   # windows i that contain offset d: -i+1 <= d <= i
    d = np.arange(-N, N + 1)
    g = np.where(d > 0, c[np.minimum(np.abs(d), N)], np.where(1 - d <= N, c[np.minimum(1 - d, N)], 0))
    gain = np.abs(np.sum(g * np.exp(-2j * np.pi * h * f0 * d / AF)))
    return g[::-1] / gain, N


def enhance(x, tau, h):
    g, N = kernel(int(tau), h)
    n = sf.next_fast_len(len(x) + len(g))
    return sf.irfft(sf.rfft(x, n) * sf.rfft(g, n), n)[N: N + len(x)]


def spectrum(x, win=WIN, pad=8):
    """Log power of 1 s hop Hann frames, zero-padded 8 times."""
    n = win * AF
    F = np.stack([x[s: s + n] for s in range(0, len(x) - n + 1, AF)]) * np.hanning(n)
    return np.log(np.abs(sf.rfft(F, pad * n, axis=1)[:, : int(400 * win * pad)]) ** 2 + 1e-30)


def track(x, m, f0=50.0, win=WIN, half=0.1, pad=8, S=None):
    """Peak frequency of harmonic m, 1 s hop, parabolic interpolation."""
    S = spectrum(x, win, pad) if S is None else S
    lo, hi = int(np.ceil(m * (f0 - half) * win * pad - 1e-6)), int(np.floor(m * (f0 + half) * win * pad + 1e-6))
    P = S[:, lo: hi + 1]
    j = P.argmax(1).clip(1, P.shape[1] - 2)
    r = np.arange(len(P))
    a, b, c = P[r, j - 1], P[r, j], P[r, j + 1]
    k = a - 2 * b + c
    d = np.where(np.abs(k) > 1e-12, 0.5 * (a - c) / np.where(k == 0, 1, k), 0).clip(-0.5, 0.5)
    return (lo + j + d) / (win * pad)


def noisy(f, m, f0=50.0):
    return (np.abs(f - m * f0) > m * T0) | (np.abs(np.diff(f, prepend=f[:1])) > m * T1)      # eq. (4)


def regions(b):
    e = np.flatnonzero(np.diff(np.r_[0, b.astype(int), 0]))
    return list(zip(e[::2], e[1::2] - 1))


def awhr(x, f0=50.0, win=WIN):
    """Returns deviation from f0 per second, validity of each value, and the per-harmonic tracks and noise flags."""
    x = np.asarray(x, float)
    S = spectrum(x, win)
    F = {m: track(x, m, f0, win, S=S) for m in AM}
    Q = {m: noisy(F[m], m, f0) for m in AM}
    h = min(AM, key=lambda m: Q[m].mean())                                                     # eqs. (5), (6)
    y, L = x.copy(), len(F[h])
    for a, b in regions(Q[h]):                                                                 # step 2
        f = F[h][max(a - 1, 0): b + 1]
        if len(f) < 2:
            f = F[h][a: b + 2]
        rate = np.maximum(np.abs(np.diff(f)), 1e-6)
        eps = np.abs(f[1:] - h * f0)
        tau = np.mean(2 * AF * np.sqrt(eps / (np.pi * rate))) if len(rate) else 2 * AF         # eqs. (18), (19)
        tau = int(np.clip(tau, AF // (4 * 50 * h) + 2, len(x) // 2))
        s = 0 if a == 0 else int((a + win / 2 - 0.5) * AF)
        e = len(x) if b == L - 1 else int((b + win / 2 + 0.5) * AF)
        y[s:e] = enhance(x, tau, h)[s:e]
    fh = track(y, h, f0, win)
    bad = noisy(fh, h, f0)
    out = np.where(bad, 0, fh / h)
    for c, d in regions(bad):                                                                  # step 3, eqs. (21)-(23)
        best = (0, None)
        for m in AM:
            if m != h:
                for o, e in regions(~Q[m][c: d + 1]):
                    if e - o + 1 > best[0]:
                        best = (e - o + 1, (m, c + o, c + e))
        if best[1]:
            m, o, e = best[1]
            out[o: e + 1] = F[m][o: e + 1] / m
    ok = out > 0
    return np.where(ok, out - f0, 0), ok, F, Q


def ancc(F, Q, h=2, f0=50.0):
    return F[h] / h - f0, ~Q[h]


def rfa(x, tau, h=2, f0=50.0, win=WIN):
    return track(enhance(np.asarray(x, float), tau, h), h, f0, win) / h - f0
