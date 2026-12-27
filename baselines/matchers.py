"""Ways to match a frequency track to a day of reference frequency. Higher score is better for all."""
import ctypes
import os
import subprocess
import zlib

import numpy as np
import scipy.fft as sf
from numpy.ctypeslib import ndpointer

FB = 4


def reference_track(phase, w):
    """Reference frequency (deviation from 50 Hz) once per second: least-squares phase slope over the same window."""
    n = int(w * FB)
    t = np.arange(n) - (n - 1) / 2
    return np.convolve(phase, (t / (t @ t) * FB / 2 / np.pi)[::-1], 'valid')[::FB]


_DYN = None


def _library():
    global _DYN
    if _DYN is None:
        here = os.path.dirname(os.path.abspath(__file__))
        so = os.path.join(here, "_dynamic_%08x.so" % zlib.crc32(open(os.path.join(here, "dynamic.c"), "rb").read()))
        if not os.path.exists(so):
            tmp = f"{so}.{os.getpid()}"
            subprocess.run([os.environ.get("CC", "gcc"), "-O3", "-march=native", "-shared", "-fPIC", os.path.join(here, "dynamic.c"), "-o", tmp], check=True)
            os.replace(tmp, so)
        f, d, u = (ndpointer(t, flags="C") for t in (np.float32, np.float64, np.uint8))
        _DYN = ctypes.CDLL(so)
        _DYN.dynamic_match.argtypes, _DYN.dynamic_match.restype = [f, ctypes.c_int, f, ctypes.c_long, ctypes.c_float, f], None
        _DYN.bitwise_match.argtypes, _DYN.bitwise_match.restype = [d, u, ctypes.c_int, d, ctypes.c_long, ctypes.c_double, d, d], None
    return _DYN


def _dynamic(q, r, cut=0.01):
    out = np.empty(len(r) - len(q) + 1, np.float32)
    _library().dynamic_match(np.ascontiguousarray(q, np.float32), len(q), np.ascontiguousarray(r, np.float32), len(r), cut, out)
    return out


RULES = ('MSE', 'offset-free MSE', 'CC', 'masked 2025', 'dynamic 2014', 'bitwise 2017')
NEAR = 0.005        # Hz, threshold of the bitwise similarity as published


def bitwise(track, ref, valid=None, other=None):
    """Bitwise similarity (Zheng et al. 2017): share of samples that lie within 5 mHz of the reference. Many times of a day reach the
    same share for a short clip; the mean distance decides between them."""
    def count(q, r, use):
        share, distance = np.empty(len(r) - len(q) + 1), np.empty(len(r) - len(q) + 1)
        _library().bitwise_match(np.ascontiguousarray(q, float), np.ascontiguousarray(use, np.uint8), len(q), np.ascontiguousarray(r, float), len(share), NEAR, share, distance)
        return share - 1e-3 * distance

    q = np.asarray(track, float)
    if getattr(track, 'sizes', None):                   # extended STFT: outer windows against reference windows of their own size
        k = len(track.sizes)
        mid, w = q[k: len(q) - k], track.sizes[-1] + 2
        total, long = count(mid, ref, np.ones(len(mid))), len(mid) - 1 + w
        L = len(total)
        for i, v in enumerate(track.sizes):
            o = other(v)
            for a, x in ((o[:L], q[i]), (o[long - v: long - v + L], q[-1 - i])):
                d = np.abs(a - x)
                total = total + (d < NEAR) - 1e-3 * np.minimum(d, .1)
        return total / len(q)
    use = np.ones(len(q)) if valid is None else np.asarray(valid).astype(bool)
    if use.sum() < 3:
        return None
    y, lead = count(q, ref, use) / use.sum(), getattr(track, 'lead', 0)
    return np.r_[np.full(lead, -1e30), y] if lead else y


_FFT = {}


def _corr(q, r, L):
    n = sf.next_fast_len(len(r) + 128, real=True)
    if id(r) not in _FFT or _FFT[id(r)][0] is not r:
        if len(_FFT) > 60:
            _FFT.clear()
        _FFT[id(r)] = (r, sf.rfft(r, n), r * r)
        _FFT[id(r)] += (sf.rfft(_FFT[id(r)][2], n),)
    _, R, _, R2 = _FFT[id(r)]
    Q = [np.conj(sf.rfft(v, n)) for v in q]
    return [sf.irfft(X * Q[i], n)[:L] for i, X in ((0, R), (0, R2), (1, R))]


def _weighted(q, r, w):
    L, W = len(r) - len(q) + 1, w.sum()
    r1, r2, xr = (v / W for v in _corr((w, w * q), r, L))
    q1, q2 = (w * q).sum() / W, (w * q * q).sum() / W
    vq, vr = max(q2 - q1 * q1, 1e-12), np.maximum(r2 - r1 * r1, 1e-12)
    cv = xr - r1 * q1
    return {'MSE': -(r2 - 2 * xr + q2), 'offset-free MSE': -(vr + vq - 2 * cv), 'CC': cv / np.sqrt(vq * vr)}


def _scores(r1, r2, xr, q):
    q1, vq, vr = q.mean(), max(q.var(), 1e-12), np.maximum(r2 - r1 * r1, 1e-12)
    cv = xr - r1 * q1
    return {'MSE': -(r2 - 2 * xr + (q * q).mean()), 'offset-free MSE': -(vr + vq - 2 * cv), 'CC': cv / np.sqrt(vq * vr)}


def _shrinking(track, ref, other):
    """Extended STFT with the reference cut in the same way: outer windows are compared with reference windows of their own size,
    placed at the same end of each candidate clip."""
    q, k = np.asarray(track), len(track.sizes)
    mid = q[k: len(q) - k]
    w = track.sizes[-1] + 2
    L, long = len(ref) - len(mid) + 1, len(mid) - 1 + w                # `long`: clip length in seconds
    r1, r2, xr = _corr((np.ones(len(mid)), mid), ref, L)
    for i, v in enumerate(track.sizes):
        o = other(v)
        for a, x in ((o[:L], q[i]), (o[long - v: long - v + L], q[-1 - i])):
            r1, r2, xr = r1 + a, r2 + a * a, xr + a * x
    return _scores(r1 / len(q), r2 / len(q), xr / len(q), q)


def _both_masked(track, valid, ref):
    """Normalised correlation over samples that are useful in the clip and in the reference (Vatansever 2022, Algorithm 2)."""
    from baselines.estimators import useful
    m = useful(ref, valid.reach)
    if m.all():
        return _weighted(track, ref, np.asarray(valid).astype(float))
    L, w = len(ref) - len(track) + 1, np.asarray(valid).astype(float)
    n = sf.next_fast_len(len(ref) + 128, real=True)
    R = [sf.rfft(v, n) for v in (m.astype(float), m * ref, m * ref * ref)]
    Q = [np.conj(sf.rfft(v, n)) for v in (w, w * track, w * track * track)]
    c = lambda a, b: sf.irfft(Q[a] * R[b], n)[:L]
    N = np.maximum(c(0, 0), 1e-9)
    ok = N > 2.5
    q1, q2, r1, r2, xr = c(1, 0) / N, c(2, 0) / N, c(0, 1) / N, c(0, 2) / N, c(1, 1) / N
    vq, vr, cv = np.maximum(q2 - q1 * q1, 1e-12), np.maximum(r2 - r1 * r1, 1e-12), xr - q1 * r1
    return {k: np.where(ok, v, -1e30) for k, v in {'MSE': -(r2 - 2 * xr + q2), 'offset-free MSE': -(vr + vq - 2 * cv), 'CC': cv / np.sqrt(vq * vr)}.items()}


def match(track, conf, ref, valid=None, clocks=None, want=None, other=None):
    """All matching rules for one track. `valid` marks samples the estimator itself kept (AWHR, ANCC, reliable samples).
    `other(w)` gives the same reference with a window of w seconds."""
    if want is None or 'bitwise 2017' in want:
        rest = None if want is None else [m for m in want if m != 'bitwise 2017']
        y = bitwise(track, ref, valid, other)
        if rest == []:
            return None if y is None else {'bitwise 2017': y}
        o = _match(track, conf, ref, valid, clocks, rest, other)
        return o if o is None or y is None else {**o, 'bitwise 2017': y}
    return _match(track, conf, ref, valid, clocks, want, other)


def _match(track, conf, ref, valid, clocks, want, other):
    if getattr(track, 'sizes', None):
        return _shrinking(track, ref, other)
    if getattr(valid, 'reach', None) is not None:
        return _both_masked(track, valid, ref)
    lead = getattr(track, 'lead', 0)
    if lead:                    # the track starts before the clip does: shift the answer to the clip's own start
        o = _match(np.asarray(track), conf, ref, valid, clocks, want, other)
        return {k: np.r_[np.full(lead, -1e30), v] for k, v in o.items()}
    if valid is not None:
        if valid.sum() < 3:
            return None
        return _weighted(track, ref, valid.astype(float))
    o = _weighted(track, ref, np.ones(len(track)))
    if want is None or 'masked 2025' in want:
        o['masked 2025'] = _weighted(track, ref, (conf >= np.quantile(conf, 0.4)).astype(float))['offset-free MSE']
    if want is None or 'dynamic 2014' in want:
        o['dynamic 2014'] = _dynamic(track, ref)
    if clocks is not None:      # control only: the published rule plus our knowledge of recorder clocks
        L = len(ref) - len(track) + 1
        c = np.r_[0, np.cumsum(ref)]
        off = (track.mean() - (c[len(track):] - c[:-len(track)])[:L] / len(track)) / 50 * 1e6
        ok = np.abs(off[:, None] - np.asarray(clocks)).min(1) <= 12
        o['offset-free MSE + clock rule'] = np.where(ok, o['offset-free MSE'], -1e30)
    return o
