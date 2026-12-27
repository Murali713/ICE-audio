"""Our method: decide when a recording was made by whether its recorder would need a physically possible clock.

A recording is the grid's own waveform seen through the recorder's clock. At the true time the only unknowns are a
constant clock offset and one complex amplitude per harmonic. At a wrong time the clock would have to speed up and slow
down. For every candidate time we compute the Bayesian evidence that the clip holds that hour's grid waveform under a
steady clock, averaging over the unknown amplitudes and clock offset. No frequency is estimated and nothing is trained.

The method listens to tones (mains harmonics). As an option it also hears beats (loudness of broadband sound that follows the
mains). A beat must stand up against a rival explanation: that it keeps a clock of its own, such as the recorder's crystal, or that
there is no beat at all. Beats helped in one development home and not in the test homes, so they are off by default.
"""
import ctypes
import hashlib
import os
import subprocess
import tempfile
from dataclasses import dataclass

import numpy as np
import scipy.fft as sf
from numpy.ctypeslib import ndpointer
from scipy.special import logsumexp

from .signals import FB, HARMONICS, baseband, beats, read_wav

_LIB = None
HUM = tuple(sorted(set(range(2, 31, 2)) | {3, 5, 7, 9, 11}))


def _library():
    global _LIB
    if _LIB is None:
        src = os.path.join(os.path.dirname(os.path.abspath(__file__)), "evidence.c")
        tag = hashlib.sha256(open(src, "rb").read()).hexdigest()[:12]
        folder = os.path.join(os.path.dirname(src), "_build")
        os.makedirs(folder, exist_ok=True)
        so = os.path.join(folder, f"evidence_{tag}.so")
        if not os.path.exists(so):
            fd, tmp = tempfile.mkstemp(suffix=".so", dir=folder)
            os.close(fd)
            subprocess.run([os.environ.get("CC", "gcc"), "-O3", "-march=native", "-ffast-math", "-shared", "-fPIC", src, "-o", tmp, "-lm"], check=True)
            os.replace(tmp, so)
        f = ndpointer(np.float32, flags="C")
        i, l, r = ctypes.c_int, ctypes.c_long, ctypes.c_float
        _LIB = ctypes.CDLL(so).evidence_search
        _LIB.argtypes = [f, f, f, f, i, l, i, i, i, i, f, f, f, f, f, i, r, f, f, f]
        _LIB.restype = i
    return _LIB


@dataclass
class Clip:
    """z: baseband of harmonics 1..30, shape (30, samples), FB samples per second. beats: baseband of the beats, one row each, and
    beat_h: the multiple of 50 Hz of every row (None: the method listens to tones only)."""
    z: np.ndarray
    beats: np.ndarray = None
    beat_h: np.ndarray = None

    @classmethod
    def from_wav(cls, path, hear_beats=False):
        rate, x = read_wav(path)
        x = x[: len(x) // rate * rate]
        return cls(baseband(x, rate, 50.0 * HARMONICS), *(beats(x, rate) if hear_beats else ()))


@dataclass
class Reference:
    """Unwrapped phase of the 50 Hz mains reference, FB samples per second. `ok` marks usable start times (whole seconds)."""
    phase: np.ndarray
    ok: np.ndarray = None

    @classmethod
    def from_wav(cls, path):
        rate, x = read_wav(path)
        return cls(np.unwrap(np.angle(baseband(x, rate, [50.0])[0].astype(complex))))


class ImpliedClock:
    """
    harmonics   mains harmonics used: all even ones to the 30th (they carry most hum in audio) and odd ones to the 11th
    block       seconds summed coherently before noise weighting
    pool        how far each block's noise level is drawn towards the clip's median level (0 = not, 1 = fully)
    spread      largest clock offset (ppm) left inside a block; wider ranges are searched piece by piece
    clocks      clock offsets (ppm) seen from recorders of this kind; None = unknown recorder, flat over +-span
    clock_sd    spread (ppm) allowed around each known offset
    own_clock   prior odds (nats) that a beat follows a clock of its own instead of the mains
    proof       nats a beat must reach before it counts
    """

    def __init__(self, harmonics=HUM, block=3.0, pool=0.5, spread=15.0, clocks=None, clock_sd=4.0, span=120.0, strengths=(-4.0, 1.5, 10), own_clock=-2.0, proof=3.0):
        self.h = np.asarray(harmonics)
        self.n = int(round(block * FB))
        self.pool, self.spread = pool, spread
        self.clocks = None if clocks is None else np.asarray(clocks, float)
        self.clock_sd, self.span = clock_sd, span
        self.rho = np.logspace(*strengths)          # prior: hum-to-noise ratio of a harmonic, uniform in log scale
        self.own_clock, self.proof = own_clock, proof
        self._cache = {}

    # ---- pieces ------------------------------------------------------------------------------------------------------
    def block_noise(self, z):
        """Noise per harmonic and block: energy left after removing the block's strongest narrow tone."""
        K, m = z.shape
        X = z.reshape(K, m // self.n, self.n)
        tone = (np.abs(sf.fft(X, 4 * self.n, axis=2)) ** 2 / self.n).max(2)
        energy = (np.abs(X) ** 2).sum(2)
        level = np.log(np.maximum(energy - tone, 1e-3 * energy + 1e-20) / (self.n - 1))
        return np.exp((1 - self.pool) * level + self.pool * np.median(level, axis=1, keepdims=True))

    def collected(self, noise):
        """Matched energy per block from hum as strong as that harmonic's own typical noise. Hum strength is always measured
        against the noise of the same clip and harmonic, so the volume of a recording does not matter."""
        return self.n * np.median(noise, axis=1, keepdims=True) / noise

    def clock_grid(self, seconds):
        """Clock offsets to average over and their log prior."""
        fine = 0.5 / (self.h.max() * 50 * seconds) * 1e6          # half a radian or so at the highest harmonic
        if self.clocks is None:
            step = min(5.0, max(fine, 1.0))
            g = np.arange(-self.span, self.span + step / 2, step)
            return g, np.full(len(g), -np.log(len(g)))
        step = min(2.5, max(fine, 1.0))
        g = np.arange(self.clocks.min() - 2.5 * self.clock_sd, self.clocks.max() + 2.5 * self.clock_sd + step, step)
        g = g[np.abs(g[:, None] - self.clocks).min(1) <= 2.5 * self.clock_sd]
        lp = logsumexp(-0.5 * ((g[:, None] - self.clocks) / self.clock_sd) ** 2, axis=1)
        return g, lp - logsumexp(lp)

    def rival(self, zs, w, tab, dx, tones):
        """What a channel is worth without the grid. Tones: nothing to beat. Beats: the larger of the proof level and the evidence of
        a constant frequency within +-1.5 Hz of the nominal beat, averaged over that range."""
        K, m = zs.shape
        r = np.full(K, -1e9)
        if tones < K:
            P = np.abs(sf.fft(zs[tones:] * np.repeat(w[tones:], self.n, 1), 4 * m, axis=1)) ** 2 / (w[tones:].sum(1, keepdims=True) * self.n)
            P = P[:, np.abs(np.fft.fftfreq(4 * m, 1 / FB)) < 1.5]
            ix = np.minimum(np.sqrt(P) / dx, tab.shape[1] - 1).astype(int)
            own = logsumexp(np.take_along_axis(tab[tones:], ix, 1), axis=1) - np.log(P.shape[1])
            r[tones:] = np.maximum(own + self.own_clock, self.proof)
        return r

    def channels(self, clip):
        """Rows of the clip used as witnesses and their multiples of 50 Hz."""
        if clip.beats is None or not len(clip.beats):
            return clip.z[self.h - 1], self.h
        m = min(clip.z.shape[1], clip.beats.shape[1])
        return np.concatenate([clip.z[self.h - 1][:, :m], clip.beats[:, :m]]), np.r_[self.h, clip.beat_h]

    def _phasors(self, ref, h):
        key = (id(ref), tuple(h))
        if key not in self._cache:
            self._cache.clear()
            L = len(ref.phase)
            a = np.zeros((len(h), (L // FB + 1) * FB), np.complex64)      # reordered so that whole-second steps are contiguous
            a[:, :L] = np.exp(-1j * np.outer(h, ref.phase))
            a = a.reshape(len(h), -1, FB).swapaxes(1, 2)
            self._cache[key] = (np.ascontiguousarray(a.real), np.ascontiguousarray(a.imag), ref)
        return self._cache[key]

    # ---- main calls --------------------------------------------------------------------------------------------------
    def evidence(self, clip, ref):
        """Log-evidence of every start time (1 s steps) against 'noise only', and the implied clock offset in ppm."""
        z, h = self.channels(clip)
        n, B = self.n, z.shape[1] // self.n
        z = z[:, : n * B]
        noise = self.block_noise(z)
        w = 1 / noise
        scale = np.sqrt(w.max(1, keepdims=True))                     # keeps single precision safe
        zs, w = z * scale, w / scale ** 2
        g, lp = self.clock_grid(n * B / FB)
        s = self.collected(noise).sum(1)                             # energy collected from hum as strong as the noise
        top = np.sqrt((np.abs(z) ** 2 / np.repeat(noise, n, 1)).sum(1).max()) * 1.01 + 1
        x = np.linspace(0, top, 6000)
        a = self.rho * s[:, None]                                    # strength x energy
        tab = logsumexp((a / (1 + a))[:, None] * (x ** 2)[None, :, None] - np.log1p(a)[:, None], axis=2) - np.log(len(self.rho))
        rival = self.rival(zs, w, tab, x[1], len(self.h))
        rr, ri, _ = self._phasors(ref, h)
        L = len(ref.phase)
        nl = (L - n * B) // FB + 1
        best, ppm = np.full(nl, -1e30, np.float32), np.zeros(nl, np.float32)
        c = lambda q: np.ascontiguousarray(q, dtype=np.float32)
        t, ts = (np.arange(B) + 0.5) * n / FB, (np.arange(n * B) + 0.5) / FB
        turn = -2j * np.pi * 50e-6 * h[:, None]
        left = g
        while len(left):                                             # undo a nearby clock sample by sample, search around it
            part = g[(g >= left[0]) & (g <= left[0] + 2 * self.spread)]
            pl = lp[(g >= left[0]) & (g <= left[0] + 2 * self.spread)]
            left = left[left > part[-1]]
            mid = (part[0] + part[-1]) / 2
            pg, pl = (np.pad(q, (0, -len(q) % 16), constant_values=v) for q, v in ((part, mid), (pl, -1e6)))   # whole registers
            zp = (zs * np.exp(turn * mid * ts)).astype(np.complex64)
            rot = np.exp(turn[:, :, None] * (t - t.mean())[None, :, None] * (pg - mid)).astype(np.complex64)
            y, at = np.empty(nl, np.float32), np.empty(nl, np.float32)
            if _library()(c(zp.real), c(zp.imag), rr, ri, len(h), L, n, B, FB, len(pg), c(rot.real), c(rot.imag), c(w), c(pl), c(tab), len(x), x[1], c(rival), y, at):
                raise ValueError("clip too long or too many channels for the search kernel (256 blocks, 160 channels)")
            ppm = np.where(y > best, pg[at.astype(int)], ppm)
            best = np.logaddexp(best, y)
        if ref.ok is not None:
            best = np.where(ref.ok[:nl], best, -1e30)
        return best, ppm

    def locate(self, clip, ref, guard=20):
        """Best start time in seconds from the start of the reference, its log-evidence, runner-up and implied clock."""
        y, ppm = self.evidence(clip, ref)
        j = int(y.argmax())
        other = y.copy()
        other[max(0, j - guard): j + guard + 1] = -1e30
        return dict(time=j, evidence=float(y[j]), runner_up=float(other.max()), ppm=float(ppm[j]))

    def free_clock(self, clip, ref, time, ppm, degree=5, rounds=30):
        """How much better could a clock that is allowed to speed up and slow down explain the clip at this time?
        A real recorder gains little. A wrong time needs an impossible clock, so it gains a lot.
        Returns the evidence under the steady clock, under the free clock, and the clock variation (ppm rms) that it needs."""
        n, B = self.n, clip.z.shape[1] // self.n
        z = clip.z[self.h - 1][:, : n * B]
        sub = 4                                                      # 1 s pieces, so that a varying clock can be followed
        noise = self.block_noise(z)
        w = np.repeat(1 / noise, n, 1)
        t = (np.arange(n * B) + 0.5) / FB
        p = ref.phase[time * FB: time * FB + n * B]
        z = z * np.exp(-1j * self.h[:, None] * (p + 2 * np.pi * 50e-6 * ppm * t))
        J = n * B // sub
        c, W = ((q[:, : J * sub].reshape(len(self.h), J, sub).sum(2)) for q in (z * w, w))
        S = W.sum(1)
        x = np.linspace(-1, 1, J)
        P = [np.polynomial.legendre.Legendre.basis(q) for q in range(1, degree + 1)]
        A = np.stack([q(x) for q in P])
        slope = np.stack([q.deriv()(x) for q in P]) * 2 / (J * sub / FB) / (2 * np.pi * 50) * 1e6
        a_ = self.rho * (S * np.median(noise, axis=1))[:, None]

        def evidence(q):
            G = np.abs((c * np.exp(-1j * np.outer(self.h, q @ A))).sum(1)) ** 2 / S
            return float((logsumexp(G[:, None] * a_ / (1 + a_) - np.log1p(a_), axis=1) - np.log(len(self.rho))).sum())

        steady = max(evidence(np.r_[q, np.zeros(degree - 1)]) for q in np.linspace(-.1, .1, 9))
        best = (steady, np.zeros(degree))
        for s2 in (-2.4, -1.2, -.5, 0, .5, 1.2, 2.4):
            for s3 in (-.8, -.3, 0, .3, .8):
                q = np.zeros(degree)
                q[1], q[2] = s2, s3
                for _ in range(rounds):
                    u = c * np.exp(-1j * np.outer(self.h, q @ A))
                    am = u.sum(1) / S
                    f = W * (np.abs(am) ** 2 * self.h ** 2)[:, None]
                    g = (np.imag(u * np.conj(am)[:, None]) * self.h[:, None]).sum(0)
                    d = np.linalg.solve((A * f.sum(0)) @ A.T + 1e-6 * f.sum() * np.eye(degree) + 1e-9 * np.eye(degree), A @ g)
                    d *= min(1, .3 / max(np.abs(d).max(), 1e-9))
                    q = q + d
                    if np.abs(d).max() < 1e-3:
                        break
                e = evidence(q)
                if e > best[0]:
                    best = (e, q)
        v = best[1] @ slope
        return dict(steady=steady, free=best[0], wander=float((v - v.mean()).std()))

    @staticmethod
    def plausibility(lead, gain):
        """Our match score: lead over the best rival period against what an impossible clock would still gain (both in nats)."""
        return (lead + 10) / (np.maximum(gain, 0) + 20)

    def verify(self, clip, ref, rivals, guard=20):
        """Was the clip made in the period covered by `ref`? `rivals` are references of other periods.
        Adds to `locate`: the lead (nats) over the best rival, the steady, free and wander values of the clock check,
        the match score, and the rank p-value among the rivals."""
        r = self.locate(clip, ref, guard)
        rv = np.array([self.locate(clip, q, guard)["evidence"] for q in rivals])
        r.update(self.free_clock(clip, ref, r["time"], r["ppm"]))
        r["lead"] = float(r["evidence"] - rv.max())
        r["match"] = float(self.plausibility(r["lead"], r["free"] - r["steady"]))
        r["p"] = float((1 + (rv >= r["evidence"]).sum()) / (1 + len(rv)))
        return r
