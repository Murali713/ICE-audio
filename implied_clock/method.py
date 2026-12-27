"""Our method: decide when a recording was made by whether its recorder would need a physically possible clock.

A recording is the grid's own waveform seen through the recorder's clock. At the true time the only unknowns are a
constant clock offset, one complex amplitude and one noise level per harmonic. At a wrong time the clock would have to speed up
and slow down. For every candidate time we compute the Bayesian evidence that the clip holds that hour's grid waveform under a
steady clock, averaging over the unknown amplitudes, noise levels and clock offset. No frequency is estimated and nothing is
trained. The evidences of all times of a day give the probability of the best time. For the question whether a clip belongs to a
claimed day, the evidence of the day is divided by the evidence of a recording at another time, for which the implied clock
varies as much as the phase of the grid does.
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

from .signals import FB, HARMONICS, baseband, read_wav

_LIB = None
HUM = tuple(sorted(set(range(2, 31, 2)) | {3, 5, 7, 9, 11}))
DEGREE = 5                                                           # the implied clock is described by Legendre polynomials 1..5
TURN = 2 * np.pi * 50                                                # radians of the 50 Hz phase per second of clock error
CALIBRATION = (0.42, -0.12, 0.0018)                                 # slope, offset and doubt, fitted on the Chinese development days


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
        _LIB.argtypes = [f, f, f, f, i, l, i, i, i, i, f, f, f, f, f, i, r, f, f]
        _LIB.restype = i
    return _LIB


@dataclass
class Clip:
    """z: baseband of harmonics 1..30, shape (30, samples), FB samples per second."""
    z: np.ndarray

    @classmethod
    def from_wav(cls, path):
        rate, x = read_wav(path)
        return cls(baseband(x[: len(x) // rate * rate], rate, 50.0 * HARMONICS))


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
    dof         independent samples per baseband sample, for the unknown noise level of a harmonic
    wander      size (s) of the slow clock variation that a real recorder may show in the decision, and its prior probability
    """

    def __init__(self, harmonics=HUM, block=3.0, pool=0.5, spread=15.0, clocks=None, clock_sd=4.0, span=120.0, strengths=(-4.0, 1.5, 10), dof=0.5,
                 wander=(20e-6, 0.02)):
        self.h = np.asarray(harmonics)
        self.n = int(round(block * FB))
        self.pool, self.spread = pool, spread
        self.clocks = None if clocks is None else np.asarray(clocks, float)
        self.clock_sd, self.span = clock_sd, span
        self.rho = np.logspace(*strengths)          # prior: hum-to-noise ratio of a harmonic, uniform in log scale
        self.dof, self.wander = dof, wander
        self._cache, self._shapes = {}, {}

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

    def gain_table(self, x, s, energy, samples):
        """Log Bayes factor of hum against noise alone as a function of x = sqrt(matched energy), one row per harmonic. Averaged over
        the hum strength; the noise level of the harmonic is known only up to a factor, which is integrated out."""
        a = self.rho * np.asarray(s)[:, None]                        # strength x energy collected
        f, N = a / (1 + a), self.dof * samples
        left = np.maximum(energy[:, None, None] - f[:, None] * np.minimum(x ** 2, energy[:, None])[:, :, None], 1e-3 * samples)
        return logsumexp(N * np.log(energy[:, None, None] / left) - np.log1p(a)[:, None], axis=2) - np.log(len(self.rho))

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

    def _phasors(self, ref):
        h, key = self.h, id(ref)
        if key not in self._cache:
            self._cache.clear()
            L = len(ref.phase)
            a = np.zeros((len(h), (L // FB + 1) * FB), np.complex64)      # reordered so that whole-second steps are contiguous
            one = np.exp(-1j * ref.phase)
            power, at = one.copy(), 1
            for k in np.argsort(h, kind="stable"):                        # powers of one phasor
                while at < h[k]:
                    power *= one
                    at += 1
                a[k, :L] = power
            a = a.reshape(len(h), -1, FB).swapaxes(1, 2)
            self._cache[key] = (np.ascontiguousarray(a.real), np.ascontiguousarray(a.imag), ref)
        return self._cache[key]

    # ---- main calls --------------------------------------------------------------------------------------------------
    def evidence(self, clip, ref):
        """Log-evidence of every start time (1 s steps) against 'noise only', and the implied clock offset in ppm."""
        h = self.h
        n, B = self.n, clip.z.shape[1] // self.n
        z = clip.z[h - 1][:, : n * B]
        noise = self.block_noise(z)
        w = 1 / noise
        scale = np.sqrt(w.max(1, keepdims=True))                     # keeps single precision safe
        zs, w = z * scale, w / scale ** 2
        g, lp = self.clock_grid(n * B / FB)
        s = self.collected(noise).sum(1)                             # energy collected from hum as strong as the noise
        top = np.sqrt((np.abs(z) ** 2 / np.repeat(noise, n, 1)).sum(1).max()) * 1.01 + 1
        x = np.linspace(0, top, 6000)
        tab = self.gain_table(x[None], s, (np.abs(z) ** 2 / np.repeat(noise, n, 1)).sum(1), n * B)
        rr, ri, _ = self._phasors(ref)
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
            pg, pl = (np.pad(q, (0, -len(q) % 8), constant_values=v) for q, v in ((part, mid), (pl, -1e6)))   # whole registers
            zp = (zs * np.exp(turn * mid * ts)).astype(np.complex64)
            rot = np.exp(turn[:, :, None] * (t - t.mean())[None, :, None] * (pg - mid)).astype(np.complex64)
            y, at = np.empty(nl, np.float32), np.empty(nl, np.float32)
            if _library()(c(zp.real), c(zp.imag), rr, ri, len(h), L, n, B, FB, len(pg), c(rot.real), c(rot.imag), c(w), c(pl), c(tab), len(x), x[1], y, at):
                raise ValueError("clip too long or too many harmonics for the search kernel (256 blocks, 32 harmonics)")
            ppm = np.where(y > best, pg[at.astype(int)], ppm)
            best = np.logaddexp(best, y)
        if ref.ok is not None:
            best = np.where(ref.ok[:nl], best, -1e30)
        return best, ppm

    def locate(self, clip, ref, guard=20, near=3):
        """Best start time in seconds from the start of the reference, its log-evidence, runner-up and implied clock.
        probability: share of the whole day's evidence that lies within +-near seconds of the best time.
        day: log of the mean evidence over the day."""
        y, ppm = self.evidence(clip, ref)
        j = int(y.argmax())
        other = y.copy()
        other[max(0, j - guard): j + guard + 1] = -1e30
        ok = y > -1e29
        total = logsumexp(y[ok].astype(float))
        close = logsumexp(y[max(0, j - near): j + near + 1].astype(float))
        return dict(time=j, evidence=float(y[j]), runner_up=float(other.max()), ppm=float(ppm[j]),
                    probability=float(np.exp(min(close - total, 0))), day=float(total - np.log(ok.sum())))

    # ---- decision on a claimed day -----------------------------------------------------------------------------------
    def shape(self, ref, samples, count=1000):
        """How the phase of the grid varies within a clip: covariance of the Legendre coefficients 1..5 of the log, from random
        sections of the reference. A clock rate of up to some tens of ppm is added to the slope."""
        key = (id(ref), samples)
        if key not in self._shapes:
            J = samples // FB
            V = np.polynomial.legendre.legvander(np.linspace(-1, 1, J), DEGREE)
            can = np.arange(0, len(ref.phase) - samples, FB) if ref.ok is None else np.flatnonzero(ref.ok[: (len(ref.phase) - samples) // FB]) * FB
            k = np.random.default_rng(1).choice(can, count)
            y = ref.phase[k[:, None] + np.arange(J * FB)].reshape(count, J, FB).mean(2)
            c = np.linalg.lstsq(V, y.T, rcond=None)[0][1:]
            self._shapes[key] = (np.cov(c) + np.diag(np.r_[(TURN * samples / FB / 2 * 30e-6) ** 2, np.zeros(DEGREE - 1)]), ref)
        return self._shapes[key][0]

    def day_evidence(self, clip, ref, found=None):
        """Everything the decision needs from one day. `found`: result of `locate` for this day.
        same: log-evidence that the clip was made on this day with a steady clock (start refined to 1/4 s, small wander allowed)
        else_: log-evidence that the clip was made at another time, with a grid phase that varies like that of the log
        gain: what a free clock adds at the best time; wobble: variation of its rate, ppm rms"""
        found = found or self.locate(clip, ref)
        fit, j = _Implied(self, clip), found["time"] * FB
        shifts = [k for k in (-2, -1, 0, 1, 2) if 0 <= j + k and j + k + fit.m <= len(ref.phase)]
        fit.set(np.stack([ref.phase[j + k: j + k + fit.m] for k in shifts]), found["ppm"])
        e, q = fit.climb(np.zeros((len(shifts), DEGREE)), slope_only=True)
        b = int(e.argmax())
        steady, p = float(e[b]), ref.phase[j + shifts[b]: j + shifts[b] + fit.m]
        starts = np.array([[0, u, v, 0, 0] for u in (-2.4, -1.2, -.5, 0, .5, 1.2, 2.4) for v in (-.8, -.3, 0, .3, .8)] + [[q[b][0], 0, 0, 0, 0]])
        fit.set(np.repeat(p[None], len(starts), 0), found["ppm"])
        e, q = fit.climb(starts)
        sd, prior = self.wander
        slow = max(float(e[k]) + fit.within(q[k], fit.information(q[k]), sd) for k in {int(e.argmax()), len(starts) - 1})
        same = np.logaddexp(steady + np.log1p(-prior), slow + np.log(prior)) + found["day"] - found["evidence"]
        b = int(e.argmax())
        J = fit.m // FB
        log = np.linalg.lstsq(np.polynomial.legendre.legvander(np.linspace(-1, 1, J), DEGREE), p[: J * FB].reshape(J, FB).mean(1), rcond=None)[0][1:]
        S, c = self.shape(ref, fit.m), log + q[b]
        else_ = float(e[b]) - .5 * c @ np.linalg.solve(S, c) - .5 * np.linalg.slogdet(np.eye(DEGREE) + S @ fit.information(q[b]))[1]
        v = q[b] @ fit.slope
        return dict(same=float(same), else_=float(else_), steady=steady, gain=float(max(e[b] - steady, 0)), wobble=float((v - v.mean()).std()))

    @staticmethod
    def log_ratio(same, else_, rivals):
        """Log-likelihood ratio (nats): made on the claimed day against made at another time. The other time is described by the
        implied clock and by the evidence of the rival days."""
        rivals = np.atleast_2d(np.asarray(rivals, float))
        return np.asarray(same) - np.logaddexp(else_, logsumexp(rivals, axis=-1) - np.log(rivals.shape[-1]))

    @staticmethod
    def calibrate(ratio, parameters=CALIBRATION):
        """Calibrated log-likelihood ratio (nats). The doubt limits the statement that a single clip can support."""
        a, b, d = parameters
        r = a * np.clip(ratio, -1e3, 1e3) + b
        return np.logaddexp(np.log1p(-d) + r, np.log(d)) - np.logaddexp(np.log(d) + r, np.log1p(-d))

    def verify(self, clip, ref, rivals, guard=20):
        """Was the clip made in the period covered by `ref`? `rivals` are references of other periods. Adds to `locate`: the
        log-likelihood ratio (ratio, nats), its calibrated value (lr, as a factor) and the parts it was made of."""
        r = self.locate(clip, ref, guard)
        r.update(self.day_evidence(clip, ref, r))
        other = [self.day_evidence(clip, q)["same"] for q in rivals]
        r["ratio"] = float(self.log_ratio(r["same"], r["else_"], other)[0])
        r["lr"] = float(np.exp(self.calibrate(r["ratio"])))
        return r


class _Implied:
    """Evidence of a clip at one time as a function of the implied clock q (Legendre coefficients 1..5 of the clock error, in radians
    of the 50 Hz phase). Works on many starting points at once."""

    def __init__(self, model, clip):
        n, B = model.n, clip.z.shape[1] // model.n
        self.model, self.h, self.m, self.samples = model, model.h, n * B, n * B
        self.z = clip.z[model.h - 1][:, : n * B]
        noise = model.block_noise(self.z)
        self.w = np.repeat(1 / noise, n, 1)
        J = n * B // FB                                              # 1 s pieces, so that a varying clock can be followed
        self.W = self.w[:, : J * FB].reshape(len(self.h), J, FB).sum(2)
        self.S = self.W.sum(1)
        self.a = model.rho * (self.S * np.median(noise, axis=1))[:, None]
        self.T = (np.abs(self.z) ** 2 * self.w).sum(1)
        x, P = np.linspace(-1, 1, J), [np.polynomial.legendre.Legendre.basis(k) for k in range(1, DEGREE + 1)]
        self.A = np.stack([p(x) for p in P])
        self.mean = self.W @ self.A.T / self.S[:, None]
        self.slope = np.stack([p.deriv()(x) for p in P]) * 2 / J / TURN * 1e6      # ppm per radian

    def set(self, phases, ppm):
        """phases: phase of the log for every starting point."""
        t = (np.arange(self.m) + 0.5) / FB
        J = self.A.shape[1]
        p, back = np.unique(phases, axis=0, return_inverse=True)
        z = self.z * self.w * np.exp(-1j * self.h[:, None] * (p[:, None] + TURN * 1e-6 * ppm * t))
        self.c = z[:, :, : J * FB].reshape(len(p), len(self.h), J, FB).sum(3)[back.ravel()]

    def evidence(self, q, full=False, rows=None):
        """Log-evidence for every row of q; with full=True also the derivative with respect to the matched energy and the residuals."""
        c = self.c if rows is None else self.c[rows]
        u = c * np.exp(-1j * self.h[:, None] * (q @ self.A)[:, None])
        am = u.sum(2) / self.S
        G = np.minimum(np.abs(am) ** 2 * self.S, self.T)
        f, N = self.a / (1 + self.a), self.model.dof * self.samples
        left = np.maximum(self.T[:, None] - G[:, :, None] * f, 1e-3 * self.samples)
        l = N * np.log(self.T[:, None] / left) - np.log1p(self.a)
        k = logsumexp(l, axis=2)
        e = (k - np.log(len(self.model.rho))).sum(1)
        return (e, (np.exp(l - k[:, :, None]) * N * f / left).sum(2), u, am) if full else e

    def _hessian(self, d, am):
        k = 2 * np.abs(am) ** 2 * self.h ** 2 * d
        return np.einsum("ph,hj,aj,bj->pab", k, self.W, self.A, self.A, optimize=True) - np.einsum("ph,h,ha,hb->pab", k, self.S, self.mean, self.mean, optimize=True)

    def information(self, q):
        """Information matrix of the implied clock at q (first starting point's log)."""
        _, d, _, am = self.evidence(q[None], True, slice(0, 1))
        return self._hessian(d, am)[0]

    def climb(self, q, slope_only=False, rounds=30):
        """Gauss-Newton ascent from every row of q, with step halving."""
        q, I = q.astype(float).copy(), np.eye(DEGREE)
        use = np.ones(DEGREE, bool) if not slope_only else np.arange(DEGREE) == 0
        on, value = np.arange(len(q)), self.evidence(q)
        for _ in range(rounds):
            _, d, u, am = self.evidence(q[on], True, on)
            g = 2 * np.einsum("phj,ph,aj->pa", np.imag(u * np.conj(am)[:, :, None]), self.h * d, self.A, optimize=True)
            H = self._hessian(d, am)
            H = H + (1e-6 * np.trace(H, axis1=1, axis2=2) + 1e-9)[:, None, None] * I
            step = np.zeros_like(g)
            step[:, use] = np.linalg.solve(H[:, use][:, :, use], g[:, use][:, :, None])[:, :, 0]
            step *= np.minimum(1, .5 / np.maximum(np.abs(step).max(1), 1e-9))[:, None]
            better = np.zeros(len(on))
            wait = np.arange(len(on))
            for _ in range(5):
                e = self.evidence(q[on[wait]] + step[wait], rows=on[wait])
                up = e >= value[on[wait]] - 1e-9
                k = wait[up]
                better[k] = e[up] - value[on[k]]
                q[on[k]] += step[k]
                value[on[k]] = e[up]
                wait = wait[~up]
                if not len(wait):
                    break
                step[wait] /= 2
            on = on[better > 1e-3]
            if not len(on):
                break
        return value, q

    def within(self, q, F, sd):
        """Log of the evidence that remains, relative to the peak, if the curvature of the clock (coefficients 2..5) must come from a
        normal distribution of width sd seconds."""
        V = np.linalg.pinv(F + 1e-9 * np.eye(DEGREE))[1:, 1:]
        M = V + (sd * TURN) ** 2 * np.eye(DEGREE - 1)
        return float(-.5 * q[1:] @ np.linalg.solve(M, q[1:]) + .5 * np.linalg.slogdet(V)[1] - .5 * np.linalg.slogdet(M)[1])
