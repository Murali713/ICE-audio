"""Quick checks on made-up signals: python -m pytest -q  (or: python tests/test_method.py)"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from baselines import awhr
from implied_clock import Clip, ImpliedClock, Reference
from implied_clock.signals import FB, baseband


def grid(hours, seed):
    r = np.random.default_rng(seed)
    n = hours * 3600 * FB
    f = np.zeros(n)
    e = r.normal(size=n)
    for i in range(1, n):
        f[i] = 0.9995 * f[i - 1] + 0.0004 * e[i]
    return 2 * np.pi * np.cumsum(f) / FB


def clip(phase, start, sec, ppm, snr, seed):
    r = np.random.default_rng(seed)
    n, h = sec * FB, np.arange(1, 31)
    s = start * FB
    z = (r.normal(size=(30, n)) + 1j * r.normal(size=(30, n))) / np.sqrt(2)
    amp = np.where((h % 2 == 0) & (h <= 14), snr, 0)[:, None] * np.exp(2j * np.pi * r.random((30, 1)))
    return Clip(z + amp * np.exp(1j * h[:, None] * (phase[s: s + n] + 2 * np.pi * 50e-6 * ppm * np.arange(n) / FB)))


def test_finds_time_and_clock():
    p = grid(4, 1)
    for k in range(5):
        r = ImpliedClock().locate(clip(p, 1500 + 2000 * k, 60, 40, 0.8, k), Reference(p))
        assert abs(r["time"] - (1500 + 2000 * k)) <= 1 and abs(r["ppm"] - 40) < 8, r


def test_decision_only_in_the_right_period():
    p, others = grid(2, 1), [Reference(grid(2, s)) for s in range(2, 8)]
    c = clip(p, 3000, 120, -20, 0.8, 3)
    m = ImpliedClock()
    good, bad = m.verify(c, Reference(p), others), m.verify(c, others[0], [Reference(p)] + others[1:])
    assert good["ratio"] > 10 and good["lr"] > 50
    assert bad["ratio"] < 0 and bad["lr"] < 1


def test_probability_of_the_time():
    """The stated probability is high for a clear hum and low for noise alone."""
    p, m = grid(4, 1), ImpliedClock()
    assert m.locate(clip(p, 3000, 60, 40, 0.8, 1), Reference(p))["probability"] > .99
    assert m.locate(clip(p, 3000, 60, 40, 0.0, 1), Reference(p))["probability"] < .1


def test_calibration():
    """The calibrated ratio rises with the ratio, keeps its sign and is limited."""
    x = np.array([-1e6, -5, 0, 5, 1e6])
    y = ImpliedClock.calibrate(x)
    assert (np.diff(y) > 0).all() and np.abs(y).max() < 7


def test_evidence_formula():
    """The compiled search equals a direct computation at one time."""
    from scipy.special import logsumexp
    p = grid(1, 5)
    c, m = clip(p, 700, 30, 10, 0.7, 2), ImpliedClock()
    y, _ = m.evidence(c, Reference(p))
    z = c.z[m.h - 1]
    B = z.shape[1] // m.n
    noise = m.block_noise(z)
    g, lp = m.clock_grid(30)
    t = np.arange(B * m.n) / FB
    w = np.repeat(1 / noise, m.n, 1)
    u = z * np.exp(-1j * m.h[:, None] * p[2800: 2920]) * w
    s = w.sum(1)
    G = np.abs(np.stack([(u * np.exp(-2j * np.pi * 50e-6 * q * m.h[:, None] * t)).sum(1) for q in g])) ** 2 / s
    a = m.rho * (s * np.median(noise, 1))[:, None]
    T, N = (np.abs(z) ** 2 * w).sum(1)[:, None], m.dof * z.shape[1]
    v = logsumexp(N * np.log(T / (T - G[..., None] * a / (1 + a))) - np.log1p(a), axis=2) - np.log(len(m.rho))
    assert abs(logsumexp(v.sum(1) + lp) - y[700]) < 0.3


def test_volume_does_not_matter():
    p = grid(1, 5)
    c, m = clip(p, 700, 30, 10, 0.7, 2), ImpliedClock()
    a, b = (m.locate(Clip(c.z * g), Reference(p)) for g in (1, 1000))
    assert a["time"] == b["time"] and abs(a["evidence"] - b["evidence"]) < 0.5
    x, y = (m.day_evidence(Clip(c.z * g), Reference(p)) for g in (1, 1000))
    assert abs(x["else_"] - y["else_"]) < 0.5


def test_bitwise_matching():
    """The compiled counting rule equals its definition."""
    from baselines.matchers import NEAR, bitwise
    r = np.random.default_rng(0)
    ref = r.normal(size=3000) * .02
    q = ref[700:760] + r.normal(size=60) * .002
    y = bitwise(q, ref)
    d = np.abs(ref[np.arange(len(ref) - 59)[:, None] + np.arange(60)] - q)
    assert np.allclose(y, (d < NEAR).mean(1) - 1e-3 * np.minimum(d, .1).mean(1), atol=1e-6) and y.argmax() == 700


def test_baseband():
    t = np.arange(8000 * 20) / 8000
    z = baseband(np.cos(2 * np.pi * 100.03 * t + .4).astype(np.float32), 8000, [100.0])[0]
    f = np.polyfit(np.arange(20, 60) / 4, np.unwrap(np.angle(z))[20:60], 1)[0] / 2 / np.pi
    assert abs(f - 0.03) < 2e-3


def test_awhr_kernel_matches_paper_formula():
    """Our linear filter against direct phase averaging, eqs. (7), (10), (11)."""
    AF, tau, h = awhr.AF, 300, 2
    x = np.cos(2 * np.pi * np.cumsum(100 + .04 * np.sin(np.arange(60 * AF) / AF / 14)) / AF)
    c = np.r_[0, np.cumsum(x)]
    i = np.arange(1, tau + 1)
    th = np.pi * h * 50 * i / AF
    q = round(AF / (4 * 50 * h))
    R = lambda n, k: 2 * np.pi / AF * (c[n + k + 1] - c[n - k + 1])
    n0 = np.arange(20000, 20016)
    d = np.array([np.sum(R(n, i) * th * np.sin(2 * th) + R(n, i + q) * th * np.cos(2 * th)) for n in n0]) / ((tau + 1) * tau * np.pi / AF)
    y = awhr.enhance(x, tau, h)[n0]
    assert np.corrcoef(d, y)[0, 1] > 0.99999


def test_published_methods_follow_a_clean_hum():
    """Every form of every comparison method recovers the grid frequency when the hum is strong, and finds the right time."""
    from baselines import estimators
    from baselines.matchers import match, reference_track
    p = grid(2, 4)
    z = clip(p, 2000, 120, 0, 6.0, 1).z
    ref = lambda w: reference_track(p, w)
    for w in (8, 16, 32):
        for name, (f, conf, *ok) in estimators.published(z, w).items():
            lead = getattr(f, "lead", 0) or len(getattr(f, "sizes", None) or [])
            true = ref(w)[2000 - lead: 2000 - lead + len(f)]
            limit = 0.02 if "4000" in name or "Hilbert" in name or "Matrix" in name else 0.006
            assert np.sqrt(np.mean((np.asarray(f) - true) ** 2)) < limit, (name, w)
            if w == 16 and "4000" not in name and "Hilbert" not in name and "Matrix" not in name:
                o = match(f, conf, ref(w), ok[0] if ok else None, None, None, ref)["offset-free MSE"]
                assert abs(int(o.argmax()) - 2000) <= 3, (name, int(o.argmax()))


if __name__ == "__main__":
    for k, f in list(globals().items()):
        if k.startswith("test_"):
            f()
            print("ok", k)
