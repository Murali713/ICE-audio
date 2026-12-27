"""Real traces for the block diagrams, from one development clip (recording 70, second clip of 60 s).

    python figures/traces.py --work work --out figone.pkl
"""
import argparse
import os
import pickle
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import compare as C  # noqa: E402
from baselines import estimators as est  # noqa: E402
from baselines.matchers import reference_track  # noqa: E402
from implied_clock import Clip, ImpliedClock  # noqa: E402
from implied_clock.signals import FB  # noqa: E402


def implied(M, clip, ref, j, ppm, deg=5):
    """Clock error in ms that is left at start time j after the constant rate: polynomial fit, and separate 5 s pieces."""
    h, n, m = M.h, 4, clip.z.shape[1]
    J, z, ws, t = m // n, clip.z[h - 1], 1 / M.block_noise(clip.z[h - 1]), (np.arange(m) + .5) / FB
    z = z * np.exp(-1j * h[:, None] * (ref.phase[j * FB: j * FB + m] + 2 * np.pi * 50e-6 * ppm * t))
    wn = np.repeat(ws, M.n, 1)
    c, W = (z * wn).reshape(len(h), J, n).sum(2), wn.reshape(len(h), J, n).sum(2)
    S, x = W.sum(1), np.linspace(-1, 1, J)
    A = np.stack([np.polynomial.legendre.Legendre.basis(q)(x) for q in range(1, deg + 1)])
    best = (-1, None)
    for s2 in (-2.4, -1.2, -.5, 0, .5, 1.2, 2.4):
        for s3 in (-.8, -.3, 0, .3, .8):
            q = np.zeros(deg)
            q[1], q[2] = s2, s3
            for _ in range(40):
                u = c * np.exp(-1j * np.outer(h, q @ A))
                a = u.sum(1) / S
                f, g = W * (np.abs(a) ** 2 * h ** 2)[:, None], (np.imag(u * np.conj(a)[:, None]) * h[:, None]).sum(0)
                d = np.linalg.solve((A * f.sum(0)) @ A.T + 1e-6 * f.sum() * np.eye(deg), A @ g)
                q = q + d * min(1, .3 / max(np.abs(d).max(), 1e-9))
            e = (np.abs((c * np.exp(-1j * np.outer(h, q @ A))).sum(1)) ** 2 / S).sum()
            if e > best[0]:
                best = (e, q)
    q = best[1]
    u = c * np.exp(-1j * np.outer(h, q @ A))
    a, k = u.sum(1) / S, 5
    r = lambda v: v[:, : J // k * k].reshape(len(h), -1, k).sum(2)
    loc = (np.imag(r(u) * np.conj(a)[:, None]) * h[:, None]).sum(0) / (r(W) * (np.abs(a) ** 2 * h ** 2)[:, None]).sum(0)
    ms = 1e3 / (2 * np.pi * 50)
    cur = q @ A * ms
    dots = cur[: J // k * k].reshape(-1, k).mean(1) + loc * ms
    return cur - cur.mean(), dots - dots.mean()


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--work", default="work")
    a.add_argument("--out", default="figone.pkl")
    a.add_argument("--recording", type=int, default=70)
    a.add_argument("--clip", type=int, default=1)
    a = a.parse_args()
    W, i = C.Work(a.work), a.recording
    day, k = W.T.day[i], W.clips(i, 60)[a.clip]
    clip, ref, M = Clip(np.load(f"{a.work}/rec_{i:03d}.npy")[:, k: k + 60 * FB]), W.reference(day), ImpliedClock(clocks=W.clocks(day))
    y, ppm = M.evidence(clip, ref)
    j = int(y.argmax())
    far = y.copy()
    far[max(0, j - 60): j + 60] = -1e30
    j2 = int(far.argmax())
    print("error", j - W.start(i, k), "s; evidence", y[j], "best wrong time", y[j2])
    (ct, dt), (cw, dw) = implied(M, clip, ref, j, ppm[j]), implied(M, clip, ref, j2, ppm[j2])
    print("spread of the clock error, ms, true and wrong:", dt.std().round(3), dw.std().round(3))
    from baselines.deepenf import DeepENF
    o = est.published(clip.z, 8, {"Single tone"})
    R = pd.read_csv(f"{a.work}/dev.csv.gz")
    R["period"] = R.period.astype(str).str.lower()
    R = R[(R.method == "Ours") & (R.seconds == 60) & (R.recording == i)]
    D = dict(z=clip.z, y=y, j=j, j2=j2, ct=ct, dt=dt, cw=cw, dw=dw, f=np.diff(ref.phase) * FB / 2 / np.pi * 1e3, h=M.h, noise=M.block_noise(clip.z[M.h - 1]),
             a8=np.load(f"{a.work}/a800_{i:03d}.npy")[k * 200: (k + 240) * 200].astype(float), single=o["Single tone"][0],
             net=np.asarray(DeepENF(f"{a.work}/deepenf.pt")(clip.z[1])), tr=reference_track(W.phase(day), 8), tr16=reference_track(W.phase(day), 16), R=R, clip=a.clip)
    pickle.dump(D, open(a.out, "wb"))


if __name__ == "__main__":
    main()
