"""Check of Proposition 2 on real recordings: hum energy lost at the best wrong time, measured per harmonic, against the loss
that the two grid waveforms predict and against the bound.

    python validate_loss.py --work work
"""
import argparse
import itertools
import os
from multiprocessing import Pool

import numpy as np
import pandas as pd

from compare import TOL, Work
from implied_clock import Clip, ImpliedClock
from implied_clock.signals import FB

W = None


def energy(M, z, noise, phase, j, ppm):
    """Matched energy per harmonic (eq. 5) and the phase that was removed."""
    m = z.shape[1]
    th = phase[j * FB: j * FB + m] + 2 * np.pi * 50e-6 * ppm * (np.arange(m) + .5) / FB
    w = np.repeat(1 / noise, M.n, 1)
    return np.abs((z * w * np.exp(-1j * M.h[:, None] * th)).sum(1)) ** 2 / w.sum(1), th, w


def job(a):
    global W
    work, i, which = a
    W = W or Work(work)
    day, Z, rows = W.T.day[i], np.load(f"{work}/rec_{i:03d}.npy"), []
    p, R, M = W.phase(day), W.reference(day), ImpliedClock(clocks=W.clocks(day))
    for sec in (30, 60, 120):
        for q, s in enumerate(W.clips(i, sec)):
            C = Clip(Z[:, s: s + sec * FB])
            E, ppm = M.evidence(C, R)
            E = np.where(R.ok[: len(E)], E, -1e30) if R.ok is not None else E
            j = int(E.argmax())
            if abs(j - W.start(i, s)) > TOL:
                continue
            y = E.copy()
            y[max(0, j - 60): j + 61] = -1e30
            k = int(y.argmax())
            z = C.z[M.h - 1][:, : sec * FB // M.n * M.n]
            noise = M.block_noise(z)
            G, a, w = energy(M, z, noise, p, j, ppm[j])
            K, b, _ = energy(M, z, noise, p, k, ppm[k])
            r = a - b
            t = np.arange(len(r))
            line = r - np.polyval(np.polyfit(t, r, 1), t)
            for x, h in enumerate(M.h):
                kappa = np.abs((w[x] * np.exp(1j * h * r)).sum() / w[x].sum()) ** 2
                rows.append(dict(set=which, recording=i, seconds=sec, clip=q, h=h, energy_true=G[x], energy_wrong=K[x], predicted=1 - kappa, time=j, wrong_time=k,
                                 exact=1 - np.abs(np.exp(1j * h * line).mean()) ** 2, bound=(h * line.std()) ** 2))
    return rows


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--work", default="work")
    a.add_argument("--jobs", type=int, default=os.cpu_count())
    a = a.parse_args()
    w = Work(a.work)
    with Pool(a.jobs) as p:
        D = pd.DataFrame(itertools.chain.from_iterable(p.imap(job, [(a.work, i, s) for s in ("dev", "test") for d in w.split[s] for i in w.recordings(d)])))
    D.to_csv(f"{a.work}/loss_check.csv.gz", index=False)
    d = D[D.energy_true > 30]
    d = d.assign(measured=1 - (d.energy_wrong - 1) / (d.energy_true - 1), bin=pd.cut(d.predicted, [0, .01, .03, .1, .2, .4, .6, .8, 1.01]))
    print(d.groupby("bin", observed=True)[["predicted", "measured"]].agg(["median", "size"]).round(3).to_string())
    print("correlation", round(np.corrcoef(d.predicted, d.measured)[0, 1], 3), "clips", d.groupby(["recording", "seconds", "clip"]).ngroups, "loss after the best line above the bound:", int((D.exact > D.bound + 1e-9).sum()), "of", len(D))


if __name__ == "__main__":
    main()
