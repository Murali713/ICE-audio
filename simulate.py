"""Simulation with a known answer: real grid phase (development days), real hum-free background recordings, made-up hum.

    python simulate.py --work work --trials 60

Hum level is the 2nd harmonic's amplitude over the background's rms in the 3.2 Hz band around it. The strengths of the
other harmonics follow a randomly drawn development recording; the recorder clock follows development recorders.
Every method runs with its frozen settings and searches the same 24 hours.
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import glob
import itertools
import json
from multiprocessing import Pool

import numpy as np
import pandas as pd

import compare as C
from implied_clock import Clip, ImpliedClock
from implied_clock.signals import FB

CELLS = [(60, s) for s in (-20, -16, -12, -8, -4, 0)] + [(30, -8), (120, -8), (30, 0), (120, 0)]


def trial(a):
    work, rep, sec, level, only = a
    if C.W is None:
        C.W = C.Work(work)
        if os.environ.get("DEEPENF_SRC") and os.path.exists(f"{work}/deepenf.pt"):
            from baselines.deepenf import DeepENF
            C.NET = DeepENF(f"{work}/deepenf.pt")
    W, r = C.W, np.random.default_rng([rep, sec, level + 100])
    picks = json.load(open(f"{work}/settings.json"))[str(sec)]
    if isinstance(only, dict):                                           # methods with a new setting
        picks = only[str(sec)]
    days = [d for d in W.split["dev"] if not W.split["repeated_minutes"][d]]
    day, m = days[r.integers(len(days))], sec * FB
    p = W.phase(day)
    s = int(r.integers(2000, len(p) - m - 2000))
    T = W.T[(W.T.set == "dev") & W.T.use.astype(str).eq("True")]
    rec, h = T.iloc[r.integers(len(T))], np.arange(1, 31)
    c = np.clip(np.r_[json.loads(rec.coherence), np.zeros(10)] - 1 / 80, 1e-5, .99)
    q = np.sqrt(c / (1 - c))
    q = np.where(h <= 20, q, 0) / q[1]
    ppm = float(T.clock_ppm.values[r.integers(len(T))] + r.normal())
    f = sorted(glob.glob(f"{work}/noise_*.npy"))
    f = f[r.integers(len(f))]
    N = np.load(f)
    k = int(r.integers(0, N.shape[1] - m))
    N, N8 = N[:, k: k + m], np.load(f.replace("noise_", "noise800_"))[k * 200: (k + m) * 200].astype(float)
    level_ = np.sqrt((np.abs(N) ** 2).mean(1))
    A = level_ * q * 10 ** (level / 20) * np.exp(2j * np.pi * r.random(30))
    t = np.arange(m) / FB
    ph = p[s: s + m] + 2 * np.pi * 50e-6 * ppm * t
    z = (N + A[:, None] * np.exp(1j * h[:, None] * ph)).astype(np.complex64)
    t8 = np.arange(len(N8)) / 800
    ph8 = np.interp(t8, np.arange(m + 1) / FB, p[s: s + m + 1]) + 2 * np.pi * 50 * t8 * (1 + ppm * 1e-6)
    a8 = N8 + sum(2 * np.real(A[g - 1] * np.exp(1j * g * (ph8 + 2 * np.pi * 50 * k / FB))) for g in range(2, 8))
    want, out = {}, []
    for x in picks:
        n, mm, w = x.split(" | ")
        want.setdefault((n, int(w)), []).append(mm)
    add = lambda n, j, x="": out.append(dict(trial=rep, seconds=sec, level_db=level, method=C.base(n), setting=x, error=j - s / FB))
    clocks = T.clock_ppm.values
    for n, w, fr, conf, ok in C.tracks(z, a8, sec, want) if only != "ours" else ():
        if (n, w) in want:
            o = C.match(fr, conf, W.track(day, w), ok, clocks if n.startswith("Strengthened") else None, want[(n, w)], lambda v: W.track(day, v))
            for mm in want[(n, w)]:
                add(n, 1e9 if o is None else int(o[mm].argmax()), f"{n} | {mm} | {w}")
    R = W.reference(day)
    if only in ("all", "ours"):
        add("Ours", ImpliedClock(clocks=clocks).locate(Clip(z), R)["time"])
    return out


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--work", default="work")
    a.add_argument("--trials", type=int, default=60)
    a.add_argument("--jobs", type=int, default=os.cpu_count())
    a.add_argument("--only", choices=["all", "ours", "changed"], default="all", help="recompute one group (changed: methods with a new setting) and keep the other rows of the saved file")
    a = a.parse_args()
    path, only = f"{a.work}/simulation.csv.gz", a.only
    if only == "changed":
        only = C.changed(path, json.load(open(f"{a.work}/settings.json")), "setting")
    with Pool(a.jobs) as p:
        D = pd.DataFrame(itertools.chain.from_iterable(p.imap(trial, [(a.work, q, s, l, only) for s, l in CELLS for q in range(a.trials)], chunksize=5)))
    if a.only == "changed":
        D = C.replace(path, D, only)
    elif a.only != "all":
        old = pd.read_csv(path)
        D = pd.concat([old[~old.method.str.startswith("Ours")], D], ignore_index=True)
    D["ok"] = 100. * (D.error.abs() <= C.TOL)
    D.to_csv(path, index=False)
    print(D.pivot_table(index="method", columns=["seconds", "level_db"], values="ok").round(0).to_string())


if __name__ == "__main__":
    main()
