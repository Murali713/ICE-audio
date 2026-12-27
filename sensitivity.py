"""How much the chosen settings matter: one setting is changed at a time, on the development days only.

    python sensitivity.py --work work --out results
"""
import argparse
import itertools
import os
from multiprocessing import Pool

import numpy as np
import pandas as pd

from compare import TOL, Work
from implied_clock import Clip, ImpliedClock
from implied_clock.method import HUM
from implied_clock.signals import FB

GRID = {"block": (1.5, 2.0, 3.0, 4.0, 5.0), "top": (6, 10, 14, 20, 24, 30), "pool": (0.0, 0.25, 0.5, 0.75, 1.0), "clock_sd": (1.0, 2.0, 4.0, 8.0, 16.0),
        "dof": (0.1, 0.25, 0.5, 1.0, 2.0)}
BASE = dict(block=3.0, top=30, pool=0.5, clock_sd=4.0, dof=0.5)
W = None


def model(clocks, **change):
    s = {**BASE, **change}
    return ImpliedClock(harmonics=[h for h in HUM if h <= s["top"]], block=s["block"], pool=s["pool"], clocks=clocks, clock_sd=s["clock_sd"], dof=s["dof"])


def job(a):
    global W
    work, i = a
    W = W or Work(work)
    day, Z, rows = W.T.day[i], np.load(f"{work}/rec_{i:03d}.npy"), []
    R = W.reference(day)
    todo = [("base", 0)] + [(k, v) for k, L in GRID.items() for v in L if v != BASE[k]]
    for k, v in todo:
        M = model(W.clocks(day), **({} if k == "base" else {k: v}))
        for sec in (30, 60):
            for q, s in enumerate(W.clips(i, sec)):
                r = M.locate(Clip(Z[:, s: s + sec * FB]), R)
                rows.append(dict(recording=i, day=day, seconds=sec, clip=q, setting=k, value=v, error=r["time"] - W.start(i, s)))
    return rows


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--work", default="work")
    a.add_argument("--out", default="results")
    a.add_argument("--jobs", type=int, default=os.cpu_count())
    a.add_argument("--saved", action="store_true", help="only make the table again from sensitivity.csv.gz")
    a = a.parse_args()
    if not a.saved:
        w = Work(a.work)
        with Pool(a.jobs) as p:
            D = pd.DataFrame(itertools.chain.from_iterable(p.imap(job, [(a.work, i) for d in w.split["dev"] for i in w.recordings(d)])))
        D.to_csv(f"{a.work}/sensitivity.csv.gz", index=False)
    D = pd.read_csv(f"{a.work}/sensitivity.csv.gz")
    D["ok"] = 100. * (D.error.abs() <= TOL)
    T = D.groupby(["setting", "value", "seconds"]).ok.mean().unstack().round(1)
    T.to_csv(f"{a.out}/sensitivity.csv")
    print(T.to_string())


if __name__ == "__main__":
    main()
