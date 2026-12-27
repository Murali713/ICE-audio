"""What each part of our method is worth: change one part, keep everything else.

    python ablation.py --work work --out results

Step 1 (finding the time) is searched again for every variant, on the same clips and days as compare.py.
Step 2 (yes or no) needs no new search: it uses the saved outputs of compare.py and second_grid.py.
"""
import argparse
import itertools
import os
from multiprocessing import Pool

import numpy as np
import pandas as pd

from compare import LENGTHS, TOL, Work
from implied_clock import Clip, ImpliedClock
from implied_clock.method import HUM
from implied_clock.signals import FB

W = None


class NoClock(ImpliedClock):
    """The recorder's clock is assumed perfect."""
    def clock_grid(self, seconds):
        return np.zeros(1), np.zeros(1)


class FlatNoise(ImpliedClock):
    """One noise level for all harmonics and blocks."""
    def block_noise(self, z):
        v = super().block_noise(z)
        return np.full_like(v, np.exp(np.log(v).mean()))


class JumpingClock(ImpliedClock):
    """The central idea removed: the clock may start afresh in every block, so nothing asks for a steady clock."""
    def evidence(self, clip, ref):
        n, B = self.n, clip.z.shape[1] // self.n
        noise = self.block_noise(clip.z[self.h - 1][:, : n * B])
        ok, ref = ref.ok, type(ref)(ref.phase)
        level, total = np.median(noise, axis=1, keepdims=True), 0
        self.collected = lambda v: n * level / v
        for b in range(B):
            self.block_noise = lambda z, b=b: noise[:, b: b + 1]
            y, ppm = super().evidence(Clip(clip.z[:, b * n: (b + 1) * n]), ref)
            nl = (len(ref.phase) - n * B) // FB + 1
            at = b * n // FB
            total = total + y[at: at + nl]
        del self.block_noise, self.collected
        return (total if ok is None else np.where(ok[:nl], total, -1e30)), ppm[:nl]


VARIANTS = {
    "Full method": lambda c: ImpliedClock(clocks=c),
    "Clock may jump every 3 s": lambda c: JumpingClock(clocks=c),
    "Clock assumed perfect": lambda c: NoClock(),
    "Recorder unknown": lambda c: ImpliedClock(),
    "Second harmonic only": lambda c: ImpliedClock(harmonics=(2,), clocks=c),
    "Harmonics to the 10th only": lambda c: ImpliedClock(harmonics=[h for h in HUM if h <= 10], clocks=c),
    "Even harmonics only": lambda c: ImpliedClock(harmonics=range(2, 31, 2), clocks=c),
    "Same noise everywhere": lambda c: FlatNoise(clocks=c),
    "Noise constant over the clip": lambda c: ImpliedClock(pool=1.0, clocks=c),
    "Noise not pooled": lambda c: ImpliedClock(pool=0.0, clocks=c),
    "Best-fit hum strength": lambda c: ImpliedClock(strengths=(6, 6, 1), clocks=c),      # no averaging: every harmonic counts in full
}


def job(a):
    global W
    work, i, which = a
    W = W or Work(work)
    day, Z, rows = W.T.day[i], np.load(f"{work}/rec_{i:03d}.npy"), []
    R = W.reference(day)
    for name, make in VARIANTS.items():
        M = make(W.clocks(day))
        for sec in LENGTHS:
            for q, k in enumerate(W.clips(i, sec)):
                r = M.locate(Clip(Z[:, k: k + sec * FB]), R)
                rows.append(dict(set=which, recording=i, day=day, period="true", seconds=sec, clip=q, method=name, name=name, time=r["time"], error=r["time"] - W.start(i, k)))
    return rows


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--work", default="work")
    a.add_argument("--out", default="results")
    a.add_argument("--jobs", type=int, default=os.cpu_count())
    a.add_argument("--saved", action="store_true", help="only make the tables again from ablation.csv.gz")
    a = a.parse_args()
    from report import decisions, load, paired, rates
    path = f"{a.work}/ablation.csv.gz"
    if not a.saved:
        w = Work(a.work)
        todo = [(a.work, i, s) for s in ("test", "dev") for d in w.split[s] for i in w.recordings(d)]
        with Pool(a.jobs) as p:
            pd.DataFrame(itertools.chain.from_iterable(p.imap(job, todo))).to_csv(path, index=False)
    D = pd.read_csv(path)
    D["ok"] = D.error.abs() <= TOL
    rows = []
    for (s, sec), g in D.groupby(["set", "seconds"]):
        for n in VARIANTS:
            r = dict(set=s, seconds=sec, variant=n, correct_pct=100 * g[g.name == n].ok.mean())
            if n != "Full method":
                x = paired(g, "Full method", n)
                r.update(loss=x[0], low=x[1], high=x[2], recordings_better=x[3], recordings_worse=x[4], p=x[5])
            rows.append(r)
    T = pd.DataFrame(rows).round({"correct_pct": 1, "loss": 1, "low": 1, "high": 1, "p": 4})
    T.to_csv(f"{a.out}/ablation_time.csv", index=False)
    print(T.to_string(index=False))
    rows = []
    for grid, f in (("Wuhan, development", "dev"), ("Wuhan, test", "test"), ("US West", "grid_US_full"), ("France, German reference", "grid_FR01_full"), ("Russia", "grid_RU01_full")):
        if not os.path.exists(f"{a.work}/{f}.csv.gz"):
            continue
        q = decisions(load(f"{a.work}/{f}.csv.gz"))
        q = q[q.name == "Ours"]
        for sec, g in q.groupby("seconds"):
            for s, label in (("clock", "Full score"), ("lead", "Lead only"), ("raw", "Evidence only")):
                rows.append(dict(grid=grid, seconds=sec, score=label, auc=rates(g, s)["auc"], **{f"accepted_at_{int(100 * v)}pct": rates(g, s, far=v)["accept"] for v in (.05, .01)}))
    M = pd.DataFrame(rows).round(3)
    M.to_csv(f"{a.out}/ablation_match.csv", index=False)
    print(M.to_string(index=False))


if __name__ == "__main__":
    main()
