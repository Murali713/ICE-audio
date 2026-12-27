"""What each part of our method is worth: change one part, keep everything else.

    python ablation.py --work work --out results

    python ablation.py --work work --homes work_homes --noise        # probability of the time with a known noise level, test C

Step 1 (finding the time) is searched again for every variant, on the same clips and days as compare.py.
Step 2 (yes or no) needs no new search: it uses the saved outputs of compare.py and homes_compare.py.
"""
import argparse
import itertools
import json
import os
from multiprocessing import Pool

import numpy as np
import pandas as pd
from scipy.special import logsumexp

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


class KnownNoise(ImpliedClock):
    """The noise level measured next to each harmonic is taken as exact."""
    def gain_table(self, x, s, energy, samples):
        a = self.rho * np.asarray(s)[:, None]
        return logsumexp((a / (1 + a))[:, None] * (x ** 2)[:, :, None] - np.log1p(a)[:, None], axis=2) - np.log(len(self.rho))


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
    "Clock may jump every 3 s": lambda c: JumpingClock(clocks=c),
    "Clock assumed perfect": lambda c: NoClock(),
    "Second harmonic only": lambda c: ImpliedClock(harmonics=(2,), clocks=c),
    "Harmonics to the 10th only": lambda c: ImpliedClock(harmonics=[h for h in HUM if h <= 10], clocks=c),
    "Noise level taken as known": lambda c: KnownNoise(clocks=c),
    "Same noise everywhere": lambda c: FlatNoise(clocks=c),
    "Noise constant over the clip": lambda c: ImpliedClock(pool=1.0, clocks=c),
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
                rows.append(dict(set=which, recording=i, day=day, period="true", seconds=sec, clip=q, method=name, name=name, time=r["time"], error=r["time"] - W.start(i, k), probability=r["probability"]))
    return rows


def noise_job(a):
    """Test C with a noise level that is taken as known."""
    import homes_compare as H
    from implied_clock import Reference
    homes, r, d, h, clocks = a
    q, ref, rows = H.source(homes, r, d, h), Reference(np.load(f"{homes}/day_{d}.npy")), []
    begin, M = H.nominal(r, h) + json.load(open(f"{homes}/true_start.json"))[H.key(r, d, h)], KnownNoise(clocks=clocks)
    for sec in H.LENGTHS:
        for n, k in enumerate(H.clips(q["ok"], sec, r, d, False, None if h == H.hour(r) else h)):
            e = M.locate(Clip(q["z"][:, k: k + sec * FB]), ref)
            rows.append(dict(recorder=r, day=d, hour=h, seconds=sec, clip=n, method="Noise level taken as known", error=e["time"] - begin - k / FB, probability=e["probability"]))
    return rows


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--work", default="work")
    a.add_argument("--out", default="results")
    a.add_argument("--jobs", type=int, default=os.cpu_count())
    a.add_argument("--sets", nargs="*", default=["test"])
    a.add_argument("--homes", help="folder with the scores of the homes, for the decision in test C")
    a.add_argument("--saved", action="store_true", help="only make the tables again from ablation.csv.gz")
    a.add_argument("--noise", action="store_true", help="only score test C with a known noise level")
    a = a.parse_args()
    if a.noise:
        from homes_compare import recordings
        clocks = list(json.load(open(f"{a.homes}/clocks.json")).values())
        with Pool(a.jobs) as p:
            D = pd.DataFrame(itertools.chain.from_iterable(p.imap(noise_job, [(a.homes, *q, clocks) for q in recordings("test3", a.homes)])))
        return D.to_csv(f"{a.homes}/noise_test3.csv.gz", index=False)
    from report import decisions, load, paired, rates, times
    from homes_report import read
    path = f"{a.work}/ablation.csv.gz"
    if not a.saved:
        w = Work(a.work)
        todo = [(a.work, i, s) for s in a.sets for d in w.split[s] for i in w.recordings(d)]
        with Pool(a.jobs) as p:
            pd.DataFrame(itertools.chain.from_iterable(p.imap(job, todo))).to_csv(path, index=False)
    full = {"dev": "dev", "test": "test"}                                # the complete method was scored by compare.py on the same clips
    own = [times(load(f"{a.work}/{f}.csv.gz")).query("name in ['Ours', 'Ours, unknown recorder']").assign(set=s) for s, f in full.items() if s in a.sets]
    D = pd.concat([pd.read_csv(path), *own], ignore_index=True)
    D["name"] = D.name.replace({"Ours": "Full method", "Ours, unknown recorder": "Recorder unknown"})
    D["ok"] = D.error.abs() <= TOL
    rows = []
    for (s, sec), g in D.groupby(["set", "seconds"]):
        for n in ("Full method", *VARIANTS, "Recorder unknown"):
            r = dict(set=s, seconds=sec, variant=n, correct_pct=100 * g[g.name == n].ok.mean())
            if n != "Full method":
                x = paired(g, "Full method", n)
                r.update(loss=x[0], low=x[1], high=x[2], recordings_better=x[3], recordings_worse=x[4], p=x[5])
            rows.append(r)
    T = pd.DataFrame(rows).round({"correct_pct": 1, "loss": 1, "low": 1, "high": 1, "p": 4})
    T.to_csv(f"{a.out}/ablation_time.csv", index=False)
    print(T.to_string(index=False))
    if a.homes and os.path.exists(f"{a.homes}/noise_test3.csv.gz"):
        q = [read(a.homes, "test3").query("name == 'Ours'"), pd.read_csv(f"{a.homes}/noise_test3.csv.gz")]
        P = pd.DataFrame([dict(variant=n, seconds=s, clips=len(g), correct_pct=100 * (g.error.abs() <= TOL).mean(), sure_pct=100 * (g.probability >= .95).mean(),
                               correct_of_sure_pct=100 * (g[g.probability >= .95].error.abs() <= TOL).mean())
                          for n, d in zip(("Full method", "Noise level taken as known"), q) for s, g in [("all", d), *d.groupby("seconds")]]).round(1)
        P.to_csv(f"{a.out}/ablation_noise.csv", index=False)
        print(P.to_string(index=False))
    rows = []
    for grid, f in (("China, development", "dev"), ("China, test", "test"), ("Homes, test C", "homes")):
        if f == "homes" and not a.homes:
            continue
        q = decisions(read(a.homes, "test3", True) if f == "homes" else load(f"{a.work}/{f}.csv.gz"))
        q = q[q.name == "Ours"]
        for sec, g in q.groupby("seconds"):
            for s, label in (("clock", "Full ratio"), ("rivals", "Rival days only"), ("implied", "Implied clock only"), ("raw", "Evidence only")):
                rows.append(dict(grid=grid, seconds=sec, score=label, auc=rates(g, s)["auc"], **{f"accepted_at_{int(100 * v)}pct": rates(g, s, far=v)["accept"] for v in (.05, .01)}))
    M = pd.DataFrame(rows).round(3)
    M.to_csv(f"{a.out}/ablation_match.csv", index=False)
    print(M.to_string(index=False))


if __name__ == "__main__":
    main()
