"""Second dataset, steps 2-4: true starts, tuning on development homes, one scoring of the test homes (see docs/homes_protocol.md)."""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import argparse
import itertools
import json
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd

import compare as C
from baselines import awhr, estimators
from baselines.matchers import RULES, match, reference_track
from implied_clock import Clip, ImpliedClock, Reference

FB, TOL, PER = 4, 3, 4
LENGTHS = (30, 60, 120, 300)
DAYS = [f"202311{d}" for d in range(16, 23)]
OTHER = [f"202311{d:02d}" for d in range(6, 16)]          # ten days before the recordings, for the decision: two wrong and eight rival days
DEV, TEST = range(1, 7), range(7, 15)
C.WINDOWS = (8, 16, 32, 64)            # 64 s added: faint hum favours long windows
estimators.NAMES = sorted({n for w in C.WINDOWS for n in estimators.published(np.ones((30, 280), complex), w, "names")})


def set_limits(homes):
    """Limits of two published methods raised to what this grid does (rule of second_grid.py), from the logs of all days."""
    f = [reference_track(np.load(f"{homes}/day_{d}.npy"), 16) for d in DAYS]
    d, v = np.quantile(np.abs(np.concatenate(f)), 0.9998), np.quantile(np.concatenate([np.abs(np.diff(x)) for x in f]), 0.999)
    awhr.T0, awhr.T1 = float(max(0.057, d)), float(max(0.005, v))
    estimators.LIMITS[:] = [float(max(0.1, 1.5 * d)), float(max(0.0075, 1.5 * v))]


def hour(r):
    return "063000" if r in (3, 4) else "070000"


def nominal(r, h=None):
    """File name (local time) in UTC seconds of the day."""
    h = h or hour(r)
    return (int(h[:2]) - 1) * 3600 + int(h[2:4]) * 60


def recordings(which, homes):
    """(recorder, day, hour) of a set. test2: second and last recording of each day of the test recorders. test3: two random daytime
    recordings of each day."""
    if which in ("test2", "test3"):
        return [(int(k[:2]), k[3:11], k[12:18]) for k in json.load(open(f"{homes}/{which}.json"))]
    return [(r, d, hour(r)) for d in DAYS for r in (DEV if which == "dev" else TEST)]


def source(homes, r, d, h):
    """File with the basebands: bb/ for the first recording of a day, t2/ for the others."""
    return np.load(f"{homes}/{'bb' if h == hour(r) else 't2'}/{r:02d}_{d}_{h}.npz")


def key(r, d, h):
    return f"{r:02d}_{d}" + ("" if h == hour(r) else f"_{h}")


def clips(ok, sec, r, d, tune=False, h=None):
    """Places of the clips. Tuning tries some 200 settings per clip, so it uses the second and fourth of the same clips."""
    c, m = np.r_[0, np.cumsum(~ok)], sec * FB
    can = np.array([k for k in range(20, len(ok) - m - 20, FB) if c[k + m] == c[k]])
    g = np.random.default_rng([r, int(d), sec, 7] + ([int(h)] if h else []))
    k = [int(g.choice(a)) for a in np.array_split(can, PER) if len(a)]
    return k[1::2] if tune and len(k) > 1 else k


def job(a):
    work, homes, r, d, h, step, picks, clocks, decide = a
    if step in ("tune", "published") and not hasattr(C, "NET"):
        from baselines.deepenf import DeepENF
        C.NET = DeepENF(f"{homes}/deepenf.pt")                           # retrained with the development homes, see train()
        set_limits(homes)
    q = source(homes, r, d, h)
    z, ok = q["z"], q["ok"]
    a8 = awhr.to_800(q["a800"], 800) if step in ("tune", "published") else None         # same 60-390 Hz band-pass as in the first dataset
    days = [("true", d)] + ([("wrong", x) for x in OTHER[:2]] + [("rival", x) for x in OTHER[2:]] if decide else [])
    phase = {x: np.load(f"{homes}/day_{x}.npy") for _, x in days}
    begin = nominal(r, h) + json.load(open(f"{homes}/true_start.json"))[key(r, d, h)]
    refs, tr, rows = {x: Reference(p) for x, p in phase.items()}, {}, []

    def track(x, w):
        if (x, w) not in tr:
            tr[x, w] = reference_track(phase[x], w)
        return tr[x, w]

    def add(tag, x, sec, n, name, j, t, s, s2, **more):
        rows.append(dict(recorder=r, day=d, hour=h, seconds=sec, clip=n, period=tag, against=x, method=name, error=j - t if tag == "true" else np.nan, score=s, runner_up=s2, **more))

    fewer, h_ = step == "tune" or decide, None if h == hour(r) else h
    cuts = [(sec, n, k) for sec in LENGTHS if not decide or sec in (60, 120) for n, k in enumerate(clips(ok, sec, r, d, fewer, h_))]     # decision: 60 and 120 s
    if step in ("ours", "unknown"):
        name = {"ours": "Ours", "unknown": "Ours, unknown recorder"}[step]
        M = ImpliedClock(clocks=None if step == "unknown" else clocks)
        for tag, x in days:
            for sec, n, k in cuts:
                if step == "unknown" and sec > 120:                      # slow: 240 ppm x 24 h
                    continue
                clip = Clip(z[:, k:k + sec * FB])
                e = M.locate(clip, refs[x])
                more = M.day_evidence(clip, refs[x], e) if decide else {}
                add(tag, x, sec, n, name, e["time"], begin + k / FB, e["evidence"], e["runner_up"], ppm=e["ppm"], probability=e["probability"], day_mean=e["day"], **more)
        return rows
    for sec, n_, k in cuts:
        m, t = sec * FB, begin + k / FB
        want = None
        if picks:
            want = {}
            for y in picks[str(sec)]:
                n, mm, w = y.split(" | ")
                want.setdefault((n, int(w)), []).append(mm)
        for n, w, f, c, okk in C.tracks(z[:, k:k + m], a8[k * 200:(k + m) * 200], sec, want):
            if want is not None and (n, w) not in want:
                continue
            for tag, x in days:
                o = match(f, c, track(x, w), okk, clocks if n.startswith("Strengthened") else None, want and want[(n, w)], lambda v: track(x, v))
                for mm in (want[(n, w)] if want else RULES if o is None else o):
                    add(tag, x, sec, n_, f"{n} | {mm} | {w}", *((np.nan, t, -1e30, -1e30) if o is None else (lambda y: (y[0], t, y[1], y[2]))(C.best(o[mm]))))
    return rows


def train(work, homes):
    """DeepENF: the first dataset's development recordings plus the development homes; its last four days (homes) stop the training."""
    from baselines.deepenf import train as fit
    w, items, start = C.Work(work), [], json.load(open(f"{homes}/true_start.json"))
    for d in w.split["dev"]:
        f = w.track(d, 16)
        for i in w.recordings(d):
            items.append((np.load(f"{work}/rec_{i:03d}.npy")[1], f[int(round(w.T.start_authors[i] + w.T.offset[i])):], d))
    for d in DAYS:
        p = np.load(f"{homes}/day_{d}.npy")
        for r in DEV:
            q = np.load(f"{homes}/bb/{r:02d}_{d}_{hour(r)}.npz")
            z, ok, a = q["z"][1], q["ok"], int(round((nominal(r) + start[f"{r:02d}_{d}"]) * FB))
            for k in range(0, len(z) - 1200 + 1, 1200):                   # 5-minute pieces without removed speech
                if ok[k:k + 1200].all():
                    items.append((z[k:k + 1200], reference_track(p[a + k:a + k + 1200], 16), d))
    print("DeepENF validation error, mHz:", 1e3 * fit(items, f"{homes}/deepenf.pt", minutes=40), flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("step", choices=["ours", "unknown", "deepenf", "tune", "published"])
    p.add_argument("--set", choices=["dev", "test", "test2", "test3"], default="dev")
    p.add_argument("--work", default="work")
    p.add_argument("--homes", required=True)
    p.add_argument("--decide", action="store_true", help="also ten other days of the log, for the decision on a claimed day (60 and 120 s)")
    p.add_argument("--changed", action="store_true", help="published: recompute the methods with a new setting only and keep the other rows of the saved file")
    p.add_argument("--jobs", type=int, default=2)
    a = p.parse_args()
    if a.step == "deepenf":
        return train(a.work, a.homes)
    clk = json.load(open(f"{a.homes}/clocks.json"))                     # ppm of development recorders
    picks = json.load(open(f"{a.homes}/settings.json")) if a.step == "published" else None
    if picks and a.decide:                                              # the share of the bitwise similarity saturates: second setting without it
        other = C.pick(pd.read_csv(f"{a.homes}/tune_dev.csv.gz"), without="bitwise 2017")
        picks = {s: v + [m for m in other[s] if m not in v] for s, v in picks.items() if s in ("60", "120")}
    path = f"{a.homes}/{a.step}_{a.set}{'_decide' if a.decide else ''}.csv.gz"
    if a.changed:
        picks = C.changed(path, picks)
        print({k: v for k, v in picks.items() if v}, flush=True)
    todo = []
    for r, d, h in recordings(a.set, a.homes):
        home = (r - 1) // 2                                              # development recorders never see their own home's clocks
        todo.append((a.work, a.homes, r, d, h, a.step, picks, [v for k, v in clk.items() if (int(k) - 1) // 2 != home], a.decide))
    out, t = [], time.time()
    with Pool(a.jobs) as pool:
        for i, x in enumerate(pool.imap(job, todo)):
            out += x
            print(i + 1, len(todo), round(time.time() - t), flush=True)
    D = pd.DataFrame(out)
    if a.changed:
        D = pd.concat([pd.read_csv(path), D], ignore_index=True) if a.decide else C.replace(path, D, picks)
    D.to_csv(f"{a.homes}/{a.step}_{a.set}{'_decide' if a.decide else ''}.csv.gz", index=False)
    if a.step == "tune":
        json.dump(C.pick(D), open(f"{a.homes}/settings.json", "w"), indent=1)
    print("done", flush=True)


if __name__ == "__main__":
    main()
