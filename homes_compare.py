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
from baselines.matchers import match, reference_track
from implied_clock import Clip, ImpliedClock, Reference
from implied_clock.signals import BEATS

FB, TOL, PER = 4, 3, 4
LENGTHS = (30, 60, 120, 300)
DAYS = [f"202311{d}" for d in range(16, 23)]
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
    """(recorder, day, hour) of a set. test2: second and last recording of each day of the test recorders."""
    if which == "test2":
        return [(int(k[:2]), k[3:11], k[12:18]) for k in json.load(open(f"{homes}/test2.json"))]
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
    work, homes, r, d, h, step, picks, clocks = a
    if step in ("tune", "published") and not hasattr(C, "NET"):
        from baselines.deepenf import DeepENF
        C.NET = DeepENF(f"{homes}/deepenf.pt")                           # retrained with the development homes, see train()
        set_limits(homes)
    q = source(homes, r, d, h)
    z, ok = q["z"], q["ok"]
    b = q["b"] if "b" in q.files else None
    a8 = awhr.to_800(q["a800"], 800) if step in ("tune", "published") else None         # same 60-390 Hz band-pass as in the first dataset
    p = np.load(f"{homes}/day_{d}.npy")
    begin = nominal(r, h) + json.load(open(f"{homes}/true_start.json"))[key(r, d, h)]
    R, tr, rows, MODEL = Reference(p), {}, [], None

    def track(w):
        if w not in tr:
            tr[w] = reference_track(p, w)
        return tr[w]

    for sec in LENGTHS:
        for n_, k in enumerate(clips(ok, sec, r, d, step == "tune", None if h == hour(r) else h)):
            m, t = sec * FB, begin + k / FB
            if step in ("ours", "unknown", "beats"):
                if step == "unknown" and sec > 120:                      # slow: 240 ppm x 24 h
                    continue
                name, M = {"ours": ("Ours (tones)", MODEL), "unknown": ("Ours, unknown recorder", MODEL), "beats": ("Ours", MODEL)}[step]
                if M is None:
                    M = MODEL = ImpliedClock(clocks=None if step == "unknown" else clocks)
                extra = (b[:, :, k:k + m].reshape(-1, m), np.tile(BEATS, len(b))) if step == "beats" and b is not None else ()
                e = M.locate(Clip(z[:, k:k + m], *extra), R)
                rows.append((r, d, h, sec, n_, name, e["time"] - t, e["ppm"], e["evidence"] - e["runner_up"]))
                continue
            want = None
            if picks:
                want = {}
                for x in picks[str(sec)]:
                    n, mm, w = x.split(" | ")
                    want.setdefault((n, int(w)), []).append(mm)
            for n, w, f, c, okk in C.tracks(z[:, k:k + m], a8[k * 200:(k + m) * 200], sec, want):
                if want is not None and (n, w) not in want:
                    continue
                o = match(f, c, track(w), okk, clocks if n.startswith("Strengthened") else None, want and want[(n, w)], lambda v: track(v))
                for mm in (want[(n, w)] if want else (["MSE", "offset-free MSE", "CC"] if o is None else o)):
                    rows.append((r, d, h, sec, n_, f"{n} | {mm} | {w}", np.nan if o is None else int(o[mm].argmax()) - t, 0.0, 0.0))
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
    p.add_argument("step", choices=["ours", "beats", "unknown", "deepenf", "tune", "published"])
    p.add_argument("--set", choices=["dev", "test", "test2"], default="dev")
    p.add_argument("--work", default="work")
    p.add_argument("--homes", required=True)
    p.add_argument("--jobs", type=int, default=2)
    a = p.parse_args()
    if a.step == "deepenf":
        return train(a.work, a.homes)
    clk = json.load(open(f"{a.homes}/clocks.json"))                     # ppm of development recorders
    picks = json.load(open(f"{a.homes}/settings.json")) if a.step == "published" else None
    todo = []
    for r, d, h in recordings(a.set, a.homes):
        home = (r - 1) // 2                                              # development recorders never see their own home's clocks
        todo.append((a.work, a.homes, r, d, h, a.step, picks, [v for k, v in clk.items() if (int(k) - 1) // 2 != home]))
    out, t = [], time.time()
    with Pool(a.jobs) as pool:
        for i, x in enumerate(pool.imap(job, todo)):
            out += x
            print(i + 1, len(todo), round(time.time() - t), flush=True)
    D = pd.DataFrame(out, columns="recorder day hour seconds clip method error ppm lead".split())
    D.to_csv(f"{a.homes}/{a.step}_{a.set}.csv.gz", index=False)
    if a.step == "tune":
        D = D.assign(ok=D.error.abs() <= TOL, base=D.method.map(C.base))
        s = {str(sec): (lambda m: m.loc[m.groupby("base", sort=False).ok.idxmax()].method.tolist())(
            g.groupby(["base", "method"], sort=False).ok.sum().reset_index()) for sec, g in D.groupby("seconds")}
        json.dump(s, open(f"{a.homes}/settings.json", "w"), indent=1)
    print("done", flush=True)


if __name__ == "__main__":
    main()
