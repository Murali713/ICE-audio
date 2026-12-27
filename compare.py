"""Step 2. Compare our method with the published ones on the same clips, under the same rules.

    python compare.py tune   --work work      # development days: pick each comparison method's best settings
    python compare.py test   --work work      # test days: run everything once with the settings frozen
    python report.py --work work              # tables

Fairness rules
  * every method gets the same clips, the same reference days, the same +-3 s rule and the same mask for repeated hours
  * each comparison method gets its best window and matching rule, chosen on development days for each clip length
  * recorder clock values are learned from development recordings of other days only
  * the match decision of every method may use the same rival days
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):   # one thread per worker process
    os.environ.setdefault(_v, "1")

import argparse
import hashlib
import itertools
import json
from multiprocessing import Pool

import numpy as np
import pandas as pd

from baselines import awhr as zuo
from baselines import estimators as est
from baselines.matchers import RULES, match, reference_track
from implied_clock import Clip, ImpliedClock, Reference
from implied_clock.signals import FB

LENGTHS, PER_RECORDING, WINDOWS, TOL = (30, 60, 120), 2, (8, 16, 32), 3
RFA_WINDOWS = (2000, 4000, 6000)
RECENT = [*est.NEW, 'DeepENF 2025', 'AWHR 2025']
W = None


def base(m):
    """Method without its setting or form: 'LAD 2024 (filter 1600) | CC | 16' is 'LAD 2024'."""
    return m.split(" | ")[0].split(" (")[0]


class Work:
    def __init__(s, path):
        s.path = path
        s.T = pd.read_csv(f"{path}/recordings.csv", keep_default_na=False).set_index("recording")
        s.split = json.load(open(f"{path}/split.json"))
        s._p, s._r = {}, {}

    def phase(s, day):
        if day not in s._p:
            if len(s._p) > 24:
                s._p.pop(next(iter(s._p)))
            s._p[day] = np.load(f"{s.path}/day_{day}.npy")
        return s._p[day]

    def mask(s, day, n):
        b = s.split["repeated_minutes"][day]
        if not b:
            return np.ones(n, bool)
        ok = np.ones(n // 60 + 3, bool)
        ok[b] = False
        m = np.arange(n) // 60
        return ok[m] & ok[m + 1]

    def track(s, day, w):
        if (day, w) not in s._r:
            s._r[(day, w)] = reference_track(s.phase(day), w)
        return s._r[(day, w)]

    def reference(s, day):
        p = s.phase(day)
        return Reference(p, s.mask(day, len(p) // FB + 1))

    def recordings(s, day):
        return s.T.index[(s.T.day == day) & s.T.use.astype(str).eq("True")].tolist()

    def clocks(s, day):
        """Clock offsets of development recordings made on other days (of all other days where a dataset has no development part)."""
        q = s.T[((s.T.set == "dev") | (len(s.split["dev"]) == 0)) & (s.T.day != day) & s.T.listed.astype(str).eq("True")]
        return q.clock_ppm.values

    def clips(s, i, sec):
        free = s.T.seconds[i] - 10 - sec
        u = free / PER_RECORDING
        r = np.random.default_rng(9000 + i * 7 + sec)
        return [int((5 + q * u + r.uniform(0, max(u - sec, 0) if u > sec else 0)) * FB) for q in range(PER_RECORDING)]

    def start(s, i, k):
        return s.T.start_authors[i] + s.T.offset[i] + k / FB

    def periods(s, which, day):
        """Claimed days (true one and two wrong ones) and rival days for the decision."""
        L = s.split[which]
        a = L.index(day)
        wrong = [L[(a + w) % len(L)] for w in (3, 7)]
        rivals = [d for d in (s.split["dev"] or L[a + 1:] + L[:a]) if d != day and d not in wrong][:8]
        return [("true", day)] + [("wrong", d) for d in wrong] + [("rival", d) for d in rivals]


def tracks(z, a800, sec, wanted=None):
    """All comparison estimators: yields (name, window, track, confidence, valid)."""
    net = globals().get("NET")
    for w in WINDOWS:
        if w > sec * .6:
            continue
        need = None if wanted is None else {n for n, ww in wanted if ww == w}
        if need is not None and not need:
            continue
        o = est.published(z, w, need and need | {'Single tone'})
        if need is None or any(n.startswith("Strengthened") for n in need):
            o.update(est.strengthened(z, w))
        if w == 16 and net is not None and (need is None or 'DeepENF 2025' in need):
            o['DeepENF 2025'] = (net(z[1]), o['Single tone'][1])
        for n, (f, c, *ok) in o.items():
            if need is None or n in need:
                yield n, w, f, c, ok[0] if ok else None
        if w < 32 and (need is None or any(n.startswith(('AWHR', 'ANCC', 'RFA')) for n in need)):
            f, ok, F, Q = zuo.awhr(a800, win=w)
            yield 'AWHR 2025', w, f, ok * 1., ok
            f, ok = zuo.ancc(F, Q)
            yield 'ANCC 2021', w, f, ok * 1., ok
            for tau in RFA_WINDOWS:
                if tau < len(a800) // 3 and (need is None or f'RFA 2020 ({tau})' in need):
                    f = zuo.rfa(a800, tau, win=w)
                    yield f'RFA 2020 ({tau})', w, f, np.ones(len(f)), None


def best(y, guard=20):
    j = int(y.argmax())
    o = y.copy()
    o[max(0, j - guard): j + guard + 1] = -1e30
    return j, float(y[j]), float(o.max())


def job(a):
    """One recording. mode 'tune': comparison methods, all settings, true day only. mode 'full': frozen settings, all periods;
    mode 'time': frozen settings, true day only, our method with known recorder type."""
    work, which, i, mode, picks, ours, only = a
    global W
    if W is None or W.path != work:
        W = Work(work)
        if os.environ.get("DEEPENF_SRC") and os.path.exists(f"{work}/deepenf.pt"):
            from baselines.deepenf import DeepENF
            globals()["NET"] = DeepENF(f"{work}/deepenf.pt")
    day = W.T.day[i]
    Z, A = np.load(f"{work}/rec_{i:03d}.npy"), np.load(f"{work}/a800_{i:03d}.npy")
    P = W.periods(which, day) if mode == "full" else [("true", day)]
    clocks, rows = W.clocks(day), []
    cuts = [(sec, q, k) for sec in LENGTHS for q, k in enumerate(W.clips(i, sec))]

    def add(name, tag, d, sec, q, k, j, s, s2, **kw):
        rows.append(dict(recording=i, day=day, period=tag, against=d, seconds=sec, clip=q, method=name, score=s, runner_up=s2,
                         time=j, error=j - W.start(i, k) if tag == "true" else np.nan, **kw))

    for sec, q, k in cuts:
        z, a8 = Z[:, k: k + sec * FB], A[k * 200: (k + sec * FB) * 200]
        want = None if mode == "tune" else [tuple(c.split(" | ")) for c in picks[str(sec)]]
        rule = None if want is None else {}
        if want is not None:
            for n, m, w in want:
                rule.setdefault((n, int(w)), []).append(m)
        if only in ("ours", "unknown"):
            break
        for n, w, f, c, ok in tracks(z, a8, sec, rule):
            if only == "control" and not n.startswith("Strengthened"):
                continue
            if rule is not None and (n, w) not in rule:
                continue
            for tag, d in P:
                o = match(f, c, W.track(d, w), ok, clocks if n.startswith("Strengthened") else None, None if rule is None else rule[(n, w)], lambda v: W.track(d, v))
                names = rule[(n, w)] if rule is not None else RULES if o is None else list(o)
                for m in names:
                    if o is None:
                        add(f"{n} | {m} | {w}", tag, d, sec, q, k, -1e9, -1e30, -1e30)
                        continue
                    y = np.where(W.mask(d, len(o[m])), o[m], -1e30)
                    add(f"{n} | {m} | {w}", tag, d, sec, q, k, *best(y))
    if ours:
        models = {"Ours": ImpliedClock(clocks=clocks), "Ours, unknown recorder": ImpliedClock()}
        if mode == "time":
            models.pop("Ours, unknown recorder")
        if only == "unknown":
            models.pop("Ours")
        for tag, d in P:
            R = W.reference(d)
            for name, M in models.items():
                if name != "Ours" and tag != "true" and only != "unknown":
                    continue
                for sec, q, k in cuts:
                    r = M.locate(Clip(Z[:, k: k + sec * FB]), R)
                    more = dict(ppm=r["ppm"], probability=r["probability"], day_mean=r["day"])
                    if (name == "Ours" or only == "unknown") and mode == "full":
                        more.update(M.day_evidence(Clip(Z[:, k: k + sec * FB]), R, r))
                    add(name, tag, d, sec, q, k, r["time"], r["evidence"], r["runner_up"], **more)
    return rows


def run(work, which, mode, picks, ours, jobs, only):
    w = Work(work)
    todo = [(work, which, i, mode, picks, ours, only) for d in w.split[which] for i in w.recordings(d)]
    with Pool(jobs) as p:
        out = list(itertools.chain.from_iterable(p.imap(job, todo, chunksize=2)))
    return pd.DataFrame(out)


def pick(D, without=None):
    """For each method and clip length: the setting with most correct times on development days (ties: listed first).
    without: a matching rule that is left out."""
    if without:
        D = D[~D.method.str.contains(without, regex=False)]
    D = D.assign(ok=D.error.abs() <= TOL, base=D.method.map(base))
    out = {}
    for sec, g in D.groupby("seconds"):
        m = g.groupby(["base", "method"], sort=False).ok.sum().reset_index()
        out[str(sec)] = m.loc[m.groupby("base", sort=False).ok.idxmax()].method.tolist()
    return out


def changed(path, picks, column="method"):
    """Settings that the saved file does not hold yet."""
    D = pd.read_csv(path, usecols=["seconds", column]).drop_duplicates()
    have = set(zip(D.seconds.astype(str), D[column]))
    return {s: [m for m in v if (s, m) not in have] for s, v in picks.items()}


def replace(path, D, picks):
    """Saved rows, with those of the methods in `picks` replaced by D."""
    gone, old = {(s, base(m)) for s, v in picks.items() for m in v}, pd.read_csv(path)
    return pd.concat([old[[(str(s), base(m)) not in gone for s, m in zip(old.seconds, old.method)]], D], ignore_index=True)


def train_deepenf(work):
    from baselines.deepenf import train
    w, items = Work(work), []
    for d in w.split["dev"]:
        r = w.track(d, 16)
        for i in w.recordings(d):
            items.append((np.load(f"{work}/rec_{i:03d}.npy")[1], r[int(round(w.T.start_authors[i] + w.T.offset[i])):], d))
    print("DeepENF validation error, mHz:", 1e3 * train(items, f"{work}/deepenf.pt"))


def main():
    a = argparse.ArgumentParser()
    a.add_argument("step", choices=["deepenf", "tune", "dev", "test"])
    a.add_argument("--work", default="work")
    a.add_argument("--jobs", type=int, default=os.cpu_count())
    a.add_argument("--settings", help="settings.json from another dataset's development days (needed for ENF-NAH)")
    a.add_argument("--only", choices=["all", "ours", "unknown", "published", "control", "changed"], default="all",
                   help="recompute one group and keep the other rows of the saved file; changed: compared methods whose setting in settings.json is not in the file yet")
    a = a.parse_args()
    if a.step == "deepenf":
        return train_deepenf(a.work)
    group = lambda m: np.where(m.str.startswith("Ours"), "ours", np.where(m.str.startswith("Strengthened"), "control", "published"))
    path = f"{a.work}/{a.step}.csv.gz"

    def save(D):
        if a.only == "unknown":                      # our method without known clocks, on all periods
            old = pd.read_csv(path)
            D = pd.concat([old[old.method != "Ours, unknown recorder"], D], ignore_index=True)
        elif a.only == "changed":
            D = replace(path, D, picks)
        elif a.only != "all":
            D = D[group(D.method) == a.only]
            old = pd.read_csv(path)
            D = pd.concat([old[group(old.method) != a.only], D], ignore_index=True)
        D.to_csv(path, index=False)
        return D

    if a.step == "tune":
        D = save(run(a.work, "dev", "tune", None, False, a.jobs, a.only))
        json.dump(pick(D), open(f"{a.work}/settings.json", "w"), indent=1)
        return print(open(f"{a.work}/settings.json").read())
    s = open(a.settings or f"{a.work}/settings.json").read()
    picks = json.loads(s)
    if a.only == "changed":
        picks = changed(path, picks)
        print({k: v for k, v in picks.items() if v}, flush=True)
    save(run(a.work, a.step, "full", picks, a.only in ("all", "ours", "unknown"), a.jobs, a.only))
    print(a.step, "done; settings", hashlib.sha256(s.encode()).hexdigest()[:12])


if __name__ == "__main__":
    main()
