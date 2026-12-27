"""Second power grid: the US Western grid's real waveform carried by real recordings.

    git clone https://github.com/jp3141/60Hz        # MIT licence; GPS-timed count of every mains cycle, Phoenix, 2022
    python second_grid.py --work work --log "60Hz/60 Hz Feb-Mar 2022.log.zip" --settings work/settings.json
    python second_grid.py --work work --log ... --settings ... --full      # adds wrong and rival days for the match decision

European grids (KIT/OSF power grid frequency data base, Jumar et al. 2020, https://osf.io/by5hu, FrequencyData folders):

    python second_grid.py --work work --log FR01.zip --settings work/settings.json     # also RU01.zip, SE01.zip

FR01 is the hardest case: the clip carries the waveform measured in Lauris, France, and the reference is the one measured at
the same time in Karlsruhe, Germany. For RU01 and SE01 clip and reference come from the same instrument. These files hold one
mean frequency per second. Clips are drawn only from good-quality seconds within +-0.1 Hz of nominal, the band that the
published methods search.

No other free dataset was found that pairs everyday audio with long mains references. This test therefore keeps the real
ENF-WHU test recordings (their noise, hum strengths, fading and recorder clocks) and replaces only the grid's waveform inside
their hum: the Wuhan phase at the true time is taken out of each harmonic, and the phase deviation of the US grid at a random
time of a random day is put in. It tests a second grid, not second recorders or rooms.
The log has one phase value every 5 s (joined by a cubic spline), so faster grid motion is missing for every method.
Nothing is tuned here.
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import itertools
import json
import zipfile
from multiprocessing import Pool

import numpy as np
import pandas as pd
import scipy.fft as sf
from scipy.interpolate import CubicSpline

import compare as C
from baselines.matchers import match, reference_track
from implied_clock import Clip, ImpliedClock, Reference
from implied_clock.signals import FB, HARMONICS

G = None


def read_log(path):
    """Unbroken 24 h stretches of phase deviation (radians at the fundamental, FB samples per second)."""
    z = zipfile.ZipFile(path)
    T, N, runs, t, last = [], [], [], 0.0, None
    for line in z.open(next(n for n in z.namelist() if n.endswith(".log"))):
        q = line.decode(errors="replace").split(",")
        try:
            ticks, cycles, clock, total = int(q[1]), int(q[2]), int(q[4]), int(q[5])
        except (ValueError, IndexError):
            continue
        dt = ticks / clock
        if last is None or total != last + cycles or not 0 < dt < 30 or abs(cycles / dt - 60) > 0.3:     # counter restarted, or a gap
            if len(T) > 1:
                runs.append((np.array(T), np.array(N)))
            T, N, t = [0.0], [0], 0.0
        else:
            t += dt
            T.append(t)
            N.append(N[-1] + cycles)
        last = total
    runs.append((np.array(T), np.array(N)))
    days = []
    for T, N in runs:
        dev = 2 * np.pi * (N - 60 * T)
        for d in range(int(T[-1] // 86400)):
            i = slice(max(0, np.searchsorted(T, d * 86400) - 5), np.searchsorted(T, (d + 1) * 86400) + 6)
            days.append(CubicSpline(T[i], dev[i])(d * 86400 + np.arange(86400 * FB) / FB))
    return days


def read_kit(path):
    """Days of a KIT frequency file: (reference phase, source phase, usable reference seconds, usable source seconds)."""
    z = zipfile.ZipFile(path)
    D = pd.read_csv(z.open(next(n for n in z.namelist() if n.endswith(".csv"))), sep=";")
    f = [c for c in D.columns if c.startswith("f50")]
    own, other = f[0], f[1]
    ref = other if own == "f50_FR" else own                   # France and Karlsruhe share one grid; the others do not
    good = lambda c: (D[c.replace("f50", "QI")].eq(0) & D[c].notna()).values
    phase = lambda c: np.r_[0, np.cumsum(D[c].where(good(c)).interpolate(limit_direction="both").values * 1e-3 * 2 * np.pi)]
    P = {c: phase(c) for c in (own, ref)}
    first = int(np.flatnonzero(D[own].notna())[0])
    last = int(np.flatnonzero(D[own].notna())[-1])
    begin = 0 if ref != own else first
    stop = len(D) if ref != own else last
    if ref == own and "RU" in own:                            # whole calendar days
        begin += int(-begin % 86400)
    t, days = np.arange(86400 * FB) / FB, []
    for b in range(begin, stop - 86400 + 1, 86400):
        i = np.arange(max(0, b - 5), min(len(D), b + 86400 + 5) + 1)
        days.append((*(CubicSpline(i, P[c][i])(b + t) for c in (ref, own)), good(ref)[b: b + 86400], (good(own) & (D[own].abs() < 100).values)[b: b + 86400]))
    return days


class Mains:
    def __init__(s, path):
        s._t = {}
        if os.path.basename(path)[:4] in ("FR01", "RU01", "SE01"):
            s.days, s.source, s.ok_ref, s.ok_src = (list(q) for q in zip(*read_kit(path)))
        else:
            s.days = s.source = read_log(path)
            s.ok_ref = s.ok_src = [np.ones(86400, bool)] * len(s.days)

    def set_limits(s):
        """Two published methods reject samples that the grid cannot produce, with limits read from the log of the Wuhan grid (16 s
        windows, 1 s steps). Those limits cover 99.98 % of its deviations and 99.9 % of its steps. Where another grid moves more,
        they are raised to the same shares of its own log. They are never lowered."""
        from baselines import awhr, estimators
        d, v = [], []
        for k in range(len(s.days)):
            f, ok = s.track(k, 16), s.starts(s.ok_ref[k], 17)
            n = min(len(f) - 1, len(ok))
            d.append(np.abs(f[:n][ok[:n]]))
            v.append(np.abs(np.diff(f)[:n][ok[:n]]))
        d, v = np.quantile(np.concatenate(d), 0.9998), np.quantile(np.concatenate(v), 0.999)
        awhr.T0, awhr.T1 = max(0.057, d), max(0.005, v)
        estimators.LIMITS[:] = [max(0.1, 1.5 * d), max(0.0075, 1.5 * v)]             # 50 % above the largest values, as published

    def starts(s, ok, sec):
        """Start seconds whose whole clip is usable."""
        c = np.r_[0, np.cumsum(~ok)]
        return c[sec:] == c[:-sec]

    def track(s, d, w):
        if (d, w) not in s._t:
            if len(s._t) > 200:
                s._t.pop(next(iter(s._t)))
            s._t[(d, w)] = reference_track(s.days[d], w)
        return s._t[(d, w)]


def audio(z, n):
    """Harmonics 2-7 of a baseband clip as 800 Hz audio."""
    m = z.shape[1]
    t = np.arange(n) / 800
    y = np.zeros(n)
    for h in range(2, 8):
        Z = sf.fft(z[h - 1])
        U = np.zeros(n, complex)
        U[: m // 2], U[-(m - m // 2):] = Z[: m // 2], Z[m // 2:]
        y += 2 * np.real(sf.ifft(U) * n / m * np.exp(2j * np.pi * 50 * h * t))
    return y


def job(a):
    global G
    work, log, picks, i, full, only = a
    if C.W is None:
        C.W = C.Work(work)
        if os.environ.get("DEEPENF_SRC") and os.path.exists(f"{work}/deepenf.pt"):
            from baselines.deepenf import DeepENF
            C.NET = DeepENF(f"{work}/deepenf.pt")
    if G is None:
        G = Mains(log)
        G.set_limits()
    W, rows = C.W, []
    day = W.T.day[i]
    Z, A, p = np.load(f"{work}/rec_{i:03d}.npy"), np.load(f"{work}/a800_{i:03d}.npy").astype(float), W.phase(day)
    clocks = W.clocks(day)
    for sec in C.LENGTHS:
        for q, k in enumerate(W.clips(i, sec)):
            m = sec * FB
            r = np.random.default_rng([i, sec, q, 2022])
            order = [int(d) for d in r.permutation(len(G.days))[:11]]
            free = {d: G.starts(G.ok_ref[d], sec) for d in order}
            P = [("true", order[0])] + ([("wrong", d) for d in order[1:3]] + [("rival", d) for d in order[3:]] if full else [])
            start = int(r.integers(0, 86400 - sec))
            can = np.flatnonzero(G.starts(G.ok_src[order[0]], sec) & free[order[0]])
            if start not in can:
                start = int(can[np.abs(can - start).argmin()])
            old = int(round(W.start(i, k) * FB))
            turn = G.source[order[0]][start * FB: start * FB + m] - p[old: old + m]
            z0 = Z[:, k: k + m]
            z = (z0 * np.exp(1j * HARMONICS[:, None] * (turn - turn[0]))).astype(np.complex64)
            a8 = A[k * 200: (k + m) * 200]
            y0, y1 = audio(z0, len(a8)), audio(z, len(a8))
            a8 = a8 + (a8 @ y0) / (y0 @ y0) * (y1 - y0)

            def add(name, tag, d, j, s1, s2, **kw):
                rows.append(dict(recording=i, day=day, period=tag, against=d, seconds=sec, clip=q, method=name, score=s1, runner_up=s2, time=j,
                                 error=j - start if tag == "true" else np.nan, **kw))

            want = {}
            for x in picks[str(sec)]:
                n, mm, w = x.split(" | ")
                want.setdefault((n, int(w)), []).append(mm)
            if only == "ours":
                want = {}
            for n, w, fr, conf, ok in C.tracks(z, a8, sec, want, only) if want else ():
                if (n, w) not in want:
                    continue
                for tag, d in P:
                    o = match(fr, conf, G.track(d, w), ok, clocks if n.startswith("Strengthened") else None, want[(n, w)], lambda v: G.track(d, v))
                    for mm in want[(n, w)]:
                        add(f"{n} | {mm} | {w}", tag, d, *((-10 ** 9, -1e30, -1e30) if o is None else C.best(np.where(free[d][: len(o[mm])], o[mm], -1e30))))
            clip = Clip(z)
            for tag, d in P if only != "new" else []:
                R = Reference(G.days[d], free[d])
                for name, M in (("Ours", ImpliedClock(clocks=clocks)), ("Ours, unknown recorder", ImpliedClock())):
                    if name != "Ours" and tag != "true":
                        continue
                    e = M.locate(clip, R)
                    more = M.free_clock(clip, R, e["time"], e["ppm"]) if name == "Ours" else {}
                    add(name, tag, d, e["time"], e["evidence"], e["runner_up"], ppm=e["ppm"], **more)
    return rows


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--work", default="work")
    a.add_argument("--log", required=True)
    a.add_argument("--settings")
    a.add_argument("--full", action="store_true", help="also wrong and rival days")
    a.add_argument("--only", choices=["all", "new", "ours"], default="all", help="recompute one group (new: all methods of estimators.py) and keep the other rows of the saved file")
    a.add_argument("--jobs", type=int, default=os.cpu_count())
    a = a.parse_args()
    picks = json.load(open(a.settings or f"{a.work}/settings.json"))
    if a.only == "new":
        picks = {s: [x for x in v if C.is_new(x)] for s, v in picks.items()}
    w = C.Work(a.work)
    todo = [(a.work, a.log, picks, i, a.full, a.only) for d in w.split["test"] for i in w.recordings(d)]
    with Pool(a.jobs) as pool:
        D = pd.DataFrame(itertools.chain.from_iterable(pool.imap(job, todo, chunksize=1)))
    name = os.path.basename(a.log)[:4] if a.log.endswith("01.zip") else "US"
    path = f"{a.work}/grid_{name}{'_full' if a.full else ''}.csv.gz"
    if a.only != "all":
        old = pd.read_csv(path)
        old["period"] = old.period.astype(str).str.lower()
        gone = old.method.str.startswith("Ours") if a.only == "ours" else (old.method.map(C.is_new) | old.method.str.startswith(("MUSIC", "Matrix pencil 2024")))
        D = pd.concat([old[~gone], D], ignore_index=True)
    D.to_csv(path, index=False)
    t = D[D.period == "true"].assign(ok=lambda x: 100. * (x.error.abs() <= C.TOL), method=lambda x: x.method.map(C.base))
    print(t.pivot_table(index="method", columns="seconds", values="ok").round(1).to_string())


if __name__ == "__main__":
    main()
