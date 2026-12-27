"""Second dataset, step 1: grid phase of every day, true start of every recording, clocks of the development recorders.

    python homes_prepare.py --homes work_homes

No compared method is used here. Every recording is matched to the grid log over its full hour, within +-30 s of its file name.
"""
import argparse
import json
import os
import subprocess
from multiprocessing import Pool

import numpy as np
from scipy.interpolate import CubicSpline

from homes_compare import DAYS, DEV, FB, OTHER, hour, key, nominal, recordings, source

LOG = "https://www.energy-charts.info/charts/frequency/data/de/day_{}_{}_{}.json"      # Fraunhofer ISE, Freiburg, 1 s, UTC, CC BY 4.0
ALL_DAYS = [f"202311{d:02d}" for d in range(5, 24)]              # one day more on each side


def grid(homes):
    f = []
    for d in ALL_DAYS:
        path = f"{homes}/fr_{d}.json"
        if not os.path.exists(path):
            subprocess.run(["curl", "-sSf", "-m", "120", "-o", path, LOG.format(d[:4], d[4:6], d[6:])], check=True)
        x = np.array(json.load(open(path))[0]["data"], float)
        assert len(x) == 86400 and np.isfinite(x).mean() > 0.999, d
        x = np.interp(np.arange(86400), np.flatnonzero(np.isfinite(x)), x[np.isfinite(x)])                      # single missing seconds
        f.append(x)
    cs = CubicSpline(np.arange(86400 * len(f) + 1), np.r_[0, np.cumsum(np.concatenate(f) - 50) * 2 * np.pi])
    for d in OTHER + DAYS:
        a = ALL_DAYS.index(d) * 86400
        np.save(f"{homes}/day_{d}.npy", cs(a + np.arange(86400 * FB + 1) / FB) - cs(a))


def load(homes, r, d, h=None):
    q = source(homes, r, d, h or hour(r))
    return q["z"], q["ok"], np.load(f"{homes}/day_{d}.npy")


def flat(x, ok):
    """Limits loud bursts and blanks removed speech."""
    a = np.abs(x)
    x = x / np.maximum(a, np.median(a[a > 0]))
    x[~ok] = 0
    return x


def offset(a, span=30, step=0.25, piece=1200):
    homes, r, d, h0 = a
    z, ok, g = load(homes, r, d, h0)
    lags, n = np.arange(-span, span + step / 2, step), z.shape[1] // piece * piece
    total = np.zeros(len(lags))
    for h in range(2, 15, 2):
        x, k = flat(z[h - 1][:n].copy(), ok[:n]), int(np.ceil(h * 50 * 20e-6 * 2 * piece / FB)) + 1
        for j, l in enumerate(lags):
            i = int(round((nominal(r, h0) + l) * FB))
            F = np.abs(np.fft.fft((x * np.exp(-1j * h * g[i:i + n])).reshape(-1, piece), 2 * piece, axis=1)) ** 2
            total[j] += np.log1p(np.concatenate([F[:, :k + 1], F[:, -k:]], 1).max(1) / (np.median(F, 1) / 0.693 + 1e-9)).sum()
    j = total.argmax()
    o = total.copy()
    o[max(0, j - 12):j + 13] = -1
    return r, DAYS.index(d), float(lags[j]), float(total[j] - o.max())


def true_starts(homes, clear=8, jobs=2):
    with Pool(jobs) as p:
        R = p.map(offset, [(homes, r, d, hour(r)) for r in range(1, 15) for d in DAYS])
    row = lambda r, i: np.concatenate([np.eye(14)[r - 1], np.eye(14)[r - 1] * (i - 3), np.eye(7)[i]])
    X, y = np.array([row(r, i) for r, i, _, m in R if m >= clear]), np.array([o for *_, o, m in R if m >= clear])
    b = np.linalg.solve(X.T @ X + np.diag(np.r_[np.full(14, 1e-6), np.full(14, 0.05), np.full(7, 1e-4)]), X.T @ y)
    print(f"{len(y)} of {len(R)} recordings have a clear peak; clock-drift model fits them to {(y - X @ b).std():.2f} s (worst {abs(y - X @ b).max():.2f} s)")
    json.dump({f"{r:02d}_{DAYS[i]}": round(o if m >= clear else float(row(r, i) @ b), 2) for r, i, o, m in R}, open(f"{homes}/true_start.json", "w"))
    json.dump([dict(recorder=r, day=DAYS[i], offset=o, margin=m) for r, i, o, m in R], open(f"{homes}/offsets.json", "w"))


def other_hours(homes, which="test2", clear=8, jobs=2):
    """True starts of further recordings. Same rule: the full-hour peak where it is clear, otherwise the recorder's clock drift, here
    taken from its first recordings of all days (straight lines between them)."""
    start, L = json.load(open(f"{homes}/true_start.json")), recordings(which, homes)
    with Pool(jobs) as p:
        R = p.map(offset, [(homes, *x) for x in L])
    gap, out = [], {}
    for (r, d, h), (_, _, o, m) in zip(L, R):
        t = np.array([DAYS.index(x) * 86400 + nominal(r) for x in DAYS])
        y = np.array([start[f"{r:02d}_{x}"] for x in DAYS])
        now = DAYS.index(d) * 86400 + nominal(r, h)
        guess = np.interp(now, t, y) if now <= t[-1] else y[-1] + (y[-1] - y[0]) / (t[-1] - t[0]) * (now - t[-1])
        out[key(r, d, h)] = round(o if m >= clear else float(guess), 2)
        if m >= clear:
            gap.append(o - guess)
    print(f"{len(gap)} of {len(L)} further recordings have a clear peak; it lies {np.mean(gap):+.2f} s (sd {np.std(gap):.2f}, worst {np.abs(gap).max():.2f}) from the drift line")
    json.dump({**start, **out}, open(f"{homes}/true_start.json", "w"))


def clocks(homes, piece=2400):
    start, out, ppm = json.load(open(f"{homes}/true_start.json")), {}, np.arange(-60, 61, 1.0)
    for r in DEV:
        v = []
        for d in DAYS:
            z, ok, g = load(homes, r, d)
            n, i, tot = z.shape[1] // piece * piece, int(round((nominal(r) + start[f"{r:02d}_{d}"]) * FB)), np.zeros(len(ppm))
            for h in range(2, 11, 2):
                u = (flat(z[h - 1][:n].copy(), ok[:n]) * np.exp(-1j * h * g[i:i + n])).reshape(-1, piece)
                E = np.stack([np.abs((u * np.exp(-2j * np.pi * h * 50e-6 * q * np.arange(piece) / FB)).sum(1)) ** 2 for q in ppm])
                tot += np.log1p(E / (np.median(E, 0) / 0.69 + 1e-9)).sum(1)
            v.append(float(ppm[tot.argmax()]))
        out[str(r)] = float(np.median(v))
        print(f"recorder {r:02d} clock, ppm, day by day:", v)
    json.dump(out, open(f"{homes}/clocks.json", "w"))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--homes", required=True)
    p.add_argument("--more", help="only add the true starts of another set, such as test2")
    p.add_argument("--log-only", action="store_true", help="only prepare the grid log")
    a = p.parse_args()
    if a.more:
        other_hours(a.homes, a.more)
        raise SystemExit
    grid(a.homes)
    if a.log_only:
        raise SystemExit
    true_starts(a.homes)
    clocks(a.homes)
