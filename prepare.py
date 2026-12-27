"""Step 1. Turn the ENF-WHU dataset into baseband files, true start times and the development/test split.

    python prepare.py --data /path/to/ENF-WHU-Dataset --work work

ENF-NAH (second dataset, folders H, H_ref, H_ref_one_day) goes entirely to the test set, because nothing is tuned on it:

    python prepare.py --data /path/to/ENF-NAH-Dataset --work work_nah
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):   # one thread per worker process
    os.environ.setdefault(_v, "1")

import argparse
import glob
import json
import re
from multiprocessing import Pool

import numpy as np
import pandas as pd
import scipy.fft as sf

from baselines.awhr import to_800
from implied_clock.signals import FB, HARMONICS, baseband, read_wav


LAYOUTS = {"ENF-WHU": ("H1", "H1_ref", "H1_ref_one_day", "{:03d}_ref.wav"), "ENF-NAH": ("H", "H_ref", "H_ref_one_day", "ref_{:03d}.wav")}


def day_files(folder):
    """{day name: (recordings of that day, file)}. File names list recordings, such as 043-059.wav or 1-2,41-42,51,57.wav."""
    out = {}
    for p in sorted(glob.glob(os.path.join(folder, "*.wav"))):
        ids = []
        for part in re.findall(r"\d+(?:\s*[-_~]\s*\d+)?", os.path.splitext(os.path.basename(p))[0]):
            q = [int(x) for x in re.findall(r"\d+", part)]
            ids += range(q[0], q[-1] + 1)
        out[f"{min(ids):03d}_{max(ids):03d}"] = (ids, p)
    return out


def do_day(a):
    key, path, work = a
    rate, x = read_wav(path)
    np.save(f"{work}/day_{key}.npy", np.unwrap(np.angle(baseband(x, rate, [50.0])[0].astype(complex))))


def do_clip(a):
    i, path, work = a
    rate, x = read_wav(path)
    np.save(f"{work}/rec_{i:03d}.npy", baseband(x, rate, 50.0 * HARMONICS))
    np.save(f"{work}/a800_{i:03d}.npy", to_800(x, rate))


def do_noise(a):
    name, path, work = a
    rate, x = read_wav(path)
    np.save(f"{work}/noise_{name}.npy", baseband(x, rate, 50.0 * HARMONICS))
    np.save(f"{work}/noise800_{name}.npy", to_800(x, rate, normalise=False))


def track(phase, win=16):
    f = np.gradient(phase) * FB / 2 / np.pi
    w = np.hanning(win * FB + 2)[1:-1]
    return np.convolve(f, w / w.sum(), "valid")[::FB]


def do_truth(a):
    """True start: the dataset authors' rule (match the recording's own mains reference to the day file by frequency).
    Uniqueness: the runner-up must fit at least twice as badly. Then a fine alignment of audio to the day file within
    +-20 s, because the separate mains recorder was started up to 5 s apart from the audio recorder."""
    i, key, path, work = a
    p = np.load(f"{work}/day_{key}.npy")
    rate, x = read_wav(path)
    q, r = track(np.unwrap(np.angle(baseband(x, rate, [50.0])[0].astype(complex)))), track(p)
    m, L = len(q), len(r) - len(q) + 1
    n = sf.next_fast_len(len(r) + m)
    xc = sf.irfft(sf.rfft(r, n) * np.conj(sf.rfft(q, n)), n)[:L]
    c1, c2 = np.r_[0, np.cumsum(r)], np.r_[0, np.cumsum(r * r)]
    s, s2 = c1[m:] - c1[:-m], c2[m:] - c2[:-m]
    v = np.sqrt(np.maximum((s2 / m - (s / m) ** 2) + q.var() - 2 * (xc / m - s / m * q.mean()), 0))
    j = int(v.argmin())
    g = v.copy()
    g[max(0, j - 20): j + 21] = 9
    z = np.load(f"{work}/rec_{i:03d}.npy")[:20]
    M = min(z.shape[1], 240 * FB)
    s0 = (z.shape[1] - M) // 2
    zc, H, n5, bl = z[:, s0: s0 + M], np.arange(1, 21), 5, 80
    nb = M // bl
    e = np.arange(-150, 151, 2) * 1e-6
    tc = (np.arange(bl // n5) + 0.5) * n5 / FB
    A = np.exp(-2j * np.pi * 50 * e[:, None, None] * H[None, :, None] * tc)
    best = (-1.0, 0.0, 0.0, None)
    for d in range(-20 * FB, 20 * FB + 1):
        l = j * FB + s0 + d
        if l < 0 or l + M > len(p):
            continue
        Y = zc[:, : nb * bl] * np.exp(-1j * H[:, None] * p[l: l + nb * bl])
        c = Y.reshape(20, nb, bl // n5, n5).sum(3)
        E = (np.abs(Y) ** 2).reshape(20, nb, bl).sum(2)
        co = np.abs(np.einsum("kbj,ekj->ekb", c, A)) ** 2 / (E[None] * bl)
        S = -bl * np.log(np.maximum(1 - co, 1e-6)).sum((1, 2))
        k = int(S.argmax())
        if S[k] > best[0]:
            best = (float(S[k]), d / FB, float(e[k] * 1e6), co[k].mean(1).tolist())
    return dict(recording=i, day=key, start_authors=j, unique=float(g.min() / v[j]), offset=best[1],
                clock_ppm=best[2], seconds=z.shape[1] / FB, coherence=json.dumps([round(c, 5) for c in best[3]]))


def repeated_minutes(p, W=60 * FB):
    """Minutes of a day file that are exact repeats of other minutes (a fault found in the file for recordings 89-107)."""
    X = p[: len(p) // W * W].reshape(-1, W)
    X = X - X.mean(1, keepdims=True)
    t = np.arange(W) - W / 2 + 0.5
    X = X - np.outer(X @ t / (t @ t), t)
    s = (X * X).sum(1)
    D = np.sqrt(np.maximum(s[:, None] + s[None] - 2 * X @ X.T, 0) / W)
    np.fill_diagonal(D, 9)
    b = np.flatnonzero((D < 0.01).any(1))
    return b.tolist() if len(b) > 100 else []


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--data", required=True)
    a.add_argument("--work", default="work")
    a.add_argument("--jobs", type=int, default=os.cpu_count())
    a = a.parse_args()
    os.makedirs(a.work, exist_ok=True)
    layout = next(k for k, v in LAYOUTS.items() if os.path.isdir(os.path.join(a.data, v[0])))
    H, H_ref, H_day, ref_name = LAYOUTS[layout]
    days = {k: v for k, v in day_files(f"{a.data}/{H_day}").items()}
    where = {i: k for k, (ids, _) in days.items() for i in ids}
    ids = sorted(i for i in where if os.path.exists(f"{a.data}/{H}/{i:03d}.wav") and os.path.exists(f"{a.data}/{H_ref}/{ref_name.format(i)}"))
    print(layout, len(ids), "recordings on", len(days), "days")
    noise = [(os.path.basename(p)[:-4], p, a.work) for p in sorted(glob.glob(f"{a.data}/H0/*.wav"))]
    with Pool(a.jobs) as pool:
        pool.map(do_day, [(k, p, a.work) for k, (_, p) in days.items()], chunksize=1)
        pool.map(do_clip, [(i, f"{a.data}/{H}/{i:03d}.wav", a.work) for i in ids], chunksize=4)
        pool.map(do_noise, noise, chunksize=4)
        T = pd.DataFrame(pool.map(do_truth, [(i, where[i], f"{a.data}/{H_ref}/{ref_name.format(i)}", a.work) for i in ids], chunksize=2))
    rep = {k: repeated_minutes(np.load(f"{a.work}/day_{k}.npy")) for k in days}
    good = T.unique > 2
    hit = [any(q in set(rep[r.day]) for q in range(int(r.start_authors // 60), int((r.start_authors + r.seconds) // 60) + 1)) for r in T.itertuples()]
    T["use"] = good & ~np.array(hit)
    T["excluded_because"] = np.where(~good, "true time not unique", np.where(hit, "inside a repeated hour", ""))
    # whole days go to development or test, filled in turn, largest first, order of equal days by a fixed seed
    keys = sorted(days)
    count = {k: int((good & (T.day == k)).sum()) for k in keys}
    order = sorted([keys[q] for q in np.random.default_rng(77).permutation(len(keys))], key=lambda k: -count[k])
    dev, test = [], []
    for k in order:
        (dev if sum(count[q] for q in dev) <= sum(count[q] for q in test) else test).append(k)
    if layout != "ENF-WHU":
        dev, test = [], sorted(k for k in keys if count[k])
    T["set"] = np.where(T.day.isin(dev), "dev", "test")
    T["listed"] = good
    T.to_csv(f"{a.work}/recordings.csv", index=False)
    json.dump(dict(dev=dev, test=test, repeated_minutes=rep), open(f"{a.work}/split.json", "w"))
    print(T.groupby("set").use.agg(["sum", "size"]))


if __name__ == "__main__":
    main()
