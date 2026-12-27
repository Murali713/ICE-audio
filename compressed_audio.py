"""Test recordings after lossy compression or a telephone channel. Nothing is tuned here.

    python compressed_audio.py --data /path/to/ENF-WHU-Dataset --work work --only mp3

Each recording is encoded and decoded as a whole with ffmpeg, then handled exactly like the original (prepare.py), and every
method finds the time on the true day with its frozen settings. Output: work/audio_<name>.csv.gz
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import json
import shutil
import subprocess
import tempfile
from multiprocessing import Pool

import numpy as np
import pandas as pd

import compare as C
from baselines.awhr import to_800
from implied_clock.signals import HARMONICS, baseband, read_wav

BAND = "highpass=f=300:poles=2,highpass=f=300:poles=2,lowpass=f=3400:poles=2"
CODECS = {                                       # file ending, encoder options
    "mp3": ("mp3", ["-c:a", "libmp3lame", "-b:a", "32k"]),
    "aac": ("m4a", ["-c:a", "aac", "-b:a", "32k"]),
    "opus16": ("ogg", ["-c:a", "libopus", "-application", "voip", "-b:a", "16k"]),      # settings of voice messages
    "phone": ("wav", ["-af", BAND, "-c:a", "pcm_mulaw"]),                                # G.711 line
    "gsm": ("gsm", ["-af", BAND, "-c:a", "libgsm"]),                                     # GSM full rate, 13 kb/s
}


def convert(a):
    i, path, out, codec = a
    end, options = CODECS[codec]
    with tempfile.TemporaryDirectory() as t:
        q = ["ffmpeg", "-v", "error", "-y"]
        subprocess.run([*q, "-i", path, *options, f"{t}/x.{end}"], check=True)
        subprocess.run([*q, "-i", f"{t}/x.{end}", "-ar", "8000", "-ac", "1", "-c:a", "pcm_s16le", f"{t}/y.wav"], check=True)
        rate, x = read_wav(f"{t}/y.wav")
    n = np.load(f"{out}/../rec_{i:03d}.npy", mmap_mode="r").shape[1]
    z = baseband(x, rate, 50.0 * HARMONICS)
    a8 = to_800(x, rate)
    assert z.shape[1] >= n - 8, (i, z.shape, n)
    np.save(f"{out}/rec_{i:03d}.npy", z)
    np.save(f"{out}/a800_{i:03d}.npy", a8)


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--data", required=True)
    a.add_argument("--work", default="work")
    a.add_argument("--only", choices=list(CODECS), action="append")
    a.add_argument("--ours", action="store_true", help="recompute our method only and keep the other rows of the saved files")
    a.add_argument("--changed", action="store_true", help="recompute the compared methods with a new setting only")
    a.add_argument("--jobs", type=int, default=os.cpu_count())
    a = a.parse_args()
    work = os.path.abspath(a.work)
    w = C.Work(work)
    recs = [i for d in w.split["test"] for i in w.recordings(d)]
    for codec in a.only or CODECS:
        out = f"{work}/audio_{codec}"
        os.makedirs(out, exist_ok=True)
        for f in ["recordings.csv", "split.json", "deepenf.pt", *(f"day_{d}.npy" for d in w.split["test"])]:
            if os.path.exists(f"{work}/{f}") and not os.path.lexists(f"{out}/{f}"):
                os.symlink(f"{work}/{f}", f"{out}/{f}")
        with Pool(a.jobs) as p:
            p.map(convert, [(i, f"{a.data}/H1/{i:03d}.wav", out, codec) for i in recs])
        picks, path = json.load(open(f"{work}/settings.json")), f"{work}/audio_{codec}.csv.gz"
        if a.changed:
            picks = C.changed(path, picks)
        D = C.run(out, "test", "time", picks, not a.changed, a.jobs, "ours" if a.ours else "changed" if a.changed else "all")
        if a.changed:
            D = C.replace(path, D, picks)
        if a.ours:
            old = pd.read_csv(f"{work}/audio_{codec}.csv.gz")
            D = pd.concat([old[~old.method.str.startswith("Ours")], D], ignore_index=True)
        D.to_csv(f"{work}/audio_{codec}.csv.gz", index=False)
        shutil.rmtree(out)
        t = D.assign(ok=100. * (D.error.abs() <= C.TOL), method=D.method.map(lambda m: m if m.startswith("Ours") else C.base(m)))
        print(codec, "\n", t.pivot_table(index="method", columns="seconds", values="ok").round(1).to_string(), flush=True)


if __name__ == "__main__":
    main()
