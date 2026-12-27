"""Second audio dataset: The Sounds of Home (Univ. of Surrey, 14 recorders in 7 Belgian homes, 16-22 Nov 2023, CC BY 4.0).

The archive is 211 GB, so single recordings are read from it with HTTP range requests and only their baseband is kept.

    python homes.py --out work_homes --recorders 1-14 --hours 063000,070000      # first recording of each day
    python homes.py --out work_homes --second                                    # second test: second and last of each day, recorders 7-14
    python homes.py --out work_homes --third                                     # third test: two random daytime recordings of each day, recorders 7-14
"""
import argparse
import json
import os
import struct
import subprocess
import time
from multiprocessing import Pool

import numpy as np
import scipy.signal as ss

from implied_clock.signals import HARMONICS, baseband

URL = "https://www.cvssp.org/data/ai4s/sounds_of_home/VITALISE_data_light.zip"
SIZE = 211088949047
RATE = 48000


def fetch(a, b, tries=5):
    """Bytes a..b (inclusive) of the archive."""
    for k in range(tries):
        r = subprocess.run(["curl", "-sS", "-m", "120", "-r", f"{a}-{b}", URL], capture_output=True)
        if len(r.stdout) == b - a + 1:
            return r.stdout
        time.sleep(2 * k + 1)
    raise IOError(r.stderr[-200:])


def listing(out):
    """Recordings in the archive: {'01/20231116_070000': dict(off, csize, usize)}."""
    path = f"{out}/list.json"
    if not os.path.exists(path):
        tail = fetch(SIZE - 200000, SIZE - 1)
        i = tail.rfind(b"PK\x06\x06")
        _, _, size, off = struct.unpack("<QQQQ", tail[i + 24:i + 56])
        cd, p, L = fetch(off, off + size - 1), 0, []
        while cd[p:p + 4] == b"PK\x01\x02":
            m = struct.unpack("<HHHHHHIIIHHHHHII", cd[p + 4:p + 46])
            name, ex = cd[p + 46:p + 46 + m[9]].decode("utf8", "replace"), cd[p + 46 + m[9]:p + 46 + m[9] + m[10]]
            v, q = [m[8], m[7], m[15]], 0                                  # sizes and offset, 64-bit where needed
            while q < len(ex):
                t, l = struct.unpack("<HH", ex[q:q + 4])
                if t == 1:
                    big = list(struct.unpack(f"<{l // 8}Q", ex[q + 4:q + 4 + l // 8 * 8]))
                    v = [big.pop(0) if x == 0xffffffff else x for x in v]
                q += 4 + l
            L.append(dict(name=name, method=m[3], usize=v[0], csize=v[1], off=v[2]))
            p += 46 + m[9] + m[10] + m[11]
        json.dump(L, open(path, "w"))
    return {x["name"].split("Audios_modified/")[-1][:18]: x for x in json.load(open(path)) if x["name"].endswith(".WAV")}


def audio(x):
    import inflate64
    a, end = x["off"], x["off"] + 30 + len(x["name"].encode()) + 200 + x["csize"]
    b = b"".join(fetch(i, min(i + 64_000_000, end) - 1) for i in range(a, end, 64_000_000))
    fl, xl = struct.unpack("<HH", b[26:30])
    s = 30 + fl + xl
    o = inflate64.Inflater().inflate(b[s:s + x["csize"]])
    assert o[:4] == b"RIFF" and struct.unpack("<I", o[24:28])[0] == RATE and o[36:40] == b"data"
    return np.frombuffer(o[44:44 + (len(o) - 44) // 2 * 2], "<i2").astype(np.float32)


def job(a):
    out, k, x, folder = a
    path = f"{out}/{folder}/{k.replace('/', '_')}.npz"
    if not os.path.exists(path):
        y = audio(x)
        y = y[: len(y) // RATE * RATE]
        kept = y.reshape(-1, RATE // 4).std(1) >= 1.0                      # removed speech was replaced by near silence
        z = np.concatenate([baseband(y, RATE, 50.0 * HARMONICS[i:i + 10]) for i in (0, 10, 20)])
        np.savez(path + ".tmp.npz", z=z, ok=kept, a800=ss.resample_poly(y, 1, 60).astype(np.float32))
        os.replace(path + ".tmp.npz", path)
    return k


def daytime(L, used):
    """Two random recordings per test recorder and day that start between 9:00 and 21:00, were not used before and hold sound for
    most of the hour (at least 100 MB in the archive; long sections of removed speech compress to almost nothing)."""
    g, keys = np.random.default_rng(2023), []
    for r in range(7, 15):
        for d in range(16, 23):
            k = [k for k in sorted(L) if k.startswith(f"{r:02d}/202311{d}") and 90000 <= int(k[12:18]) <= 210000 and k not in used and L[k]["csize"] >= 100e6]
            keys += sorted(g.choice(k, min(2, len(k)), replace=False).tolist()) if k else []
    return keys


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True)
    p.add_argument("--recorders", default="1-6")
    p.add_argument("--hours", default="063000,070000")
    p.add_argument("--second", action="store_true")
    p.add_argument("--third", action="store_true")
    p.add_argument("--jobs", type=int, default=2)
    a = p.parse_args()
    folder = "t2" if a.second or a.third else "bb"
    os.makedirs(f"{a.out}/{folder}", exist_ok=True)
    lo, hi = map(int, a.recorders.split("-"))
    L = listing(a.out)
    if a.second:
        days = {}
        for k in sorted(L):
            days.setdefault(k[:11], []).append(k)
        keys = [k for q, v in sorted(days.items()) if 7 <= int(q[:2]) <= 14 for k in (v[1], v[-1])]
        json.dump(keys, open(f"{a.out}/test2.json", "w"))
    elif a.third:
        keys = daytime(L, json.load(open(f"{a.out}/test2.json")))
        json.dump(keys, open(f"{a.out}/test3.json", "w"))
    else:
        keys = [k for k in sorted(L) if lo <= int(k[:2]) <= hi and k[12:18] in a.hours.split(",")]
    todo = [(a.out, k, L[k], folder) for k in keys]
    print(len(todo), "recordings,", round(sum(t[2]["csize"] for t in todo) / 1e9, 1), "GB to read", flush=True)
    t = time.time()
    with Pool(a.jobs) as pool:
        for i, k in enumerate(pool.imap_unordered(job, todo)):
            print(i + 1, k, round(time.time() - t), "s", flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    main()
