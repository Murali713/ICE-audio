"""Second dataset, last step: table of correct times with paired intervals.

    python homes_report.py --homes work_homes                 # first test: first recording of each day, tones only
    python homes_report.py --homes work_homes --set test2     # second test: other hours, tones and beats
"""
import argparse
import os

import numpy as np
import pandas as pd

from compare import base

TOL = 3


def read(homes, which):
    names = ("beats", "ours", "unknown", "published")
    D = pd.concat([pd.read_csv(f"{homes}/{n}_{which}.csv.gz") for n in names if os.path.exists(f"{homes}/{n}_{which}.csv.gz")], ignore_index=True)
    D["hour"] = D.hour.astype(int) if "hour" in D else 0
    D["base"] = D.method.where(D.method.str.startswith("Ours"), D.method.map(base))
    if "Ours" not in set(D.base):                                   # tones only: that was the whole method
        D["base"] = D.base.replace("Ours (tones)", "Ours")
    return D.assign(ok=100.0 * (D.error.abs() <= TOL), home=(D.recorder - 1) // 2 + 1)


def lead(D, sec, a, b, rounds=5000):
    """Paired lead of a over b in points; clips of one home and day are resampled together."""
    g = D[D.seconds == sec].pivot_table(index=["home", "day", "hour", "recorder", "clip"], columns="base", values="ok")
    q = (g[a] - g[b]).groupby(["home", "day"]).agg(["sum", "size"]).values
    r = np.random.default_rng(0).integers(0, len(q), (rounds, len(q)))
    s = q[r].sum(1)
    return q[:, 0].sum() / q[:, 1].sum(), *np.percentile(s[:, 0] / s[:, 1], [2.5, 97.5])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--homes", required=True)
    p.add_argument("--set", default="test", choices=["test", "test2"])
    p.add_argument("--out", help="folder of the table (default: the folder of --homes)")
    a = p.parse_args()
    D = read(a.homes, a.set)
    n = D[D.base == "Ours"].groupby("seconds").size()
    print("clips:", n.to_dict())
    t = D.pivot_table(index="base", columns="seconds", values="ok").round(1)
    t = t.loc[t[[60, 120]].mean(axis=1).sort_values(ascending=False).index]
    print(t.to_string())
    t.to_csv(f"{a.out or a.homes}/homes_{a.set}.csv")
    pub = [m for m in t.index if not m.startswith(("Ours", "Strengthened"))]
    ctl = [m for m in t.index if m.startswith("Strengthened")]
    old = [m for m in t.index if m == "Ours (tones)"]
    for sec in n.index:
        for name, group in (("published", pub), ("control", ctl), ("our tones only", old)):
            if group:
                b = t.loc[group, sec].idxmax()
                print(f"{sec:3d} s  ours {t.loc['Ours', sec]:.1f}  {name}: {b} {t.loc[b, sec]:.1f}  lead %.1f, 95%% %.1f to %.1f" % lead(D, sec, "Ours", b))


if __name__ == "__main__":
    main()
