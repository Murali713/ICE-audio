"""Second dataset, last step: correct times with paired intervals, and the decision on a claimed day.

    python homes_report.py --homes work_homes --set test      # test A: first recording of each day
    python homes_report.py --homes work_homes --set test2     # test B: two other recordings of each day
    python homes_report.py --homes work_homes --set test3     # test C: two random daytime recordings of each day, scored once
"""
import argparse
import os

import numpy as np
import pandas as pd

from compare import TOL, base
from homes_compare import hour
from implied_clock import ImpliedClock
from report import best_statistic, cllr, decisions, logistic, rates


def read(homes, which, decide=False):
    files = [f"{homes}/{n}_{which}{'_decide' if decide else ''}.csv.gz" for n in ("ours", "unknown", "published")]
    D = pd.concat([pd.read_csv(f) for f in files if os.path.exists(f)], ignore_index=True)
    first = D.recorder.map(lambda r: int(hour(r)))                        # older files do not name the hour of a first recording
    D["hour"] = D.hour.fillna(first).astype(int) if "hour" in D else first
    if "period" in D:
        D["period"] = D.period.fillna("true").astype(str).str.lower()
    D["base"] = D.method.map(base)
    return D.assign(ok=100.0 * (D.error.abs() <= TOL), home=(D.recorder - 1) // 2 + 1, name=D.base,
                    recording=D.recorder.astype(str) + "_" + D.day.astype(str) + "_" + D.hour.astype(str))


def lead(D, sec, a, b, rounds=5000):
    """Paired lead of a over b in points; clips of one home and day are resampled together."""
    g = D[D.seconds == sec].pivot_table(index=["home", "day", "hour", "recorder", "clip"], columns="base", values="ok")
    q = (g[a] - g[b]).groupby(["home", "day"]).agg(["sum", "size"]).values
    r = np.random.default_rng(0).integers(0, len(q), (rounds, len(q)))
    s = q[r].sum(1)
    return q[:, 0].sum() / q[:, 1].sum(), *np.percentile(s[:, 0] / s[:, 1], [2.5, 97.5])


def claims(homes, which="test3"):
    """Decision table. Every compared method uses the best of two settings (with and without the bitwise similarity, whose share
    saturates) and of four statistics, and a calibration of its own; all of this comes from homes 1 to 3. The calibration of our
    method comes from the Chinese development days."""
    D = [read(homes, w, True) for w in ("dev", which)]
    dev, test = (decisions(d.assign(name=d.method)) for d in D)
    dev, test, rows = dev.assign(base=dev.method.map(base)), test.assign(base=test.method.map(base)), []
    for (n, s), t in test.groupby(["base", "seconds"]):
        g = dev[(dev.base == n) & (dev.seconds == s)]
        if n == "Ours":
            m, stat = n, "clock"
        else:
            best = {m: best_statistic(v) for m, v in g.groupby("method", sort=False)}
            m = max(best, key=lambda m: rates(g[g.method == m], best[m])["auc"])
            g, t, stat = g[g.method == m], t[t.method == m], best[m]
        l = ImpliedClock.calibrate(t["clock"].values) if n == "Ours" else logistic(g[stat], g.y)(t[stat])
        rows.append(dict(method=n, setting=m, seconds=s, statistic=stat, true_claims=int((t.y == 1).sum()), wrong_claims=int((t.y == 0).sum()), auc=rates(t, stat)["auc"],
                         accept_5pct=rates(t, stat, far=.05)["accept"], accept_1pct=rates(t, stat, far=.01)["accept"], cllr=cllr(l, t.y)))
    return pd.DataFrame(rows).round(3)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--homes", required=True)
    p.add_argument("--set", default="test", choices=["dev", "test", "test2", "test3"])
    p.add_argument("--out", help="folder of the table (default: the folder of --homes)")
    a = p.parse_args()
    D, out = read(a.homes, a.set), a.out or a.homes
    n = D[D.base == "Ours"].groupby("seconds").size()
    print("clips:", n.to_dict())
    t = D.pivot_table(index="base", columns="seconds", values="ok").round(1)
    t = t.loc[t[[60, 120]].mean(axis=1).sort_values(ascending=False).index]
    print(t.to_string())
    t.to_csv(f"{out}/homes_{a.set}.csv")
    pub = [m for m in t.index if not m.startswith(("Ours", "Strengthened"))]
    ctl = [m for m in t.index if m.startswith("Strengthened")]
    for sec in n.index:
        for name, group in (("published", pub), ("control", ctl)):
            if group:
                b = t.loc[group, sec].idxmax()
                print(f"{sec:3d} s  ours {t.loc['Ours', sec]:.1f}  {name}: {b} {t.loc[b, sec]:.1f}  lead %.1f, 95%% %.1f to %.1f" % lead(D, sec, "Ours", b))
    if os.path.exists(f"{a.homes}/ours_{a.set}_decide.csv.gz") and a.set != "dev":
        c = claims(a.homes, a.set)
        c.to_csv(f"{out}/homes_{a.set}_decision.csv", index=False)
        print("\nDecision on a claimed day\n", c.sort_values(["seconds", "accept_1pct"], ascending=[True, False]).to_string(index=False))


if __name__ == "__main__":
    main()
