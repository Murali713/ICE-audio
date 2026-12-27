"""Finding the time on every grid: one table of correct times and one of our gains.

    python all_grids.py --work work --out results
"""
import argparse
import os

import pandas as pd

from report import load, paired, times

GRIDS = {"China (own hum)": "test", "US West": "grid_US", "France, German reference": "grid_FR01", "Russia": "grid_RU01", "Sweden": "grid_SE01"}


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--work", default="work")
    a.add_argument("--out", default="results")
    a = a.parse_args()
    table, gains = [], []
    for grid, stem in GRIDS.items():
        path = next((p for p in (f"{a.work}/{stem}.csv.gz", f"{a.work}/{stem}_full.csv.gz") if os.path.exists(p)), None)
        if path is None:
            continue
        d = times(load(path))
        p = 100 * d.groupby(["name", "seconds"]).ok.mean().unstack()
        table += [dict(grid=grid, method=n, **{f"correct_{s}s": r[s] for s in p}) for n, r in p.iterrows()]
        control = p.index.str.startswith("Strengthened")
        for s in p:
            for pool, use in (("published", ~control & ~p.index.str.startswith("Ours")), ("control", control)):
                best = p.loc[use, s].idxmax()
                for o in (o for o in ("Ours", "Ours, unknown recorder") if o in p.index):
                    g, lo, hi, w, l, pv = paired(d[d.seconds == s], o, best)
                    gains.append(dict(grid=grid, seconds=s, ours=o, against=pool, best=best, ours_pct=p.loc[o, s], other_pct=p.loc[best, s], gain=g, low=lo, high=hi, recordings_better=w, recordings_worse=l, p=pv))
    T, G = pd.DataFrame(table).round(1), pd.DataFrame(gains).round({"p": 4}).round({c: 1 for c in ("ours_pct", "other_pct", "gain", "low", "high")})
    T.to_csv(f"{a.out}/all_grids_correct_time.csv", index=False)
    G.to_csv(f"{a.out}/all_grids_gain.csv", index=False)
    print(T.to_string(index=False), "\n\n", G[G.ours == "Ours"].to_string(index=False))


if __name__ == "__main__":
    main()
