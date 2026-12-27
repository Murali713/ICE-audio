"""What clock would a wrong time need? Computed from the grid logs alone (Proposition 1), no audio.

    python wrong_times.py --work work --kit folder_with_FR01_RU01_SE01 --us "60Hz/60 Hz Feb-Mar 2022.log.zip" --out saved_run/implied_wrong_times.csv

For random clips of every grid, the implied clock is computed for every other second of the same day (at least 60 s away):
  wander_ppm    variation of its rate, second by second (median over the wrong times)
  poly_ppm      the same after a fit of the clock error by a polynomial of degree five, as measured for the recorders
  best_ms       smallest clock error (ms, standard deviation) left at any wrong time after the best constant rate within +-120 ppm
"""
import argparse

import numpy as np
import pandas as pd

from compare import Work
from implied_clock.signals import FB
from second_grid import Mains

CLIPS = 40


def one(src, ref, ok, start, sec):
    t = np.arange(sec + 1)
    own = src[(start + t) * FB]
    last = len(ref) // FB - sec - 1
    at = np.flatnonzero(ok[: last])
    at = at[np.abs(at - start) > 60]
    r1 = ref[: (last + sec + 1) * FB: FB]
    X = (own[None] - np.lib.stride_tricks.sliding_window_view(r1, sec + 1)[at]) / (2 * np.pi * 50) * 1e3          # clock error, ms
    X -= X.mean(1, keepdims=True)
    u = np.linspace(-1, 1, sec + 1)
    line = X @ u / (u @ u)
    slope = line * 2 / sec * 1e3                                                                                  # ms per s -> ppm
    rest = np.sqrt(((X - line[:, None] * u) ** 2).mean(1))
    V = np.polynomial.legendre.legvander(u, 5)
    c = X @ np.linalg.pinv(V).T
    dV = np.stack([np.polynomial.legendre.Legendre.basis(k).deriv()(u) if k else 0 * u for k in range(6)]) * 2 / sec * 1e3
    return dict(seconds=sec, median_ms=np.median(rest), best_ms=rest[np.abs(slope) <= 120].min(), wander_ppm=np.median((np.diff(X, axis=1) * 1e3).std(1)),
                poly_ppm=np.median((c @ dV).std(1)))


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--work", default="work")
    a.add_argument("--kit", required=True)
    a.add_argument("--us", required=True)
    a.add_argument("--out", default="saved_run/implied_wrong_times.csv")
    a = a.parse_args()
    W, rows = Work(a.work), []
    days = [d for d in W.split["dev"] + W.split["test"] if not W.split["repeated_minutes"][d]]
    grids = {"China": None, "US West": a.us, "France/Germany": f"{a.kit}/FR01.zip", "Russia": f"{a.kit}/RU01.zip", "Sweden": f"{a.kit}/SE01.zip"}
    for g, path in grids.items():
        r = np.random.default_rng(5)
        M = Mains(path) if path else None
        for sec in (30, 60, 120):
            for _ in range(CLIPS):
                if M is None:
                    p = W.phase(days[r.integers(len(days))])
                    src, ref, ok, free = p, p, np.ones(len(p) // FB, bool), np.arange(5, len(p) // FB - sec - 5)
                else:
                    d = int(r.integers(len(M.days)))
                    src, ref, ok = M.source[d], M.days[d], M.starts(M.ok_ref[d], sec + 1)
                    free = np.flatnonzero(ok & M.starts(M.ok_src[d], sec + 1))
                rows.append(dict(grid=g, **one(src, ref, ok, int(r.choice(free)), sec)))
        print(g, pd.DataFrame([q for q in rows if q["grid"] == g]).groupby("seconds")[["wander_ppm", "poly_ppm", "best_ms"]].median().round(4).to_string(), flush=True)
    pd.DataFrame(rows).to_csv(a.out, index=False)


if __name__ == "__main__":
    main()
