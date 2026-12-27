"""Example figure: what every method sees over one day (the raw-data figure is made by homes.py).

    python figures/examples.py --work work --out paper --recording 0 --clip 0
"""
import argparse
import json
import os
import sys

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from results import COL, GREEN, METHODS, RED  # noqa: E402  (also sets the style)

import compare as C  # noqa: E402
from baselines.matchers import match, reference_track  # noqa: E402
from implied_clock import Clip, ImpliedClock  # noqa: E402
from implied_clock.signals import FB  # noqa: E402


def maps(W, i, k, sec, picks, out, show):
    Z, A = np.load(f"{W.path}/rec_{i:03d}.npy"), np.load(f"{W.path}/a800_{i:03d}.npy")
    z, a8, day, true = Z[:, k: k + sec * FB], A[k * 200: (k + sec * FB) * 200], W.T.day[i], W.start(i, k)
    want = {}
    for x in picks[str(sec)]:
        n, m, w = x.split(" | ")
        want[(n, int(w))] = m
    show = [next((n for n, _ in want if C.base(n) == m), m) for m in show]
    Y = {"Ours": ImpliedClock(clocks=W.clocks(day)).evidence(Clip(z), W.reference(day))[0]}
    for n, w, f, c, ok in C.tracks(z, a8, sec, want):
        if (n, w) in want and n in show:
            o = match(f, c, W.track(day, w), ok, None, [want[(n, w)]], lambda v: W.track(day, v))
            Y[n] = np.where(W.mask(day, len(o[want[(n, w)]])), o[want[(n, w)]], -1e30)
    names = ["Ours", *[m for m in show if m in Y]]
    fig, ax = plt.subplots(3, 3, figsize=(7.16, 5.2), sharex=True, layout="constrained")
    for q, (a, n) in enumerate(zip(ax.flat, names)):
        y = Y[n].astype(float)
        y[y < -1e29] = np.nan
        j = int(np.nanargmax(y))
        r = (y - np.nanmedian(y)) / (np.nanmax(y) - np.nanmedian(y))
        m = len(r) // 60 * 60
        top = np.nanmax(np.where(np.isnan(r[:m]), -9, r[:m]).reshape(-1, 60), 1)
        good = abs(j - true) <= C.TOL
        c = RED if n == "Ours" else COL[C.base(n)]
        a.fill_between(np.arange(len(top)) / 60, 0, np.clip(top, 0, None), color=c, alpha=.55, lw=0)
        a.axvline(true / 3600, color=GREEN, lw=1.3, ls="--")
        a.plot(j / 3600, 1, "v", color=GREEN if good else "k", ms=6, clip_on=False, zorder=9)
        d = abs(j - true)
        a.text(.985, .06, "correct" if good else f"off by {d / 3600:.1f} h" if d > 3600 else f"off by {d / 60:.0f} min", transform=a.transAxes, ha="right", fontsize=10.2,
               bbox=dict(fc=GREEN if good else "w", ec=GREEN if good else "k", pad=2, lw=.7), color="w" if good else "k", zorder=10)
        a.set(xlim=(0, 24), ylim=(0, 1.12), xticks=[0, 6, 12, 18, 24], yticks=[0, 1])
        a.set_title(f"({'abcdefghi'[q]}) " + ("Proposed" if n == "Ours" else METHODS[C.base(n)][1]), color=GREEN if n == "Ours" else "k")
        if n == "Ours":
            for s in a.spines.values():
                s.set(color=GREEN, lw=1.8)
        print(n, "correct" if good else f"off by {(j - true):.0f} s")
    for a in ax[:, 0]:
        a.set_ylabel("Score")
    for a in ax[-1]:
        a.set_xlabel("Time of day (h)")
    fig.savefig(out)
    plt.close(fig)


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--work", default="work")
    a.add_argument("--out", default="paper")
    a.add_argument("--recording", type=int, required=True)
    a.add_argument("--clip", type=int, default=0)
    a.add_argument("--show", nargs="*", default=["Reliable samples 2022", "Smooth harmonic 2023", "Huber 2023", "LAD 2024", "AWHR 2025", "DeepENF 2025", "Trust region 2026", "Harmonic selection 2021"])
    a = a.parse_args()
    W = C.W = C.Work(a.work)
    if os.environ.get("DEEPENF_SRC"):
        from baselines.deepenf import DeepENF
        C.NET = DeepENF(f"{a.work}/deepenf.pt")
    k = W.clips(a.recording, 60)[a.clip]
    maps(W, a.recording, k, 60, json.load(open(f"{a.work}/settings.json")), f"{a.out}/figures/one_day.png", a.show)


if __name__ == "__main__":
    main()
