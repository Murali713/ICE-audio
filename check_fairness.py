"""Check the rules of the comparison on the saved scores in saved_run/. Every line must end with "ok".

    python check_fairness.py
"""
import json
import sys

import numpy as np
import pandas as pd

from compare import base, pick
from implied_clock.method import CALIBRATION
from report import decisions, fit_calibration, load

R, bad = "saved_run/", 0
CLIP = ["recording", "day", "period", "against", "seconds", "clip"]
SETS = ["dev", "test", "grid_US", "grid_FR01", "grid_RU01", "grid_SE01", *(f"audio_{c}" for c in ("mp3", "aac", "opus16", "phone", "gsm"))]


def say(text, ok):
    global bad
    bad += not ok
    print(f"{text:100s} {'ok' if ok else 'FAILED'}")


def same_clips(d, key, methods=None):
    """Every method is scored on the same clips, each clip once."""
    g = d.groupby("method")
    n = d[key].drop_duplicates().shape[0]
    return all(len(q) == n and not q.duplicated(key).any() for _, q in g)


split, rec = json.load(open(R + "split.json")), pd.read_csv(R + "recordings.csv")
say("China: no day is in both the development and the test set", not set(split["dev"]) & set(split["test"]))
frozen = json.load(open(R + "settings.json"))
again = pick(pd.read_csv(R + "tune.csv.gz"))
say("China: the settings of the compared methods are the best ones on the development days", all(set(frozen[s]) == set(again[s]) for s in frozen))
tune = pd.read_csv(R + "tune.csv.gz", usecols=["day"])
say("China: the tuning used development days only", set(tune.day) <= set(split["dev"]))
for name in SETS:
    d = pd.read_csv(f"{R}{name}.csv.gz")
    d = d[d.period.astype(str).str.lower() == "true"]
    if name != "dev":
        say(f"{name}: test recordings only", set(d.day) <= set(split["test"]))
    ok = True
    for s, g in d.groupby("seconds"):
        clips = g[["recording", "clip"]].drop_duplicates()
        for m, q in g.assign(b=g.method.map(lambda m: m if m.startswith("Ours") else base(m))).groupby("b"):
            ok &= len(q) == len(clips) and not q.duplicated(["recording", "clip"]).any()
    say(f"{name}: every method has exactly one result for the same clips", ok)
    if name != "dev":
        used = {(str(s), m) for s, m in zip(d.seconds, d.method) if not m.startswith("Ours")}
        say(f"{name}: every compared method runs with its frozen setting", used <= {(s, m) for s in frozen for m in frozen[s]})
dev = decisions(load(R + "dev.csv.gz"))
say("China: the calibration of our likelihood ratio follows from the development days", np.allclose(fit_calibration(dev[dev.name == "Ours"]), CALIBRATION, rtol=.03, atol=.006))
sim = pd.read_csv(R + "simulation.csv.gz")
say("simulation: every method has one result for the same trials",
    all(sim.groupby(["seconds", "level_db"]).apply(lambda g: g.groupby("method").size().nunique() == 1 and not g.duplicated(["trial", "method"]).any(), include_groups=False)))

used = {(str(s), m) for s, m in zip(sim.seconds, sim.setting) if isinstance(m, str) and m}
say("simulation: every compared method runs with its frozen setting", used <= {(s, m) for s in frozen for m in frozen[s]})

H = R + "homes/"
frozen, tune = json.load(open(H + "settings.json")), pd.read_csv(H + "tune_dev.csv.gz")
say("homes: the tuning used homes 1 to 3 only", set(tune.recorder) <= set(range(1, 7)))
again = pick(tune)
say("homes: the settings of the compared methods are the best ones on homes 1 to 3", all(set(frozen[s]) == set(again[s]) for s in frozen))
for which in ("test", "test2", "test3"):
    p, o = pd.read_csv(f"{H}published_{which}.csv.gz"), pd.read_csv(f"{H}ours_{which}.csv.gz")
    key = [c for c in ("recorder", "day", "hour", "seconds", "clip") if c in p and c in o]
    clips = set(map(tuple, o[key].values))
    say(f"homes, {which}: homes 4 to 7 only", set(p.recorder) | set(o.recorder) <= set(range(7, 15)))
    say(f"homes, {which}: every method has exactly one result for the same clips", len(clips) == len(o) and all(
        set(map(tuple, g[key].values)) == {c for c in clips if c[key.index("seconds")] in set(g.seconds)} and not g.duplicated(key).any()
        for _, g in p.assign(b=p.method.map(base)).groupby("b")))
    say(f"homes, {which}: every compared method runs with its frozen setting", {(str(s), m) for s, m in zip(p.seconds, p.method)} <= {(s, m) for s in frozen for m in frozen[s]})
say("homes: the known clocks come from the recorders of homes 1 to 3", set(json.load(open(H + "clocks.json"))) <= set("123456"))
p, o, two = pd.read_csv(f"{H}published_test3_decide.csv.gz"), pd.read_csv(f"{H}ours_test3_decide.csv.gz"), pick(tune, without="bitwise 2017")
key = ["recorder", "day", "hour", "seconds", "clip", "period", "against"]
want = {sec: set(map(tuple, g[key].values)) for sec, g in o.groupby("seconds")}
say("homes, test C: every method decides on the same claims with the same rival days",
    all(set(map(tuple, g[key].values)) == want[sec] and len(g) == len(want[sec]) for (sec, _), g in p.groupby(["seconds", "method"])))
say("homes, test C: the settings for the decision are the best ones on homes 1 to 3, with and without the bitwise similarity",
    {(str(s), m) for s, m in zip(p.seconds, p.method)} == {(s, m) for s in ("60", "120") for m in set(frozen[s]) | set(two[s])})
B, C = (json.load(open(f"{H}{t}.json")) for t in ("test2", "test3"))
say("homes: tests A, B and C share no recording", not {r[-6:] for r in B + C} & {"063000", "070000"} and not set(B) & set(C))
say("homes: test C holds daytime recordings only (9:00 to 21:00)", all(90000 <= int(r[-6:]) <= 210000 for r in C))
sys.exit(bool(bad))
