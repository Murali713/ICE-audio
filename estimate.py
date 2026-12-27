"""Find when a recording was made.

    python estimate.py clip.wav reference_day.wav [--rivals other1.wav other2.wav ...] [--clocks -76 25]

The reference is a recording of the 50 Hz mains itself (any sampling rate that is a multiple of 4 Hz).
"""
import argparse

import numpy as np

from implied_clock import Clip, ImpliedClock, Reference


def main():
    a = argparse.ArgumentParser()
    a.add_argument("clip")
    a.add_argument("reference")
    a.add_argument("--rivals", nargs="*", default=[])
    a.add_argument("--clocks", nargs="*", type=float, help="known clock offsets of this recorder type, ppm")
    a = a.parse_args()
    m = ImpliedClock(clocks=a.clocks or None)
    clip, ref = Clip.from_wav(a.clip), Reference.from_wav(a.reference)
    r = m.verify(clip, ref, [Reference.from_wav(p) for p in a.rivals]) if a.rivals else m.locate(clip, ref)
    s = r["time"]
    print(f"best start time   {s // 3600:02d}:{s // 60 % 60:02d}:{s % 60:02d} after the reference starts")
    print(f"implied clock     {r['ppm']:+.1f} ppm")
    print(f"evidence          {r['evidence']:.1f} nats; {r['evidence'] - r['runner_up']:.1f} above the next best time")
    if a.rivals:
        print(f"against rivals    {r['lead']:+.1f} nats over the best of {len(a.rivals)} other periods (rank p = {r['p']:.3f})")
        print(f"clock check       {r['wander']:.1f} ppm of clock variation would fit better by {max(r['free'] - r['steady'], 0):.1f} nats")
        print(f"match score       {r['match']:.2f} (higher is better; thresholds for 30, 60 and 120 s are in the results tables)")
    else:
        print("no rival periods given, so this says which time fits best, not that the recording was made in this period")


if __name__ == "__main__":
    main()
