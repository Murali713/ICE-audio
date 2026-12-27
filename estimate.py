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
    print(f"probability       {100 * r['probability']:.1f}% that this start is correct within 3 s, given that the clip was made in this period")
    if a.rivals:
        lr = r["lr"] if r["lr"] >= 1 else 1 / r["lr"]
        print(f"likelihood ratio  {lr:.1f} in favour of {'this period' if r['lr'] >= 1 else 'another time'} ({len(a.rivals)} rival periods)")
        print(f"clock             a varying clock fits better by {r['gain']:.1f} nats and would vary by {r['wobble']:.1f} ppm")
    else:
        print("No rival periods were given: the result says which time fits best, not that the clip was made in this period.")


if __name__ == "__main__":
    main()
