"""Synthetic example: a clip of 60 s with faint hum is timed within a day of a simulated grid.

    python example.py

The recorder clock of the example is 40 ppm fast. The method receives only the clip and the grid log.
"""
import numpy as np

from implied_clock import Clip, ImpliedClock, Reference
from implied_clock.signals import FB

START, SECONDS, PPM = 43_210, 60, 40.0
r = np.random.default_rng(1)

# grid: slowly wandering frequency, 24 h at 4 samples per second
n = 24 * 3600 * FB
f, e = np.zeros(n), r.normal(size=n)
for i in range(1, n):
    f[i] = 0.9995 * f[i - 1] + 0.0004 * e[i]
phase = 2 * np.pi * np.cumsum(f) / FB

# clip: baseband of harmonics 1 to 30, hum in the even harmonics up to the 14th, complex noise of unit power
m, h = SECONDS * FB, np.arange(1, 31)
noise = (r.normal(size=(30, m)) + 1j * r.normal(size=(30, m))) / np.sqrt(2)
amplitude = np.where((h % 2 == 0) & (h <= 14), 0.6, 0)[:, None] * np.exp(2j * np.pi * r.random((30, 1)))
clock = 2 * np.pi * 50e-6 * PPM * np.arange(m) / FB
clip = Clip(noise + amplitude * np.exp(1j * h[:, None] * (phase[START * FB: START * FB + m] + clock)))

out = ImpliedClock().locate(clip, Reference(phase))
print(f"start of the clip    true {START} s    estimated {out['time']} s")
print(f"rate of the clock    true {PPM:+.0f} ppm    estimated {out['ppm']:+.0f} ppm")
print(f"evidence             {out['evidence'] - out['runner_up']:.1f} nats above the next best time")
