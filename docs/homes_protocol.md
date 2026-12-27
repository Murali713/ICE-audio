# The Sounds of Home: test protocol (written 26 Dec 2026, before any method was scored on recorders 07-14)
- Audio: first recording of each day, 16-22 Nov 2023, all 14 recorders. Development: recorders 01-06 (homes 1-3). Test: recorders 07-14 (homes 4-7), scored once.
- Reference: 1 s grid frequency of the same day measured in Freiburg (Fraunhofer ISE, energy-charts.info, UTC). Search: every second of the whole 24 h day.
- True start: offset between file name and grid log from the full hour (100-700 Hz, 5-minute coherent pieces, +-30 s around the file name).
  Where the peak is not clear (margin < 8) the offset comes from the model recorder + recorder drift x day + day, fitted to the clear ones. No recording is dropped for faint hum.
- Clips: 30, 60, 120 and 300 s; up to 4 per recording, one drawn at random (fixed seed) from each quarter of the places where no speech was removed.
- Correct: within +-3 s of the true start.
- Our method: unchanged code. "Known recorder type": clocks measured on development recorders 01-06, spread 4 ppm. "Unknown recorder": flat +-120 ppm.
- Published methods: every form, window and matching rule tried on recorders 01-06; the best for each method and length is frozen, then scored once.
- Reported whether we win or lose. Intervals: paired bootstrap over home-days.
- Disclosed: loudness of the hum on 07-14 was looked at before (one day, no method scored); true starts of 07-14 were set before scoring.
- Computing time: "unknown recorder" is scored on the test homes for 30, 60 and 120 s only (24 h x 240 ppm is slow at 300 s). Added before any test score.
- Audit before tuning: limits of AWHR and Reliable samples raised to this grid's own movement; 64 s windows added; AWHR audio band-passed as in the first dataset;
  DeepENF retrained with the development homes added; controls "Strengthened" get our harmonics and our recorder clocks.
- Tuning uses two of the four development clips per recording and length (about 200 settings are tried on each). Order: ours scored first and not looked at until all methods are scored.

# Second test (written 26 Dec 2026, 23:55 IST, before any of these recordings was opened)
Design fixed on homes 1-3 (first recording of each day): besides the 20 tones, the method now hears *beats*: the loudness of seven bands
(0.2-1, 1-2, 2-3, 3-6, 6-12, 12-18, 18-23.9 kHz) at 100, 200, 300, 400 and 500 Hz. Two rules for a beat:
own clock (a beat explained better by any constant frequency within +-1.5 Hz, prior odds e^-2, loses its vote) and proof of signal (a beat counts
only above 3 nats). Tones are treated as before. Everything else is unchanged.
- Audio: recorders 07-14, second and last recording of each day, 16-22 Nov 2023 (112 recordings). None was opened before.
- Clip lengths, clip drawing, +-3 s, 24 h search, true-start rule, recorder clocks, published methods and their settings: exactly as in the first test.
- Compared: tones and beats (new), tones only (old), all published methods, clock-aware controls. Reported whether we win or lose.
