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

Result of the second test: beats changed the share of correct clips by -1.1, -0.5, +0.9 and +0.3 points for 30, 60, 120 and 300 s. They were
removed from the method and from the code (they are part of version 1.0.1).

# Third test (written 27 Dec 2026, 16:25 IST, before any method was scored on these recordings)
Reason: the first two tests used mostly quiet hours, and both were scored with earlier forms of the method. The final form is tested here once.
Final form, fixed on development recordings only: 20 tones; noise level of every harmonic unknown (0.5 independent samples per baseband sample);
probability of the time; log-likelihood ratio from the implied clock and eight rival days; one calibration for all lengths, fitted on the Chinese
development days.
- Audio: recorders 07-14, two recordings per recorder and day drawn at random (seed 2023) from those that start between 9:00 and 21:00, were not used in the
  second test and have at least 100 MB in the archive (long sections of removed speech compress to almost nothing): 108 recordings (`test3.json`).
  The list was drawn and the files were read before this text was written; only the true starts were determined.
- True start, clips, +-3 s, 24 h search, recorder clocks: exactly as in the first two tests.
- Published methods: the bitwise similarity (Zheng et al. 2017) was added as sixth matching rule, and form, window and rule were selected again on homes 1 to 3.
- Decision on a claimed day: clips of 60 and 120 s, two per recording, true day and ten other days (6-15 Nov 2023: two wrong and eight rival days).
  Statistic and calibration of every published method: homes 1 to 3. Calibration of our method: Chinese development days.
- Reported whether we win or lose: correct times for 30, 60, 120 and 300 s against every method; "unknown recorder" for 30 to 120 s; observed share of correct
  times against the stated probability; accepted true matches at 1% and 5% false matches; log-likelihood-ratio cost.
- Frozen before scoring (27 Dec 2026, 19:00 IST): code of the method, calibration (slope 0.42, offset -0.12, doubt 0.0018), `settings.json` of the published methods.

Addition after the scoring (28 Dec 2026): the bitwise similarity is the best rule for the time of many published methods, but its share saturates and is a
weak statistic for the decision. To avoid a disadvantage, every published method was also run for the decision with its best setting without this rule. The
setting and the statistic with the higher area under the curve on homes 1 to 3 are used. The results of our method were not changed.
