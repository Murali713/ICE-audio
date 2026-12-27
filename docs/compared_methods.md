# Compared methods: implementation and settings

All methods are called by `compare.py` with the same clips, a step of 1 s, the same search range and the same reference. Except for
DeepENF, they were implemented for this work. For most of them, no public code was found (search in December 2026, including the
articles themselves). Where public code exists for another platform or another type of input, the link is given below. The own
implementation was used there as well, so that every method runs in one program on exactly the same clips and windows. The programs of
the authors can give different results.

Every method was tested in all listed forms with windows of 8, 16 and 32 s (homes: also 64 s) and all matching rules. The combination
with the most correct times on the development set was selected for each clip length and not changed afterwards
(`saved_run/settings.json`, `saved_run/homes/settings.json`). `check_fairness.py` repeats this selection from the saved scores.

Matching rules (`baselines/matchers.py`): E mean squared error; E0 the same without offset; C correlation; M masked error (Landro et
al. 2025); D dynamic matching (Hua et al. 2014); B bitwise similarity (Zheng et al. 2017), the share of samples
within 5 mHz of the reference. The number is the window in seconds.

## Reliable samples

* Article: Vatansever et al. 2022, doi:10.1109/LSP.2022.3205563
* Code: `baselines/estimators.py`: `useful`, `reliable`; `baselines/matchers.py`: `_both_masked`
* Content: Algorithm 1 (useful samples) and Algorithm 2 (normalised correlation of the samples that are useful in clip and reference).
* Set for this work: Early or final mask, chosen on the development set. Limits raised for grids with larger fluctuations.
* Public code: none found.
* Settings, China (30 / 60 / 120 s): early mask, E0, 8 / early mask, E0, 16 / final mask, E0, 16
* Settings, homes (30 / 60 / 120 / 300 s): early mask, E, 8 / early mask, E, 16 / early mask, E, 32 / early mask, B, 32

## Smooth harmonic

* Article: Xu et al. 2023, doi:10.1109/CVPR52729.2023.01728
* Code: `baselines/estimators.py`: `smooth_harmonic`
* Content: Harmonic with the smallest sum of absolute differences in every segment of 10 s.
* Set for this work: Applied to audio instead of event streams.
* Public code: https://github.com/xlx-creater/E-ENF, written for the files of an event camera.
* Settings, China (30 / 60 / 120 s): D, 8 / D, 8 / D, 8
* Settings, homes (30 / 60 / 120 / 300 s): B, 8 / B, 8 / B, 8 / B, 16

## Huber regression

* Article: Korgialas and Kotropoulos 2023, doi:10.1145/3635059.3635098
* Code: `baselines/estimators.py`: `huber`
* Content: Huber regression with joint scale, Eqs. (4)-(11).
* Set for this work: Published for detection, used here as frequency estimator. Narrow or wide search band.
* Public code: none found.
* Settings, China (30 / 60 / 120 s): wide, E0, 8 / narrow, E0, 8 / wide, D, 16
* Settings, homes (30 / 60 / 120 / 300 s): narrow, E, 8 / narrow, E, 16 / wide, B, 32 / wide, B, 16

## Extended STFT

* Article: Yalınkılıç and Vatansever 2024, doi:10.1109/ACCESS.2024.3449099
* Code: `baselines/estimators.py`: `extended`; `baselines/matchers.py`: `_shrinking`
* Content: Additional shorter windows at both ends of the clip (Algorithm 1), reference cut in the same way (Algorithm 2).
* Set for this work: Smallest window and use of Algorithm 2, chosen on the development set.
* Public code: none found.
* Settings, China (30 / 60 / 120 s): both, 6 s, E0, 8 / clip, 8 s, D, 16 / clip, 16 s, D, 32
* Settings, homes (30 / 60 / 120 / 300 s): both, 4 s, B, 8 / both, 6 s, E, 8 / both, 8 s, B, 16 / both, 16 s, B, 32

## LAD regression

* Article: Korgialas et al. 2024, doi:10.1109/ACCESS.2024.3354053
* Code: `baselines/estimators.py`: `lad`
* Content: Alternating fit of amplitudes and frequency with absolute errors, Algorithm 1.
* Set for this work: Second harmonic alone, or harmonics 2-7 without filter or with a filter of 2 s or 5 s.
* Public code: none found for this article (public code is listed for the related detector of the authors, ICASSP 2023).
* Settings, China (30 / 60 / 120 s): no filter, E0, 8 / no filter, D, 8 / no filter, D, 16
* Settings, homes (30 / 60 / 120 / 300 s): no filter, E, 8 / 2 s filter, E, 16 / 2nd harm., B, 32 / 2nd harm., B, 32

## RELAX

* Article: Korgialas and Kotropoulos 2024, doi:10.1145/3688671.3688789
* Code: `baselines/estimators.py`: `relax`
* Content: Cyclic subtraction of ten sources, Algorithm 1.
* Set for this work: As for LAD regression.
* Public code: none found.
* Settings, China (30 / 60 / 120 s): no filter, D, 8 / no filter, E0, 16 / no filter, D, 16
* Settings, homes (30 / 60 / 120 / 300 s): 2nd harm., B, 8 / 2 s filter, E, 16 / 2nd harm., E, 32 / no filter, B, 16

## Matrix pencil

* Article: Huang et al. 2025, doi:10.1109/TII.2024.3423483
* Code: `baselines/estimators.py`: `matrix_pencil`, `_box`, `_wavelet`
* Content: Hankel matrix, order from the singular values, poles, quadratic box plot, empirical wavelet filter, Eqs. (3)-(30).
* Set for this work: Order by the published rule or fixed, with or without wavelet filter. The rule was written for grid signals and finds no clear order in noisy audio.
* Public code: none found.
* Settings, China (30 / 60 / 120 s): auto order, no wavelet, E0, 8 / auto order, no wavelet, E0, 16 / auto order, no wavelet, M, 16
* Settings, homes (30 / 60 / 120 / 300 s): order 4, no wavelet, E, 8 / auto order, no wavelet, E, 8 / auto order, no wavelet, E, 32 / order 4, no wavelet, B, 32

## DeepENF

* Article: Tsingalis and Kotropoulos 2025, doi:10.1016/j.patrec.2025.10.004
* Code: `baselines/deepenf.py`
* Content: Network of the authors.
* Set for this work: Trained for this work on the development set, last four days for early stopping. Training settings are ours.
* Public code: https://github.com/iTsingalis/DeepENF, **used**.
* Settings, China (30 / 60 / 120 s): E, 16 / E0, 16 / D, 16
* Settings, homes (30 / 60 / 120 / 300 s): E, 16 / E, 16 / B, 16 / M, 16

## AWHR

* Article: Zuo et al. 2025, doi:10.1109/TIFS.2025.3601405
* Code: `baselines/awhr.py`
* Content: Adaptive windows and recombination of harmonics, Eqs. (4)-(7), (11), (18)-(23).
* Set for this work: Working rate 800 Hz, segments of one step, parabolic interpolation of peaks. Limits raised for grids with larger fluctuations.
* Public code: none found (the repository of the article contains the data set).
* Settings, China (30 / 60 / 120 s): E0, 8 / E0, 8 / E0, 16
* Settings, homes (30 / 60 / 120 / 300 s): B, 8 / B, 16 / B, 16 / B, 16

## Trust region

* Article: Korgialas et al. 2026, doi:10.1109/OJSP.2026.3734810
* Code: `baselines/estimators.py`: `trust_region`
* Content: Continuous fit of the frequency with exact derivatives and box constraints, amplitudes eliminated by Eq. (20).
* Set for this work: Published for detection, used here as frequency estimator. Box of ±0.25 Hz (published) or ±0.1 Hz.
* Public code: none found.
* Settings, China (30 / 60 / 120 s): ±0.25 Hz, D, 8 / ±0.25 Hz, E0, 16 / ±0.25 Hz, D, 16
* Settings, homes (30 / 60 / 120 / 300 s): ±0.1 Hz, E, 8 / ±0.25 Hz, E, 16 / ±0.25 Hz, B, 32 / ±0.25 Hz, B, 32

## Hilbert tracking

* Article: Wyton and Rehman 2026, arXiv:2610.22440
* Code: `baselines/estimators.py`: `hilbert`, `narrow`
* Content: Instantaneous frequency of the analytic signal, Section IV-D.
* Set for this work: The pass band is not stated in the article: narrow or wide band, chosen on the development set.
* Public code: https://github.com/RyanSolent95/enf-video-forensics, a framework for the authentication of videos.
* Settings, China (30 / 60 / 120 s): narrow, E0, 8 / narrow, D, 8 / narrow, M, 8
* Settings, homes (30 / 60 / 120 / 300 s): narrow, B, 8 / narrow, E, 8 / narrow, E, 8 / narrow, D, 8

## MLE

* Article: Bykhovsky and Cohen 2013, doi:10.1109/TIFS.2013.2253462
* Code: `baselines/estimators.py`: `published`, entry `MLE 2013`
* Content: Sum of the spectra of harmonics 2-7.
* Set for this work: Same frames as for all other estimators.
* Public code: MATLAB implementation by Hua et al. in https://github.com/ghuawhu/ENF-WHU-Dataset.
* Settings, China (30 / 60 / 120 s): E0, 8 / E0, 16 / D, 16
* Settings, homes (30 / 60 / 120 / 300 s): E, 8 / B, 16 / B, 16 / B, 16

## Weighted MLE

* Article: Hajj-Ahmad et al. 2013, doi:10.1109/LSP.2013.2272523
* Code: `baselines/estimators.py`: `snr_weights`, entry `WMLE 2013`
* Content: Spectra weighted by the local signal-to-noise ratio.
* Set for this work: Same frames as for all other estimators.
* Public code: MATLAB implementation by Hua et al., same repository.
* Settings, China (30 / 60 / 120 s): D, 8 / D, 8 / D, 16
* Settings, homes (30 / 60 / 120 / 300 s): B, 8 / E, 16 / B, 16 / B, 32

## Harmonic selection

* Article: Hua et al. 2021, doi:10.1109/TIFS.2021.3099697
* Code: `baselines/estimators.py`: `clique`, `enhanced`
* Content: Harmonics with mutually consistent traces (maximum weight clique).
* Set for this work: Without filter, or with a filter of 2 s or 5 s after the equations in Zuo et al. 2025.
* Public code: MATLAB, same repository; the filter and the selection are protected files (`.p`) and cannot be read.
* Settings, China (30 / 60 / 120 s): no filter, E0, 8 / no filter, D, 8 / no filter, D, 16
* Settings, homes (30 / 60 / 120 / 300 s): no filter, E, 8 / 2 s filter, E, 16 / 2 s filter, E, 32 / no filter, D, 16

## Trace tracking

* Article: Zhu et al. 2021, doi:10.1109/TIFS.2020.3030182
* Code: `baselines/estimators.py`: `viterbi`
* Content: Path of the highest energy by dynamic programming.
* Set for this work: Own tracker after the principle of the article, without its adaptive compensation of further traces. Used for the homes only.
* Public code: none found.
* Settings, homes (30 / 60 / 120 / 300 s): E, 8 / B, 16 / E, 32 / B, 16
