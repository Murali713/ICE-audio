# ICE: implied-clock evidence for timing audio recordings from power-grid hum

Code and scores of the article *The implied clock: timing short audio recordings from power-grid hum without estimating
frequency*.

The hum of the power grid in a recording is the waveform of the grid seen through the clock of the recorder. For every candidate
time, exactly one clock turns the logged grid waveform into the recorded hum. This implied clock is steady only at the true time.
ICE computes the evidence of a steady clock for every second of a day from 20 harmonics. The result is the time together with the
probability that it is correct. For the decision whether a recording belongs to a claimed day, ICE gives a likelihood ratio, in which
a recording at another time is described by an implied clock that varies like the grid. No frequency is estimated and no part of the
method is trained.

## Installation

```
git clone https://github.com/Murali713/ICE-audio.git
cd ICE-audio
pip install -r requirements.txt      # Python 3.10 or later; gcc is needed, the search is compiled on first use
```

## Quick start

```
python example.py                    # synthetic clip with a known start time and clock error, below one minute
python estimate.py clip.wav reference_day.wav --rivals other_day1.wav other_day2.wav
python -m pytest                     # unit tests
```

```python
from implied_clock import Clip, ImpliedClock, Reference

ice = ImpliedClock(clocks=None)                       # or the known rate errors of this type of recorder in ppm
out = ice.locate(Clip.from_wav("clip.wav"), Reference.from_wav("reference_day.wav"))
out["time"], out["probability"], out["ppm"]           # start in seconds after the start of the reference, probability, clock rate
```

The reference is a recording of the mains voltage or `Reference(phase)` with the phase deviation of the grid at 4 samples per
second. `ice.verify(clip, reference, rivals)` adds the likelihood ratio `lr` of the decision on a claimed day. `rivals` are the
references of other days; the calibration was made with eight of them.

## Reproduction of the paper

```
python run_all.py          # all numerical tables and result figures from the saved scores of every clip, a few minutes
python check_results.py    # comparison of results/ with the values of the paper in reference_results/
python check_fairness.py   # rules of the comparison: same clips, separate days and homes, frozen settings
```

`saved_run/` contains the division of the data, the true times, the selected settings and the result of every method for every
clip. The complete computation from the public recordings takes several hours on two processor cores and is described in
`docs/full_computation.md`. The block diagrams and the figures that show single clips require the recordings and are made there.

| Script | Result in the paper |
|---|---|
| `compare.py`, `report.py` | time of recording and decision on a claimed day, recordings from China |
| `homes.py`, `homes_prepare.py`, `homes_compare.py`, `homes_report.py` | recordings in homes, tests A, B and C |
| `second_grid.py`, `all_grids.py` | waveforms of the American, French, Russian and Swedish grids |
| `compressed_audio.py` | compressed audio and telephone channels |
| `simulate.py` | simulation |
| `wrong_times.py`, `validate_loss.py` | clock required at a wrong time, check of the energy loss (Propositions 1 and 2) |
| `ablation.py`, `sensitivity.py` | ablation study and sensitivity to the settings |
| `figures/confidence.py` | reliability of the stated probability and of the likelihood ratio |
| `figures/` | figures, LaTeX tables and numbers of the text |

## Structure

```
implied_clock/       proposed method (modules M1-M4) and the baseband of the harmonics
baselines/           compared methods and rules for the matching with the log
figures/             figures and tables of the paper
saved_run/           scores of every clip, selected settings, division of the data; homes/ for the recordings in homes
reference_results/   values of the paper
docs/                compared methods and their settings; protocol of the tests in homes, written before the scoring;
                     steps of the complete computation
tests/               unit tests
```

## Comparison protocol

* All methods receive the same clips, the same reference, a search over 24 h and the same tolerance of 3 s.
* Whole days of the recordings from China belong either to the development set (61 recordings) or to the test set (62). Seven of
  130 recordings are excluded: the true time of five is not unique, and two fall into an hour that the reference repeats.
* For each clip length, the form, the window and the matching rule of every compared method are those with the most correct times
  on the development set. For the homes, they were selected again on homes 1 to 3. The tests use homes 4 to 7.
* The known rate errors of the recorders come from development recordings of other days, and for the homes from homes 1 to 3. The
  variant "unknown recorder" uses none.
* Six matching rules are available to every compared method: mean squared error with and without offset, correlation, masked error,
  dynamic matching and bitwise similarity.
* For the decision, every method uses the same eight rival days. Each compared method uses the best of four decision statistics and a
  calibration of its own for every clip length, both from the development set. ICE uses one calibration for all lengths and data.
* Test C in the homes was scored once, after the methods, settings and calibrations had been fixed. Its rules were written before.
  Only a second decision setting of the compared methods, without bitwise similarity, was added afterwards. It was selected on homes 1
  to 3 (`docs/homes_protocol.md`).
* The methods named "Strengthened" are controls and not published methods. They are frequency estimators that receive the
  harmonics of ICE and the known rate errors.

| Compared method | Implementation | Reason |
|---|---|---|
| DeepENF (2025) | network of the authors, trained for this work on the development set | public code used |
| Reliable samples (2022), Huber regression (2023), extended STFT (2024), LAD regression (2024), RELAX (2024), matrix pencil (2025), AWHR (2025), trust region (2026), trace tracking (2021) | own implementation from the article | no public code found |
| Smooth harmonic (2023), Hilbert tracking (2026) | own implementation from the article | public code is written for event cameras and videos |
| MLE (2013), weighted MLE (2013), harmonic selection (2021) | own implementation from the description in later articles | public code in MATLAB, partly in protected files |

`docs/compared_methods.md` lists for every method the article, the function in the code, the choices made for this work, the link to
public code and the selected settings.

Details that the articles do not state were set for this work and are named in the docstrings of `baselines/`. Reliable samples and
AWHR reject samples outside limits that were published for the Wuhan grid. For grids with larger fluctuations, the limits are
raised by the same rule and never lowered. The repository of DeepENF is not part of this repository. RFA, ANCC and the single-tone
estimator were weaker on the development set and appear only in the saved scores.

## Remarks on the results

* The Chinese test days and the tests A and B in the homes were also scored with earlier forms of the method (version 1.0.1 of this
  repository). Test C was reserved for the final form.
* Loudness beats of broadband noise were part of the design for test B (`docs/homes_protocol.md`). They brought no gain and were
  removed from the method.
* The lead over the compared methods is not significant for every condition. `reference_results/all_grids_gain.csv` and
  `reference_results/match_gain.csv` list all intervals.
* Random seeds are fixed. Small differences can occur with other library versions; `check_results.py` reports them.

## Data

The recordings are not copied here. They are available from their providers:

* ENF-WHU data set, Wuhan University, https://github.com/ghuawhu/ENF-WHU-Dataset
* The Sounds of Home, University of Surrey, doi:10.5281/zenodo.12800788, CC BY 4.0
* Grid frequency of Freiburg, Fraunhofer ISE, https://www.energy-charts.info, CC BY 4.0
* Frequency of the American western grid, https://github.com/jp3141/60Hz
* Database of power grid frequency measurements, Karlsruhe Institute of Technology, https://osf.io/by5hu

## License

The code is available under the MIT License.
