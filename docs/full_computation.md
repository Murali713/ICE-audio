# Complete computation from the recordings

The commands are run in the main folder with `PYTHONPATH` set to it. Times are for two processor cores.

## Recordings from China

```
git clone https://github.com/ghuawhu/ENF-WHU-Dataset
python prepare.py --data ENF-WHU-Dataset/ENF-WHU-Dataset --work work
export DEEPENF_SRC=/path/to/DeepENF      # optional, the repository of the authors
python compare.py deepenf --work work    # optional, trains DeepENF on the development set
python compare.py tune --work work       # settings of the compared methods, development set
python compare.py dev  --work work       # about two hours
python compare.py test --work work       # about two hours
python report.py --work work --out results
python simulate.py --work work
```

## Waveforms of other grids

```
git clone https://github.com/jp3141/60Hz
python second_grid.py --work work --log "60Hz/60 Hz Feb-Mar 2022.log.zip"             # US West
python second_grid.py --work work --log FR01.zip                                      # France
python second_grid.py --work work --log RU01.zip                                      # Russia
python second_grid.py --work work --log SE01.zip                                      # Sweden
python all_grids.py --work work --out results
```

FR01, RU01 and SE01 are files of the database at https://osf.io/by5hu.

## Recordings in homes

The rules are listed in `homes_protocol.md`. The archive has 211 GB. Only the required recordings are read from it, and only
their baseband is stored.

```
python homes.py --out work_homes --recorders 1-14 --hours 063000,070000
python homes_prepare.py --homes work_homes                                       # grid log, true starts, clocks of recorders 1-6
python homes_compare.py deepenf --work work --homes work_homes                   # trains DeepENF again with homes 1-3
python homes_compare.py tune --set dev --work work --homes work_homes            # settings of the compared methods, homes 1-3
python homes_compare.py ours --set dev --decide --work work --homes work_homes   # decision on a claimed day, homes 1-3
python homes_compare.py published --set dev --decide --work work --homes work_homes
python homes_compare.py ours --set test --work work --homes work_homes           # test A, homes 4-7
python homes_compare.py unknown --set test --work work --homes work_homes
python homes_compare.py published --set test --work work --homes work_homes

python homes.py --out work_homes --second                                        # test B, 112 further recordings
python homes_prepare.py --homes work_homes --more test2
python homes_compare.py ours --set test2 --work work --homes work_homes
python homes_compare.py unknown --set test2 --work work --homes work_homes
python homes_compare.py published --set test2 --work work --homes work_homes

python homes.py --out work_homes --third                                         # test C, 108 random daytime recordings
python homes_prepare.py --homes work_homes --more test3
python homes_compare.py ours --set test3 --work work --homes work_homes
python homes_compare.py unknown --set test3 --work work --homes work_homes
python homes_compare.py published --set test3 --work work --homes work_homes
python homes_compare.py ours --set test3 --decide --work work --homes work_homes
python homes_compare.py published --set test3 --decide --work work --homes work_homes
python homes_report.py --homes work_homes --set test --out results               # also test2 and test3
```

## Compressed audio, ablation and checks

```
python compressed_audio.py --data ENF-WHU-Dataset/ENF-WHU-Dataset --work work    # needs ffmpeg, about two hours
python ablation.py --work work --homes work_homes --noise                        # probability with a known noise level, test C
python ablation.py --work work --homes work_homes --out results
python compare.py test --work work --only unknown
python sensitivity.py --work work --out results
python validate_loss.py --work work
python wrong_times.py --work work --kit KIT_FOLDER --us "60Hz/60 Hz Feb-Mar 2022.log.zip"
```

## Figures that show single clips

```
python figures/traces.py --work work --out traces.pkl
python figures/diagrams.py traces.pkl                                            # block diagrams
python figures/homes.py --homes saved_run/homes --out results/paper --raw work work_homes --gsm rec57_gsm.wav
```

`rec57_gsm.wav` is recording 57 after the GSM channel of `compressed_audio.py`, 8 kHz.

## Selection of the design

Changes of the design were compared on the development set. On 183 clips of 30 s, the share of correct times increased from 35.5% to
51.9% when the clock error was removed within each block, together with odd harmonics up to the 11th and half pooling of the noise
level. A later check showed that the evidence depended on the volume of the recording. It is now measured against the noise of the
same clip and harmonic. Seven ranges of the hum strength gave the same accuracy (`saved_run/strength_ranges_dev.csv`).

Windows of 64 s were also offered to the compared methods on the Chinese development set. At 120 s, every method was much worse with
them (`saved_run/tune64.csv.gz`), since this grid changes by about 9 mHz within 64 s.
