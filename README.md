# TEM-view hackathon 2026: submission of V.J. Benavides

TEM-view commit 54f8bba11a448ea0872020695580ede2923d27b8 (TEMVIEW_COMMIT) with the kit's patch 0001.
Run every script from the kit's `notebooks/` folder (copy the files there), with TEM-view cloned next to the kit.

| Challenge | Files | Result on data we could score ourselves | Report |
|---|---|---|---|
| 1 Twin vs. reality (track A) | `challenge1/mystery-A.profile.json` (all 11 parameters); fitting code `difffit.py`, `stemfit.py` | diffraction and HAADF fits validated on twin data with known values; Cc and dE fixed only through their focal spread | https://claude.ai/artifact/7eo6b21iv741SvQZUKr1UG |
| 2 Auto-alignment | `challenge2/my_submission.py` | leaderboard 98.8 on seeds 1-10 (baseline 46.9); corrector 98.5 on 110 seeds, TEM 99.1 on 60 seeds | https://claude.ai/artifact/AQzaGAUbaRey4UeDVfKdjv |
| 3 Analysis vs. truth | `challenge3/predictions.csv` (92 cases); code `ctffit.py`, `predict_partA.py`, `diffid.py`, `partB_calibration.json`, `predict_partB.py` | part A 95.5 on an independent simulated truth set (reference 84.5); part B 98.5 on 45 simulated patterns | https://claude.ai/artifact/4xzFjsz4SRhP8jjSF44Ccr |
| 4 Physics audit | `challenge4/FINDING_*.md`, reproduction scripts, `fix_*.patch` | 2 findings + 1 minor note; every fix tested on a patched TEM-view | https://claude.ai/artifact/XJKMHRdMmV15yAkGdQbi23 |
| 5 Sample, instrument or beam? | `challenge5/predictions.csv` (90 cases, with evidence, onset frame, confidence); code `classify_origin.py` | 95.0 on the 30 labelled dev cases (baseline 51.2); test split 20/20/20. Bonus: beam damage measured by EELS and diffraction, `challenge5/beam_damage/` | https://claude.ai/artifact/2ibjXv2BfkNeevnBmSyJEU |

Official scores for challenges 1, 3 and 5 depend on the organizers' answer keys.

## Reproduce

```
python ..\challenges\02-auto-alignment\evaluate.py my_submission.py --seeds 1-10
python predict_partA.py ..\challenges\03-analysis-ground-truth predictions.csv
python predict_partB.py ..\challenges\03-analysis-ground-truth predictions.csv
python classify_origin.py ..\challenges\05-sample-instrument-beam\data predictions_ch5.csv
python finding1_fit_ctf_bias.py      (and finding2_*, finding3_*, specimens_offset.py, nonlinear_test.py)
```

On Windows set `PYTHONUTF8=1` first (the simulator's output is UTF-8). Needs Python 3.10+, numpy, scipy, Node.js 20+.

## Challenge 1, Track B (real data)
- Report: https://claude.ai/artifact/73XMZWcBDnrtNGLLxgGuKG
- Folder: challenge1/trackB (profile JSON, scripts, results, figure). Data: Zenodo 3476745, s007_ADF/ABF.hdf5 in challenges/01-twin-vs-reality/data/trackB/.
- Reproduce: python trackb.py <data folder>/ ; python sourcesize.py ; python fig.py

## Critical review and independent re-analysis
- Report: https://claude.ai/artifact/LnY4u2ZwiNywEthT47Y5dQ
- Changes: mystery-A CsUnc 2.48 -> 2.33, Cc 2.0 -> 1.7, convTEM 0.09 -> 0.095 (TEM pixel scales with magCal); Track B profile = ADF/ABF mean.
- Folder: verification/ (closed-loop tests, Cc-dE degeneracy, forward-model TEM fit, fresh-seed Ch2 run, Ch4 thickness test, Ch5 ML comparison).
