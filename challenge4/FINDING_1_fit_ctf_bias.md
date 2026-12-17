# Finding: TEM-view's CTF fitter assumes weak-phase imaging: ~1 nm defocus bias on strong scatterers, ring slips near focus

**Team:** V.J. Benavides
**TEM-view commit:** 54f8bba11a448ea0872020695580ede2923d27b8 (+ kit patch 0001)

## Reproduce

`python finding1_fit_ctf_bias.py` (noise-free Au on carbon, 200 kV, Cs 1.2 mm, 20 nm field):

| set defocus | A1 | `fit_ctf_image` defocus | fit score |
|---|---|---|---|
| -100 nm | 0 | -102.0 nm | 0.51 |
| -65.8 nm | 0 | -67.1 nm | 0.44 |
| -25 nm | 0 | -26.1 nm | 0.48 |
| -25 nm | 10 nm | **-89.5 nm** (A1 15.3 nm) | 0.34 |
| -20 nm | 10 nm | **-91.1 nm** (A1 15.1 nm) | 0.31 |

Median error of the good fits -1.05 nm; 4 of 20 fits wrong by > 10 nm.

## What should happen

The set defocus. On 320 simulated images with known truth (-150 to -20 nm, A1 0-40 nm, 4 doses) the fitter's median error
is -0.97 to -1.41 nm in every defocus range, and 16 of 52 images between -40 and -20 nm are wrong by > 10 nm.
Cause: non-linear imaging of strong scatterers, which a weak-phase CTF fit does not model. `python specimens_offset.py`
(every TEM specimen, noise-free, 200 kV, no astigmatism):

| specimen | image contrast | fit_ctf median offset |
|---|---|---|
| graphene | 0.017 | -0.1 nm |
| apoferritin in ice | 0.058 | ~0 (where the fit works) |
| Au on carbon | 0.38 | -0.7 nm |
| Si | 0.36 | -1.2 nm |
| UiO-66 | 0.23 | -1.9 nm |

For a strong object I = |1 + psi_s|^2 = 1 + 2 Re psi_s + |psi_s|^2; the last term does not follow the linear CTF.
`python nonlinear_test.py` reproduces the trend without TEM-view (random phase screen, same chi, |psi|^2): offset -0.46,
-0.83, -3.8 nm at 0.02, 0.1, 0.3 rad rms phase (-0.46 nm is that fitter's own bias). TEM-view's optics are correct:
chiFull, wavelength, Cs and dfA are exact; thickness, the transmission approximation and the coherence envelopes were
ruled out by direct tests.
The near-focus slips are the fitter's: they need astigmatism, coincide with fit score < 0.35, and disappear in the
independent fitter when the Au {111} Bragg band (0.40-0.45 1/A) is masked.

## How much it matters

Every auto-focus built on fit_ctf ends ~1.3 nm off Scherzer (Challenge 2 TEM task 93.6 -> 99.1 after correcting it);
Challenge 3 loses ~4 points per case to the bias and ~1/3 of near-focus cases to ring slips; occasionally the sign
flips (-63.3 nm read as +20.4 nm).

## Suggested fix

js/analyze.js (emskills ctf-fitter): mask the specimen's strong Bragg bands; when the score < 0.35, retry neighbouring
ring orders / astigmatism starts; document that the fit assumes weak-phase imaging and warn or correct per specimen for
strong scatterers. No change is needed in TEM-view's image formation for this finding.
