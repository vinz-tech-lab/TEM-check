# ADF versus HAADF for the STEM instrument parameters (twin)

`fisher.py`: Cramér–Rao bounds at 200 counts/px (mystery-A conditions), scale and background as nuisance parameters.

| Detector (mrad) | contrast | magCal | scanAspect | scanShear (°) | sourceSize (Å) | camLCal |
| --- | --- | --- | --- | --- | --- | --- |
| HAADF 66–200 | 0.85 | ±1.8e-5 | ±2.7e-5 | ±0.0011 | ±0.0011 | ±0.002 |
| ADF 24–66 | 0.70 | ±2.0e-5 | ±3.0e-5 | ±0.0012 | ±0.0011 | ±0.0065 |
| ABF 11–22 | 0.06 | ±1.7e-4 | ±2.6e-4 | ±0.010 | ±0.0097 | not identifiable |
| BF 0–13 | 0.04 | ±3.2e-4 | ±4.8e-4 | ±0.019 | ±0.016 | not identifiable |

`closed_adf.py`: 4 random hidden instruments, same likelihood fit on HAADF and on ADF data: mean score 98.6 (HAADF)
versus 97.2 (ADF). Errors are set by the optimiser (220 evaluations), not by counting noise, and are the same size.

Why: in the twin an ADF image is a linear mix of the same two projected maps as HAADF (weight from the inner angle
between α and 3α), so it carries the same geometry and the same probe blur at lower contrast. ADF reacts more to
camLCal only through the inner angle, and camLCal is measured far better from diffraction. ABF and BF are 10–15×
weaker. On a real microscope ADF adds strain and channelling contrast, which biases column widths: another reason to
keep HAADF for sourceSize. Mystery-A supplies only HAADF data in any case.
