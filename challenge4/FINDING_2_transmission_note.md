# Finding (minor): the specimen transmission function compresses phase with tanh and absorbs one-sidedly

**Team:** V.J. Benavides
**TEM-view commit:** 54f8bba11a448ea0872020695580ede2923d27b8 (+ kit patch 0001)

## Reproduce

js/physics.js transmission(): `ph = 1.25 * tanh((raw - mean) / 1.25)`, `amp = exp(-0.04 * max(0, raw - mean))`.
`python finding2_transmission.py` (Au on carbon, -60 nm, noise-free), pinned vs full phase grating:

| gold thickness | contrast pinned | contrast grating | brightest/mean pinned -> grating |
|---|---|---|---|
| 2 nm | 0.133 | 0.143 | 1.79 -> 1.84 |
| 30 nm | 0.698 | 0.759 | 4.88 -> 5.62 |
| 60 nm | 0.910 | 0.977 | 6.92 -> 9.03 |
| 100 nm | 0.972 | 0.991 | 8.22 -> 11.06 |

## What should happen

Phase-object approximation: t = exp(i sigma V_p - mu), phase unbounded, absorption by every atom
(Kirkland, Advanced Computing in Electron Microscopy).

## How much it matters

Small: contrast changes by <= 8 %, bright features 13-26 % dimmer above ~30 nm of gold. It is NOT the cause of the
~1 nm CTF offset of Finding 1 (tested: offset unchanged with the grating).

## Suggested fix

fix_transmission_phase_grating.patch (2 lines), or document the compression next to the code.
